import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import numpy as np, math, json, time, sys
from scipy import ndimage
from skimage import measure
import trimesh, fast_simplification
t0=time.time()
ns={}; exec(open(_W+'/vol/mr_data_v4.py').read(), ns)
S=ns['S']; OUTLINE=ns['OUTLINE']; THICK=ns['THICK']; pip_np=ns['pip_np']; INNER=dict(ns['INNER'])
VOX=0.004; step=VOX/S
xs=np.arange(-5,170,step); ys=np.arange(95,515,step)   # px, py
NX,NZ=len(xs),len(ys)
GX,GY=np.meshgrid(xs,ys)            # shape (NZ,NX)
inside=pip_np(GX,GY,OUTLINE)
rngw=np.random.default_rng(3)
def smooth_noise(sig):
    n=ndimage.gaussian_filter(rngw.standard_normal(GX.shape),sig); return n/np.abs(n).max()
WX=GX+smooth_noise(9)*5.5+smooth_noise(3)*1.2
WY=GY+smooth_noise(9)*5.5+smooth_noise(3)*1.2
lab2,names=ns['outer_label_np'](WX,WY)
names=list(names)
# distancia firmada al contorno (m)
O=np.array(OUTLINE,float); P=np.stack([GX,GY],-1); D=np.full(GX.shape,1e9)
for a,b in zip(O,np.roll(O,-1,0)):
    ab=b-a; tt=np.clip(((P-a)@ab)/(ab@ab),0,1); pr=a+tt[...,None]*ab
    D=np.minimum(D,np.sqrt(((P-pr)**2).sum(-1)))
Dm=np.where(inside,D,-D)*S
# dorsal/ventral por fila
xd_row=np.array([ns['dorsal_x'](py) for py in ys]); xv_row=np.array([ns['ventral_x'](py) for py in ys])
XD=np.repeat(xd_row[:,None],NX,1); XV=np.repeat(xv_row[:,None],NX,1)
# cavidad vectorizada
def sst(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
w=sst(245,290,GY)*(1-sst(405,455,GY))
u=np.clip((XD-GX)/np.maximum(XD-XV,1e-3),0,1)
C=0.24*w*np.sin(np.pi*u)**0.85; C[~inside]=0
# espesor suavizado
Tbase=np.vectorize(lambda k: THICK.get(names[k],0.12))(lab2)
def boxblur(a,r): return ndimage.uniform_filter(a,2*r+1,mode='nearest')
num=Tbase*inside; den=inside.astype(float)
for _ in range(3): num=boxblur(num,9); den=boxblur(den,9)
Tb=np.where(den>1e-6,num/np.maximum(den,1e-6),0)
# surcos entre músculos
bnd=np.zeros_like(inside)
bnd[:,1:]|=lab2[:,1:]!=lab2[:,:-1]; bnd[1:,:]|=lab2[1:,:]!=lab2[:-1,:]
dist=ndimage.distance_transform_edt(~bnd)*VOX
groove=0.007*np.exp(-(dist/0.010)**2); groove[lab2==names.index('canilla')]=0
rng=np.random.default_rng(7); nz=ndimage.gaussian_filter(rng.standard_normal(GX.shape),12); nz=nz/np.abs(nz).max()*0.005
R=0.075; prof=np.sqrt(1-(1-np.clip(Dm/R,0,1))**2)
Yin=-C
# patas completas: la cara medial del muslo y del antebrazo es redondeada (no aserrada)
_legn=[n for n in ('garron','bola_lomo','nalga_afuera','canilla') if n in names]
_leg=np.isin(lab2,[names.index(n) for n in _legn])|(pip_np(GX,GY,INNER['brazuelo'])&(GY>440))
_leg=_leg&inside&(GY<218)|(_leg&inside&(GY>440))
_legW=np.clip(ndimage.gaussian_filter(_leg.astype(float),7)*1.6,0,1)*inside
_pin=np.sqrt(1-(1-np.clip(Dm/0.11,0,1))**2)
Yin=Yin-_legW*0.5*Tb*(1-_pin)
Yout=-(C+np.maximum(Tb*prof-groove*prof+nz*prof,0.016*np.sqrt(np.clip(Dm/0.02,0,1))+0.004))
# eje Y
yv=np.arange(-0.50,0.03,VOX); NY=len(yv)
Y=yv[None,:,None]               # volumen (NZ,NY,NX)
YIN=Yin[:,None,:]; YOUT=Yout[:,None,:]
g=np.minimum(Y-YOUT, YIN-Y)
g=np.minimum(g, Dm[:,None,:]).astype(np.float32)
solid=g>0
print('grid',NZ,NY,NX,'solid vox',int(solid.sum()),'t',round(time.time()-t0,1)); sys.stdout.flush()
# profundidad normalizada s (0 cara interna, 1 externa)
s=np.clip((YIN-Y)/np.maximum(YIN-YOUT,1e-4),0,1).astype(np.float32)
# etiquetas 2D extra
PX=WX; PY=WY
def poly(n): return pip_np(PX,PY,INNER[n])
NAMES=names+['entrana','tortuguita','nalga_adentro','falda','roast_beef','brazuelo','espinazo','lomo','hueso','aguja','pecho','chingolo','cogote','aranita']
NAMES=list(dict.fromkeys(NAMES)); idx={n:i for i,n in enumerate(NAMES)}
L=np.broadcast_to(lab2[:,None,:],g.shape).astype(np.int16).copy()
sn=ndimage.gaussian_filter(np.random.default_rng(5).standard_normal(g.shape).astype(np.float32),5)
sn=sn/np.abs(sn).max()*0.08
s=np.clip(s+sn,0,1)
def segd(px,py,a,b):
    ax,ay=a; bx,by=b; vx,vy=bx-ax,by-ay; L2=vx*vx+vy*vy
    t=np.clip(((px-ax)*vx+(py-ay)*vy)/L2,0,1); return np.hypot(px-(ax+t*vx),py-(ay+t*vy))
def setm(mask2d, smask, name):
    m=mask2d[:,None,:] & smask & solid
    L[m]=idx[name]
# matambre: capa externa; debajo vacío (atrás) o falda (adelante)
mat=(lab2==idx['matambre'])
setm(mat & (PY<=335), (Y-YOUT)>0.024, 'vacio'); setm(mat & (PY>335), (Y-YOUT)>0.024, 'falda')
# pecho y aguja
base=lab2
pech=(PY>=416)&(PY<=499)&(PX-XV<46)&np.isin(base,[idx['carnaza_paleta'],idx['matambre'],idx['azotillo']])
setm(pech, s>=0, 'pecho')
agu=(PY>=404)&(PY<=448)&(XD-PX<32)&np.isin(base,[idx['marucha'],idx['bife_ancho'],idx['carnaza_paleta']])
setm(agu, s>=0, 'aguja')
# chingolo interno
ch=(((PX-98)/21.0)**2+((PY-452)/14.0)**2)<1
setm(ch,(s>0.1)&(s<0.9),'chingolo')
# polígonos de cara interna
for n,th in (('asado',0.6),('falda',0.8),('roast_beef',0.5),('brazuelo',0.72),('cogote',0.75),('espinazo',0.5),('tortuguita',0.5),('nalga_adentro',0.5)):
    setm(poly(n), s<th, n)
setm((PY>=255)&(PY<=355)&(XD-PX<21), s<0.47, 'lomo')
L[(L==idx['azotillo'])&(s<0.76)]=idx['cogote']
# matambre: músculo cutáneo, lámina de ~1,3 cm sobre la cara externa del costillar y el vacío
_u=np.clip((XD-PX)/np.maximum(XD-XV,1),0,1)
_mz=((PY>=285)&(PY<=405)&(_u>0.38))[:,None,:]&np.isin(L,[idx['asado'],idx['vacio'],idx['matambre'],idx['falda']])&((Y-YOUT)<0.021)&solid
_fp=_mz.any(1); _fp=ndimage.binary_closing(ndimage.binary_opening(_fp,iterations=2),iterations=4); _fp=ndimage.binary_fill_holes(_fp)
_fp=ndimage.gaussian_filter(_fp.astype(np.float32),2.0)>0.5
_mz=_fp[:,None,:]&np.isin(L,[idx['asado'],idx['vacio'],idx['matambre'],idx['falda']])&((Y-YOUT)<0.021)&solid
L[_mz]=idx['matambre']
L[(L==idx['matambre'])&((Y-YOUT)>=0.021)&(PY>335)[:,None,:]]=idx['falda']
L[(L==idx['matambre'])&((Y-YOUT)>=0.021)&(PY<=335)[:,None,:]]=idx['vacio']
# tapa de asado (flat): el pectoral profundo sube cubriendo la parte delantera y alta del costillar
_uu=np.clip((XD-PX)/np.maximum(XD-XV,1),0,1)
_fl=((PY>=384)&(PY<=424)&(_uu>0.45)&(_uu<0.90))[:,None,:]&np.isin(L,[idx['asado'],idx['roast_beef']])&((Y-YOUT)<0.028)&solid
L[_fl]=idx['pecho']
# ---- muslo por primitivas musculares (forma anatómica) ----
_mid=(XD+XV)/2.0
SV=0.00512
L[(L==idx['tortuguita'])&(PY>176)[:,None,:]]=idx['nalga_adentro']
L[(L==idx['cuadril'])&(s<0.30)&(PY<=240)[:,None,:]]=idx['nalga_adentro']
legR=(np.isin(L,[idx['nalga_afuera'],idx['bola_lomo']])&(PY<=216)[:,None,:]|(L==idx['nalga_adentro']))&solid
zz_,yy_,xx_=np.nonzero(legR)
lpx=PX[zz_,xx_]; lpy=PY[zz_,xx_]; ly=yv[yy_]; lyi=Yin[zz_,xx_]; lyo=Yout[zz_,xx_]; lmid=_mid[zz_,xx_]; lxd=XD[zz_,xx_]
# peceto: cápsula a lo largo del borde caudal, metida 6-7 cm hacia adentro
def _surf(px,py):
    zi=int(np.clip(round((py-ys[0])/step),0,len(ys)-1)); xi=int(np.clip(round((px-xs[0])/step),0,len(xs)-1)); return Yin[zi,xi],Yout[zi,xi]
_A=[]; 
for py_ in (150,206):
    xd_=float(XD[int(round((py_-ys[0])/step)),0]); px_=xd_-10.0; yi_,yo_=_surf(px_,py_)
    _A.append(np.array([px_*SV, min(yo_+0.05, yi_-0.05), py_*SV]))
P=np.stack([lpx*SV,ly,lpy*SV],1); ab=_A[1]-_A[0]; t=np.clip(((P-_A[0])@ab)/(ab@ab),0,1)
dpec=np.linalg.norm(P-(_A[0]+t[:,None]*ab),axis=1)/(0.022+0.026*np.sin(np.pi*t)**0.5)
_fm=trimesh.load(_W+'/vol/bones/femur_L.ply'); _fv=_fm.vertices; _fc=_fv.mean(0); _,_,_vt=np.linalg.svd(_fv-_fc,full_matrices=False); _ax=_vt[0]
_pr=(_fv-_fc)@_ax; _F0=_fc+_ax*_pr.min(); _F1=_fc+_ax*_pr.max()
W3=np.stack([(lpx-95)*SV,ly,(520-lpy)*SV],1); _fab=_F1-_F0; _ft=np.clip(((W3-_F0)@_fab)/(_fab@_fab),0,1)
dfem=np.linalg.norm(W3-(_F0+_ft[:,None]*_fab),axis=1)
def _ell(cx,cy,cyY,rx,ry,rY): return np.sqrt(((lpx-cx)*SV/rx)**2+((lpy-cy)*SV/ry)**2+((ly-cyY)/rY)**2)
sc=np.stack([
  dpec,                                         # 0 peceto (cápsula)
  (1-(lyi-ly)/np.maximum(lyi-lyo,1e-3))/0.28+np.maximum(0,lmid-2-lpx)/7.0,   # 1 cuadrada: capa lateral
  ((lyi-ly)/np.maximum(lyi-lyo,1e-3))/0.67+np.maximum(0,lmid+4-lpx)/9.0+np.maximum(0,179-lpy)/4.0,     # 2 nalga: capa medial (caudal)
  np.full(len(lpx),9.),                         # 3 tapa (se asigna después)
  _ell(78,190,-0.125,0.105,0.10,0.095)*0.70,    # 4 bola de lomo: pelota craneal
],1)
win=sc.argmin(1)
_tg=(win==1)&(lpy<186)&(((lyi-ly)/np.maximum(lyi-lyo,1e-3))<0.86)
_o=sc[:,[0,1,2]].argmin(1); _o=np.array([0,1,2])[_o]
win=np.where((win==4)&(sc[:,4]>1.3*0.70),_o,win)
_far0=(win==2)&(sc[:,2]>1.35)&(lpy>212)
_far=((sc.min(1)>1.75)&(lpy>214))|(lpy>238)
# tapa de nalga: lámina oval de ~2,5 cm sobre la cara medial (plano interno) de la nalga
import pandas as _pd
_colk=zz_.astype(np.int64)*100000+xx_
_cnt=_pd.Series((win==2).astype(int)).groupby(_colk).transform('sum').to_numpy()
_nm=(win==2)&(ly>lyi-0.03); _tcx=float(lpx[_nm].mean()); _tcy=float(lpy[_nm].mean()); print('tapa centro',round(_tcx),round(_tcy))
_tp=(((lpx-_tcx)*SV/0.10)**2+((lpy-_tcy)*SV/0.13)**2<1)&(ly>lyi-0.024)&np.isin(win,[0,1,2,4])
win[_tp]=3
OV=np.full(L.shape,-1,np.int8); OV[zz_,yy_,xx_]=win
OV=OV.astype(np.int16)
# bola de lomo: pelota con 4 lóbulos del cuádriceps
_b=(win==4)
_Cb=np.array([(78-95)*SV,-0.125,(520-190)*SV])
_tc=np.clip(((_Cb-_F0)@_fab)/(_fab@_fab),0,1); _Pf=_F0+_tc*_fab; _df=(_Pf-_Cb); _df/=np.linalg.norm(_df)
_ax=_fab/np.linalg.norm(_fab); _rel=W3-_Cb
_along=_rel@_df
_rc=_rel+_df*0.03; _rc=_rc-np.outer(_rc@_ax,_ax); drec=np.linalg.norm(_rc,axis=1)
bm=np.where(_along>0.065,13,np.where(drec<0.05,12,np.where(ly<_Cb[1]+0.02,10,11)))
win=np.where(_b,bm,win)
win4=np.where(win>=10,4,win)
OV[zz_,yy_,xx_]=win
win=np.where(_far,99,win); win4=np.where(_far,99,win4); win4=np.where(_tg&(win4==1),5,win4)
cutof=np.array([idx['nalga_afuera'],idx['nalga_afuera'],idx['nalga_adentro'],idx['nalga_adentro'],idx['bola_lomo'],idx['tortuguita']])
_w4=np.where(win4==99,0,win4); L[zz_,yy_,xx_]=np.where(win4==99,idx['cuadril'],cutof[_w4])
# entraña: cinta del diafragma sobre la cara interna, siguiendo el arco costal
_d1=segd(PX,PY,(54,393),(118,323)); _d2=segd(PX,PY,(116,323),(114,292))
_w1=10.5*(0.55+0.45*np.clip((PY-323)/70,0,1))   # se afina hacia arriba
band=(_d1<_w1)|(_d2<7)
L[(L==idx['entrana'])]=idx['asado']
thick=np.where(_d2<7,0.040,0.020)[:,None,:]
m=band[:,None,:]&solid&(Y>YIN-thick)&(Y<=YIN)
L[m]=idx['entrana']
# arañita: músculo chico en la cavidad pélvica (cara interna del coxal)
ar=(((PX-120)/11.0)**2+((PY-236)/15.0)**2)<1
L[ar[:,None,:]&solid&(Y>YIN-0.04)&(Y<=YIN)]=idx['aranita']
from procbone import fill_spine
print('spine fill vox',fill_spine(L,solid,idx))
from procbone import regularize
from procbone import slab
print('pecho slab',slab(L,solid,idx,idx['pecho']))
print('pecho reg',regularize(L,solid,idx['pecho'],3,2))
print('asado reg',regularize(L,solid,idx['asado'],2,1))
print('falda reg',regularize(L,solid,idx['falda'],2,1))
from procbone import cap_thickness, thicken_in
from procbone import relabel_ventral
print('zsplit',relabel_ventral(L,solid,idx))
print('asado cap',cap_thickness(L,solid,idx,idx['asado'],17))
print('pecho thick',thicken_in(L,solid,idx,idx['pecho'],22))
print('falda thick',thicken_in(L,solid,idx,idx['falda'],30))
print('pecho reg2',regularize(L,solid,idx['pecho'],2,2))
print('falda reg2',regularize(L,solid,idx['falda'],3,2))
from procbone import clean_cut
for _n,_o3,_o2 in (('tortuguita',2,0),('carnaza_paleta',2,0),('marucha',2,0),('cogote',2,0),('brazuelo',2,0),('garron',1,0),('chingolo',2,0),('nalga_adentro',2,0),('nalga_afuera',1,0),('bola_lomo',1,0),('cuadril',1,0),('aguja',1,0),('lomo',1,0),('pecho',2,0),
                   ('matambre',0,3),('falda',2,3),('vacio',0,2),('asado',0,2),('colita_cuadril',1,0),('azotillo',1,0),('roast_beef',1,0)):
    if _n in idx: print('clean',_n,clean_cut(L,solid,idx,idx[_n],_o3,_o2))
from procbone import loin_template, LOIN
print('loin',loin_template(L,solid,idx))
from procbone import rib_template
print('rib',rib_template(L,solid,idx))
from procbone import LOIN2
PART=np.zeros(L.shape,np.int8)
for _D in (LOIN,LOIN2):
    if 'part' in _D: PART=np.where(_D['part']>0,_D['part'],PART).astype(np.int8)
_m=PART>0; _,_pi=ndimage.distance_transform_edt(~_m,return_indices=True); PARTN=PART[_pi[0],_pi[1],_pi[2]]; del _pi
print('parts',np.bincount(PART.ravel(),minlength=7).tolist())
from procbone import round_leg
print('foreleg',round_leg(L,solid,idx,idx['brazuelo'],88))
from procbone import forearm
print('forearm',forearm(L,solid,idx,(xs[0]-95)*S,(520-ys[0])*S,yv[0],VOX,_W+'/vol/bones'))
g=np.where(solid&(g<=0),VOX*2.0,g)   # el relleno hasta la columna es cuerpo: que la malla no lo recorte
L[~solid]=-1
L[L==idx['canilla']]=-1
# ---- huesos reales: vaciar la carne ----
import glob
X0=(xs[0]-95)*S; Z0=(520-ys[0])*S; Y0=yv[0]
boneM=np.zeros(L.shape,bool); boneT=np.zeros(L.shape,np.int8)
def _btype(f):
    b=os.path.basename(f)
    for k,c in (('ribs',1),('vertebrae-thoracic',2),('vertebrae-lumbar',3),('vertebrae-cervical',4),('atlas',4),('axis',4),('sternum',5),('cartilago',6),('humerus',7),('radius',7),('ulna',7),('carpus',7),('tibia',8),('tarsus',8)):
        if b.startswith(k): return c
    return 9
import os
for f in sorted(glob.glob(_W+'/vol/bones/*.ply')):
    _isc='cartilago' in f
    bm=trimesh.load(f,process=False)
    v=bm.vertices
    vg=bm.voxelized(VOX*0.9)
    pts=vg.points
    iz=np.round((Z0-pts[:,2])/VOX).astype(int); iy=np.round((pts[:,1]-Y0)/VOX).astype(int); ix=np.round((pts[:,0]-X0)/VOX).astype(int)
    ok=(iz>=0)&(iz<NZ)&(iy>=0)&(iy<NY)&(ix>=0)&(ix<NX)
    m=np.zeros(L.shape,bool); m[iz[ok],iy[ok],ix[ok]]=True
    z0,z1=max(iz[ok].min()-3,0),min(iz[ok].max()+4,NZ); y0,y1=max(iy[ok].min()-3,0),min(iy[ok].max()+4,NY); x0,x1=max(ix[ok].min()-3,0),min(ix[ok].max()+4,NX)
    sub=m[z0:z1,y0:y1,x0:x1]
    sub=ndimage.binary_closing(sub,iterations=2)
    sub=ndimage.binary_fill_holes(sub)
    _bt=boneT[z0:z1,y0:y1,x0:x1]; _bt[sub&(_bt==0)]=_btype(f)
    if not _isc: boneM[z0:z1,y0:y1,x0:x1]|=sub
Lfull=L.copy()
np.savez_compressed(_W+'/vol/lfull.npz',L=Lfull,names=np.array(NAMES),X0=X0,Z0=Z0,Y0=Y0,VOX=VOX,Yout=Yout,xs0=xs[0],ys0=ys[0],step=step)
_uv=np.clip((XD-PX)/np.maximum(XD-XV,1),0,1)
prot=(np.isin(L,[idx['asado'],idx['vacio']])&(_uv>0.8)[:,None,:])|np.isin(L,[idx['nalga_adentro'],idx['nalga_afuera'],idx['falda'],idx['pecho'],idx['matambre']])|(L==idx['matambre'])|((Y-YOUT)<0.03)|(np.isin(L,[idx['asado'],idx['vacio'],idx['falda']])&((Y-YOUT)<0.05))|(L==idx['aranita'])|(L==idx['entrana'])|(((Y-YOUT)<0.024)&(L!=idx['garron'])&(L!=idx['brazuelo']))
BCUT={'asado':1,'falda':1,'pecho':1,'bife_ancho':1,'bife_angosto':1,'aguja':1,'cogote':1,'espinazo':1,'brazuelo':1,'garron':1}
from procbone import proc_bones
PB=proc_bones(Lfull,idx,X0=X0,Z0=Z0,VOX=VOX)
PBB=np.zeros(L.shape,np.int8); PBC=np.zeros(L.shape,bool)
for _c,(_b,_cm) in PB.items(): PBB[_b]=idx[_c]+1; PBC|=_cm
np.savez_compressed(_W+'/vol/bonevox.npz',PBB=PBB,PBC=PBC)
_inb=np.isin(Lfull,[idx[c] for c in list(BCUT)+['lomo'] if c in idx])
boneM=(boneM&~prot&~_inb)|(PBB>0)|PBC
L[boneM]=-1
print('bone vox',int(boneM.sum()),'meat vox',int((L>=0).sum()))
present=[n for n in NAMES if (L==idx[n]).any() and n not in ('hueso','canilla')]
print('labels',present,'t',round(time.time()-t0,1)); sys.stdout.flush()
np.savez_compressed(_W+'/vol/labels.npz',L=L,g=g)
# mallas
def to_world(v):
    # v: (z,y,x) índices -> mundo
    iz,iy,ix=v[:,0],v[:,1],v[:,2]
    px=xs[0]+ix*step; py=ys[0]+iz*step
    X=(px-95)*S; Z=(520-py)*S; Yw=yv[0]+iy*VOX
    return np.stack([X,Yw,Z],1)
np.save('/tmp/Lfinal.npy',L); np.save('/tmp/OV.npy',OV)
BONEMASK=(L==-1)&solid
gs=np.clip(g/VOX,-6,6)
out={}; total=0
TARGET_PER_M2=12000
DECIM=True

C1=lambda f,v: np.full(f['s'].shape,v,np.float32)
def pec(f):
    # semitendinoso: tubo a lo largo del borde caudal de la pierna, ~9 cm de diámetro
    t=np.clip((f['py']-146)/72,0,1); r=0.012+0.040*np.sin(np.pi*t)**0.55
    cx=f['xd']-9-3*np.sin(np.pi*t); yc=f['yout']+np.minimum(0.06,(f['yin']-f['yout'])*0.42)
    d=np.hypot((f['px']-cx)*0.00512*1.0, f['y']-yc)
    return d/np.maximum(r,1e-3)+ (f['py']<146)*5+(f['py']>220)*5
MUSCLES={
 'nalga_afuera':[('peceto',lambda f:(f['ov']!=0)*9.),('cuadrada',lambda f:(f['ov']!=1)*9.+.5)],
 'nalga_adentro':[('tapa_nalga',lambda f:(f['ov']!=3)*9.),('semimembranoso',lambda f:(f['ov']==3)*9.+.5)],
 'bola_lomo':[('vasto_lateral',lambda f:np.where(f['ov']>=10,(f['ov']!=10)*9.,(1-f['s'])*4)),('vasto_medial',lambda f:np.where(f['ov']>=10,(f['ov']!=11)*9.,f['s']*4)),('recto_femoral',lambda f:np.where(f['ov']>=10,(f['ov']!=12)*9.,9.)),('vasto_intermedio',lambda f:np.where(f['ov']>=10,(f['ov']!=13)*9.,1.5))],
 'cuadril':[('tapa_cuadril',lambda f:(f['y']-f['yout'])/0.042+np.maximum(0,212-f['py'])/6.),('corazon_cuadril',lambda f:C1(f,1.0))],
 'tortuguita':[('gastrocnemio_lat',lambda f:(1-f['sr'])*3),('gastrocnemio_med',lambda f:f['sr']*3),('flexor',lambda f:np.hypot(f['px']-100,f['py']-178)/5+.3)],
 'garron':[('extensores',lambda f:(1-f['s'])*3),('flexores',lambda f:f['s']*3)],
 'bife_angosto':[('ojo',lambda f:(f['part']!=1)*9.+.5),('cordon',lambda f:(f['part']!=2)*9.+.5)],
 'bife_ancho':[('tapa_bife',lambda f:(f['part']!=6)*9.+.5),('ojo',lambda f:(f['part']!=1)*9.+.5),('espinal',lambda f:(f['part']!=5)*9.+.5)],
 'lomo':[('psoas_menor',lambda f:(f['part']!=4)*9.+.5),('psoas_mayor',lambda f:(f['part']!=3)*9.+.5)],
 'asado':[('serrato',lambda f:(1-f['s'])*6),('intercostales',lambda f:C1(f,1.3))],
 'vacio':[('oblicuo_ext',lambda f:f['sr']*2),('oblicuo_int',lambda f:(1-f['sr'])*2)],
 'falda':[('pectoral_caudal',lambda f:(f['y']-f['yout'])/0.055),('recto_transverso',lambda f:C1(f,1.0))],
 'carnaza_paleta':[('triceps_lateral',lambda f:(1-f['sr'])*2.4),('triceps_largo',lambda f:f['sr']*1.6+.2)],
 'aguja':[('romboides',lambda f:(1-f['s'])*3+(f['xd']-f['gx'])/20),('longisimo',lambda f:np.abs(f['s']-.5)*3),('serrato',lambda f:f['s']*3)],
 'cogote':[('trapecio_cerv',lambda f:(1-f['sr'])*3),('esplenio',lambda f:np.abs(f['sr']-.5)*3),('largo_cuello',lambda f:f['sr']*3)],
 'pecho':[('pectoral_sup',lambda f:(1-f['sr'])*2.2+(f['py']<419)*5.),('pectoral_prof',lambda f:f['sr']*2.2)],
 'entrana':[('entrana_fina',lambda f:f['pil']*9.+.5),('entrana_gruesa',lambda f:(1-f['pil'])*9.+.5)],
 'brazuelo':[('extensores',lambda f:(1-f['sr'])*3),('flexores',lambda f:f['sr']*3)],
}
U2=np.clip((XD-GX)/np.maximum(XD-XV,1e-3),0,1)
nzn=ndimage.gaussian_filter(np.random.default_rng(11).standard_normal(L.shape).astype(np.float32),3); nzn=nzn/np.abs(nzn).max()*0.25
def despike(m,it=4):
    import scipy.sparse as sp
    for _ in range(it):
        e=m.edges_unique; n=len(m.vertices)
        A=sp.coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr()
        deg=np.asarray(A.sum(1)).ravel(); deg[deg==0]=1
        nb=(A@m.vertices)/deg[:,None]; d=np.linalg.norm(m.vertices-nb,axis=1)
        L=np.median(m.edges_unique_length); bad=d>1.6*L
        if not bad.any(): break
        v=m.vertices.copy(); v[bad]=nb[bad]; m.vertices=v
def mesh_mask(I,n,sigmax=2.3,gapmul=1.0,coarse=True):
    zz,yy,xx=np.nonzero(I); pad=7
    z0,z1=max(zz.min()-pad,0),min(zz.max()+pad+1,NZ); y0,y1=max(yy.min()-pad,0),min(yy.max()+pad+1,NY); x0,x1=max(xx.min()-pad,0),min(xx.max()+pad+1,NX)
    Ib=I[z0:z1,y0:y1,x0:x1]
    _bm=BONEMASK[z0:z1,y0:y1,x0:x1]
    if _bm.any() and n.split('/')[0] not in BCUT: Ib=Ib|(ndimage.binary_dilation(Ib,iterations=2)&_bm)
    Ib=ndimage.binary_closing(Ib,iterations=1)|Ib
    _bc=n.split('/')[0] in BCUT
    for _it in ((2,1) if not _bc else ()):
        _op=ndimage.binary_opening(Ib,iterations=_it)
        if _op.sum()>=0.85*Ib.sum(): Ib=_op; break
    _lb,_nl=ndimage.label(Ib)
    if _nl>1:
        _sz=ndimage.sum(Ib,_lb,range(1,_nl+1)); Ib=np.isin(_lb,1+np.nonzero(_sz>=(40 if n.split('/')[0] in BCUT else max(40,0.04*_sz.max())))[0])
    Ib=ndimage.binary_fill_holes(Ib)
    if not coarse:
        for _j in range(Ib.shape[1]):
            sl=Ib[:,_j,:]
            if sl.any():
                hf=ndimage.binary_fill_holes(sl)&~sl
                if hf.any():
                    lb,nl=ndimage.label(hf); sz=ndimage.sum(hf,lb,range(1,nl+1))
                    Ib[:,_j,:]|=np.isin(lb,1+np.nonzero(sz<900)[0])
    if n.split('/')[0] in BCUT and _bm.any(): Ib&=~ndimage.binary_dilation(_bm,iterations=1)
    sd=(ndimage.distance_transform_edt(Ib)-ndimage.distance_transform_edt(~Ib)).astype(np.float32)
    sd=np.clip(sd-0.5,-8,8)
    F0=np.minimum(gs[z0:z1,y0:y1,x0:x1],sd)
    if n.split('/')[0] in ('entrana','lomo'): F0=sd          # forma propia (pilares, psoas): no recortar contra el sólido del gráfico
    gu=np.clip(g[z0:z1,y0:y1,x0:x1]/VOX,-8,8); TT=np.minimum(gu,sd); th=float(np.percentile(TT[TT>0],97)) if (TT>0).any() else 1.0
    thlo=float(np.percentile(TT[TT>0],50)) if (TT>0).any() else 1.0
    sig=float(np.clip(th*0.42,0.8,sigmax)); gap=float(np.clip(0.18*sig,0.12,0.42))*gapmul
    if _bc: sig=min(sig,0.9); gap=0.08
    F=ndimage.gaussian_filter(F0,sig)-gap
    if F.max()<=0.05: F=ndimage.gaussian_filter(F0,0.8)-0.1
    if F.max()<=0: return None
    F=np.pad(F,1,constant_values=-3)
    vtx,fc,_,_=measure.marching_cubes(F,0.0)
    vtx=vtx-1+np.array([z0,y0,x0])
    m=trimesh.Trimesh(to_world(vtx),fc[:,::-1],process=True)
    parts=m.split(only_watertight=False)
    amax=max(p.area for p in parts)
    parts=[p for p in parts if p.area>=min(amax,(0.0015 if n.split('/')[0] in BCUT else max(0.002,0.12*amax)))]
    if not parts or len(m.faces)<8: return None
    m=trimesh.util.concatenate(parts)
    trimesh.smoothing.filter_taubin(m,lamb=0.5,nu=-0.53,iterations=16)
    tgt=int(max(400,m.area*TARGET_PER_M2))
    fz=min(1.8,np.sqrt(max(len(m.faces),1)/tgt),max(1.0,thlo/2.2))
    if coarse and len(m.faces)>tgt*1.15 and fz>1.05:
        Fz=ndimage.zoom(F,1.0/fz,order=1)
        if Fz.max()>0 and min(Fz.shape)>3:
            vz,fcz,_,_=measure.marching_cubes(Fz,0.0)
            vz=vz*(np.array(F.shape)-1)/(np.array(Fz.shape)-1)-1+np.array([z0,y0,x0])
            mz=trimesh.Trimesh(to_world(vz),fcz[:,::-1],process=True)
            pz=mz.split(only_watertight=False); az=max(p.area for p in pz)
            mz=trimesh.util.concatenate([p for p in pz if p.area>=min(az,max(0.002,0.12*az))])
            trimesh.smoothing.filter_taubin(mz,lamb=0.5,nu=-0.53,iterations=12)
            m=mz
    if len(m.faces)>tgt*1.3 and DECIM:
        v2,f2=fast_simplification.simplify(m.vertices.astype(np.float32),m.faces.astype(np.int32),min(0.85 if thlo>3.0 else 0.6,1-tgt/len(m.faces)),agg=3)
        m2=trimesh.Trimesh(v2,f2,process=True)
        if m2.extents.max()<=m.extents.max()*1.02: m=m2
    m.update_faces(m.nondegenerate_faces()); m.remove_unreferenced_vertices()
    m.fix_normals(); return m
import glob as _g, os
for f_ in _g.glob(_W+'/vol/out/*.ply'): os.remove(f_)
import os
from procbone import envelope, tube, flatten_slab
for n in present:
    k=idx[n]; I=(L==k)
    if n in ('carnaza_paleta','tortuguita','nalga_adentro','nalga_afuera','cuadril','colita_cuadril','bola_lomo','azotillo','roast_beef'):
        I=envelope(I,3.0 if n=='tortuguita' else 2.6,0.30 if n=='tortuguita' else 0.42)
    if n=='carnaza_paleta': I=envelope(I,4.0,0.45)
    if n=='marucha': I=envelope(I,4.0,0.45)
    if n in ('bife_angosto','bife_ancho'):
        _b=(PBB==k+1); _I0=I.copy(); I=envelope(I|_b,2.2,0.45)
        I=(I|(_I0&(np.arange(I.shape[1])>=119)[None,:,None]))&~_b      # cara aserrada plana, carne pegada al hueso
    if n in ('brazuelo','garron','cogote'):
        _b=(PBB==k+1); I=envelope(I|_b,3.0,0.42)&~_b
    if n=='pecho':
        _b=(PBB==k+1); I=flatten_slab(envelope(I|_b,3.0,0.40))&~_b
    if n=='lomo': I=tube(I,6.0,14.0)
    ENT_T=None
    if n=='entrana':
        from procbone import twin_lobes
        _d2=segd(PX,PY,(116,323),(114,292)); _Fx=I&~(_d2<7.5)[:,None,:]
        _lb,_k=ndimage.label(_Fx); _sz=ndimage.sum(_Fx,_lb,range(1,_k+1)); _big=np.argsort(_sz)[::-1][:3]+1
        # la tira del arco costal (entraña fina) es la componente más ventral (x baja) y larga en z
        _cands=[(np.nonzero(_lb==j)[2].mean(),j) for j in _big if _sz[j-1]>2000]
        _strip=(_lb==min(_cands)[1]) if len(_cands)>1 else np.zeros_like(I)
        _F=_strip; _P2=I&~_strip
        ENT_T=twin_lobes(_P2,a=8.6,b=7.8,sep=6.0,trim=0.03,stretch=1.15)
        ENT_T&=~ndimage.binary_dilation(_F,iterations=1)
        I=(envelope(_F,1.6,0.45) if _F.any() else _F)|ENT_T
        print('ENTR fina',int(_F.sum()),'pilares',int(ENT_T.sum()))
    if n in ('nalga_adentro','nalga_afuera'): I=envelope(I,4.2,0.44)
    if n=='chingolo': I=tube(I,17.0,6.0)      # cola fina hacia craneal, cabeza gruesa hacia caudal
    if n in MUSCLES:
        zz,yy,xx=np.nonzero(I)
        feats={'s':s[zz,yy,xx]+nzn[zz,yy,xx]*0.4,'px':PX[zz,xx],'py':PY[zz,xx],'gx':GX[zz,xx],'xd':XD[zz,xx],'u':U2[zz,xx],'y':yv[yy],'yin':Yin[zz,xx],'yout':Yout[zz,xx],'ov':OV[zz,yy,xx],'part':PARTN[zz,yy,xx],'pil':(ENT_T[zz,yy,xx].astype(np.float32) if ENT_T is not None else np.zeros(len(zz),np.float32))}
        _r=feats['s'].argsort().argsort(); feats['sr']=(_r/max(len(_r)-1,1)).astype(np.float32)
        sc=np.stack([fn(feats)+nzn[zz,yy,xx] for _,fn in MUSCLES[n]],1)
        alive=np.ones(sc.shape[1],bool)
        for it in range(3):
            lab=np.where(alive[None,:],sc,np.inf).argmin(1)
            cnt=np.bincount(lab,minlength=sc.shape[1])
            small=(cnt<300)&alive
            if small.any(): print('     small',n,[MUSCLES[n][j][0] for j in np.nonzero(small)[0]],cnt[small])
            if not small.any() or alive.sum()-small.sum()<1: break
            alive&=~small
        # suavizado por mayoría (one-hot + gauss) sin perder vóxeles
        z0,z1=zz.min(),zz.max()+1; y0,y1=yy.min(),yy.max()+1; x0,x1=xx.min(),xx.max()+1
        ids=[j for j in range(sc.shape[1]) if alive[j]]
        prob=[]
        for j in ids:
            V=np.zeros((z1-z0,y1-y0,x1-x0),np.float32); V[zz-z0,yy-y0,xx-x0]=(lab==j); prob.append(ndimage.gaussian_filter(V,1.0))
        P=np.stack(prob,0); best=np.array(ids)[P[:,zz-z0,yy-y0,xx-x0].argmax(0)]
        Lsub=np.full(I.shape,-1,np.int8); Lsub[zz,yy,xx]=best
        ms=[]; parts=[]
        for j in ids:
            mn=MUSCLES[n][j][0]; Ij=(Lsub==j)
            if Ij.sum()<50: print('     drop',mn,Ij.sum()); continue
            if mn=='semimembranoso': np.save('/tmp/Ij.npy',Ij)
            mm=mesh_mask(Ij,n+'/'+mn,1.5,0.55,False)
            if mm is None: print('     nomesh',mn,Ij.sum()); continue
            mm.export(f'{_W}/vol/out/{n}__{mn}.ply'); parts.append(mm); ms.append(mn)
        m=trimesh.util.concatenate(parts)
        print('  ',n,'músculos:',ms)
    else:
        m=mesh_mask(I,n)
        m.export(f'{_W}/vol/out/{n}__{n}.ply')
    m.export(f'{_W}/vol/out/{n}.ply')
    out[n]={'faces':len(m.faces),'area':round(m.area,3)}
    total+=len(m.faces)
json.dump(out,open(_W+'/vol/out/stats.json','w'),indent=1)
print('TOTAL faces',total,'t',round(time.time()-t0,1))
