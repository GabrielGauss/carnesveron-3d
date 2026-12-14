import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
# Huesos procedurales para cortes con hueso: alineados con la carne del corte, sin desfase con el esqueleto del atlas.
import numpy as np
from scipy import ndimage
def rib_maps(NZ,NX,X0,Z0,VOX,hw=3.2):
    """Recorrido real (curvo e inclinado) de cada costilla y cartílago costal, tomado del atlas en el plano lateral (z,x)."""
    import trimesh,glob,re,os
    out={}
    for kind,pat in (('rib',_W+'/vol/bones/ribs_*_L.ply'),('cart',_W+'/vol/bones/cartilago_*.ply')):
        DZ=np.full((NZ,NX),99.); K=np.zeros((NZ,NX),int); fits=[]
        for f in glob.glob(pat):
            k=int(re.findall(r'\d+',os.path.basename(f))[0])
            v=trimesh.load(f,process=False).vertices
            iz=(Z0-v[:,2])/VOX; ix=(v[:,0]-X0)/VOX
            xb=np.round(ix).astype(int)
            xs=np.unique(xb); zc=np.array([np.median(iz[xb==x]) for x in xs])
            spread=np.array([np.subtract(*np.percentile(iz[xb==x],[90,10])) for x in xs])
            keep=spread<7; xs=xs[keep]; zc=zc[keep]
            if len(xs)<3: continue
            full=np.arange(xs.min(),xs.max()+1); cf=np.polyfit(xs,zc,1); fits.append((kind,k,xs,zc,cf,full))
            continue
        if fits:
            msl=float(np.median([cf[0] for *_,cf,_ in fits]))
            for kind_,k,xs,zc,cf,full in fits:
                b=float(np.median(zc-msl*xs)); zcf=msl*full+b     # costillas paralelas, como en la foto del asado
                for x,z in zip(full,zcf):
                    if x<0 or x>=NX: continue
                    for zz in range(int(z-hw-1),int(z+hw+2)):
                        if 0<=zz<NZ:
                            d=abs(zz-z)
                            if d<DZ[zz,x]: DZ[zz,x]=d; K[zz,x]=k
        out[kind]=(DZ,K)
    return out

def proc_bones(Lf,idx,X0=None,Z0=None,VOX=0.004):
    NZ,NY,NX=Lf.shape
    out={}   # cut -> (mask_bone, mask_cart)
    zi=np.arange(NZ)[:,None,None]; yi=np.arange(NY)[None,:,None]; xi=np.arange(NX)[None,None,:]
    def colstats(R):
        any_y=R.any(1)                                   # (z,x)
        ymax=np.where(any_y,NY-1-np.argmax(R[:,::-1,:],1),-1)
        ymin=np.where(any_y,np.argmax(R,1),NY)
        anyx=R.any(2)                                    # (z,y)
        zx=R.any(1)
        xlo=np.where(zx.any(1),np.argmax(zx,1),-1); xhi=np.where(zx.any(1),NX-1-np.argmax(zx[:,::-1],1),-1)
        return ymax,ymin,xlo,xhi
    # ---- tren de bifes: vértebra partida al medio + costilla / apófisis transversa ----
    for c,nv,rib in (('aguja',3,True),('bife_ancho',7,True),('cogote',5,False),('espinazo',4,False)):
        if c not in idx: continue
        R=(Lf==idx[c])
        if R.sum()<50: continue
        ymax,ymin,xlo,xhi=colstats(R)
        zs=np.nonzero(R.any((1,2)))[0]; z0,z1=zs.min(),zs.max()+1; Lv=(z1-z0)/nv
        ph=((zi-z0)%Lv)/Lv                                # fase dentro de la vértebra 0..1
        vk=np.floor((zi-z0)/Lv)                           # vértebra (0 = craneal o caudal según eje)
        xl=np.where(xlo>=0,xlo,0).astype(float)[:,None,None]; xh=np.where(xhi>=0,xhi,0).astype(float)[:,None,None]
        _zy=R.any(2); ym=np.where(_zy.any(1),NY-1-np.argmax(_zy[:,::-1],1),0).astype(float)[:,None,None]
        body_c_x=xl+np.minimum(10,(xh-xl)*0.30); rb=np.minimum(8.5,(xh-xl)*0.24)
        body=((xi-body_c_x)**2+(yi-ym)**2<rb**2)&(ph>0.06)&(ph<0.97)
        spin=(yi>=ym-3)&(xi>=body_c_x)&(xi<=xh-4)&(ph>0.18)&(ph<0.70)
        bone=body|spin
        if rib:
            ylim=ymin[:,None,:]+6
            ribm=(xi>=xl+2)&(xi<=xl+5.5)&(yi>=np.maximum(ylim,ym-30))&(ph>0.30)&(ph<0.62)
            if rib=='mix':   # T11-T13 (3 caudales del bife angosto llevan costilla, el resto apófisis transversas cortas)
                k=np.floor((zi-z0)/Lv); has_rib=(k>=nv-3)
                ribm=np.where(has_rib,ribm,(xi>=xl)&(xi<=xl+3)&(yi>=ym-30)&(ph>0.25)&(ph<0.70))
            bone|=ribm
        _sx=np.zeros((1,1,7),bool); _sx[0,0,:]=True
        bb=bone&R&ndimage.binary_erosion(R,structure=_sx); bb=bb|np.roll(bb,1,axis=1)   # la sierra deja el hueso apenas saliente en la cara media
        out[c]=(bb,np.zeros_like(R))
    # ---- bife angosto: como un T-bone, la vértebra lumbar (cuerpo y apófisis transversa) entre el bife y el lomo ----
    if 'bife_angosto' in idx and 'lomo' in idx:
        R=(Lf==idx['bife_angosto']); Lo=(Lf==idx['lomo'])
        if R.sum()>50 and Lo.sum()>50:
            zs=np.nonzero(R.any((1,2)))[0]; z0,z1=zs.min(),zs.max()+1; nv=9; Lv=(z1-z0)/nv
            ph=((zi-z0)%Lv)/Lv
            near=ndimage.binary_dilation(Lo,iterations=3)
            tproc=R&near&(ph>0.12)&(ph<0.88)                       # apófisis transversa / cuerpo, contra el lomo
            _zx=R.any(1); _xl=np.where(_zx.any(1),np.argmax(_zx,1),0).astype(float); _xh=np.where(_zx.any(1),NX-1-np.argmax(_zx[:,::-1],1),0).astype(float)
            tproc&=(xi<=(_xl+0.5*(_xh-_xl))[:,None,None])          # solo la mitad de abajo (bajo el ojo), donde va la transversa
            _zy=R.any(2); ymz=np.where(_zy.any(1),NY-1-np.argmax(_zy[:,::-1],1),0).astype(float)[:,None,None]
            spin=R&(yi>=ymz-3)&(ph>0.2)&(ph<0.7)                    # apófisis espinosa en el borde medial alto
            _st=np.zeros((3,3,3),bool); _st[:,1,:]=True
            Rin=ndimage.binary_erosion(R,_st,iterations=2)            # sin asomar por arriba, abajo ni los extremos
            bb=tproc&Rin
            if 'bone' in LOIN: bb=LOIN['bone']&(R|ndimage.binary_dilation(R,iterations=1))
            out['bife_angosto']=(bb,np.zeros_like(R))
    if 'bone' in LOIN2 and 'bife_ancho' in idx:
        out['bife_ancho']=(LOIN2['bone'].copy(),np.zeros(Lf.shape,bool))
    # ---- costillar: costillas con su recorrido real, embebidas contra la cara interna (pleura) ----
    RM=rib_maps(NZ,NX,X0,Z0,VOX) if X0 is not None else None
    for c in ('asado','falda'):
        if c not in idx or RM is None: continue
        R=(Lf==idx[c])
        if R.sum()<50: continue
        ymax,ymin,xlo,xhi=colstats(R)
        thick=R.sum(1)                                   # (z,x)
        yc=(np.where(ymax>=0,ymax,0)-2.4)[:,None,:].astype(float)
        bone=np.zeros_like(R); cm=np.zeros_like(R)
        for kind,ry in (('rib',1.9),('cart',1.7)):
            DZ,K=RM[kind]
            ok=(thick>=(9 if c=='falda' else 6))[:,None,:]
            rod=((DZ[:,None,:]/2.7)**2+((yi-yc)/ry)**2<1)&ok&R
            if kind=='rib': bone|=rod
            else: cm|=rod&~bone
        if c=='asado': cm[:]=False
        if c=='falda':   # costillas y cartílagos bien adentro de la falda: sin dientes en el borde
            _sx=np.zeros((1,1,7),bool); _sx[0,0,:]=True; _Ri=ndimage.binary_erosion(R,structure=_sx)
            bone&=_Ri; cm&=_Ri
        out[c]=(bone,cm)
    # el pecho se vende sin hueso (IPCVA: se descarta el esternón y los extremos de las costillas)
    # ---- patas: diáfisis cilíndrica centrada a lo largo del eje del corte (osobuco) ----
    for c,rad in (('brazuelo',5.5),('garron',4.8)):
        if c not in idx: continue
        R=(Lf==idx[c])
        if R.sum()<50: continue
        P=np.argwhere(R).astype(float); cen=P.mean(0); u,sv,vt=np.linalg.svd(P-cen,full_matrices=False); ax=vt[0]
        t=(P-cen)@ax; tb=np.floor((t-t.min())/3).astype(int)
        cs=np.zeros((tb.max()+1,3)); cn=np.bincount(tb)
        for d in range(3): cs[:,d]=np.bincount(tb,weights=P[:,d])/np.maximum(cn,1)
        cs=ndimage.uniform_filter1d(cs,5,axis=0)
        dd=np.linalg.norm((P-cs[tb])-np.outer(((P-cs[tb])@ax),ax),axis=1)
        cnz=cn.astype(float); okb=cnz>=0.45*cnz.max()
        keep=(dd<rad)&okb[tb]
        B=np.zeros_like(R); q=P[keep].astype(int); B[q[:,0],q[:,1],q[:,2]]=True
        out[c]=(B,np.zeros_like(R))
    st=np.zeros((3,3,3),bool); st[:,1,:]=True
    for c in list(out):
        if c in ('brazuelo','garron'): continue
        R=(Lf==idx[c]); Ri=ndimage.binary_erosion(R,st,iterations=1)
        b,cm=out[c]; Rp=Ri|np.roll(Ri,1,axis=1)
        out[c]=(b&(Rp if c in ('aguja','cogote','espinazo','pecho') or (c=='bife_ancho' and 'bone' not in LOIN2) else (R if c in ('bife_angosto','bife_ancho') else Ri)),cm&Ri)
    return out

def fill_spine(L,solid,idx,ymid=124):
    """Lleva la carne de los cortes del tren (y aguja/espinazo) hasta la línea media, donde está la columna:
    el bife con hueso es músculo pegado a la vértebra, sin hueco entre ambos."""
    NZ,NY,NX=L.shape; add=0
    for c in ('aguja','bife_ancho','espinazo','pecho'):
        if c not in idx: continue
        k=idx[c]; R=(L==k)&solid
        for z in np.nonzero(R.any((1,2)))[0]:
            sl=R[z]                      # (y,x)
            xs=np.nonzero(sl.any(0))[0]
            for x in xs:
                yb=np.nonzero(sl[:,x])[0].max()
                if yb>=ymid: continue
                seg=slice(yb+1,ymid+1)
                free=(~solid[z,seg,x])|(L[z,seg,x]<0)
                if free.all():
                    L[z,seg,x]=k; solid[z,seg,x]=True; add+=free.sum()
                else:
                    # rellenar hasta el primer vóxel ocupado por otro corte
                    j=np.argmin(free); 
                    if j>0: s2=slice(yb+1,yb+1+j); L[z,s2,x]=k; solid[z,s2,x]=True; add+=j
    return add

def regularize(L,solid,k,close_it=2,open_it=2):
    """Corte macizo y prolijo: cierra huecos y quita alas finas (las reasigna al corte vecino más cercano)."""
    R=(L==k)&solid
    C=ndimage.binary_closing(R,iterations=close_it)&solid&((L==k)|(L<0))
    R2=R|C
    R2=ndimage.binary_fill_holes(R2)&(R|(solid&(L<0)))|R2
    O=ndimage.binary_opening(R2,iterations=open_it)
    lb,nl=ndimage.label(O)
    if nl>1:
        sz=ndimage.sum(O,lb,range(1,nl+1)); O=lb==(1+int(np.argmax(sz)))
    lost=R2&~O
    L[O]=k
    if lost.any():
        other=(L>=0)&(L!=k)&solid
        _,ind=ndimage.distance_transform_edt(~other,return_indices=True)
        L[lost]=L[ind[0][lost],ind[1][lost],ind[2][lost]]
    solid|=O
    return int(O.sum()),int(lost.sum())

def slab(L,solid,idx,k,minth=15,steal=('carnaza_paleta','roast_beef')):
    """Pecho como losa continua: huella sin agujeros y espesor mínimo, robando a los vecinos de adentro."""
    R=(L==k)&solid; foot=R.any(1)
    foot=ndimage.binary_fill_holes(ndimage.binary_closing(foot,iterations=3))
    foot=ndimage.binary_opening(foot,iterations=6)
    lb,nl=ndimage.label(foot)
    if nl>1: sz=ndimage.sum(foot,lb,range(1,nl+1)); foot=lb==(1+int(np.argmax(sz)))
    has=R.any(1)
    y0=np.where(has,np.argmax(R,1),-1)
    _,(iz,ix)=ndimage.distance_transform_edt(~has,return_indices=True)
    y0f=y0[iz,ix]
    ok_lab=[idx[s] for s in steal if s in idx]+[k]
    NY=L.shape[1]; n=0
    for z,x in zip(*np.nonzero(foot)):
        a=y0f[z,x]
        if a<0: continue
        for y in range(a,min(NY,a+minth)):
            l=L[z,y,x]
            if solid[z,y,x] and (l in ok_lab or l<0):
                if l!=k: n+=1
                L[z,y,x]=k; solid[z,y,x]=True
            else: break
    out_=(L==k)&solid&~foot[:,None,:]
    if out_.any():
        other=(L>=0)&(L!=k)&solid
        _,ind=ndimage.distance_transform_edt(~other,return_indices=True)
        L[out_]=L[ind[0][out_],ind[1][out_],ind[2][out_]]
    return n


def cap_thickness(L,solid,idx,k,maxth,keep_out=('matambre',)):
    """El asado es una placa de espesor parejo: lo que sobra hacia afuera (bajo la paleta) pasa al corte vecino."""
    R=(L==k)&solid
    NY=L.shape[1]
    any_=R.any(1); ymax=np.where(any_,NY-1-np.argmax(R[:,::-1,:],1),-1)
    yi=np.arange(NY)[None,:,None]
    excess=R&(yi<(ymax[:,None,:]-maxth+1))
    if excess.any():
        other=(L>=0)&(L!=k)&solid&~np.isin(L,[idx[s] for s in keep_out if s in idx])
        _,ind=ndimage.distance_transform_edt(~other,return_indices=True)
        L[excess]=L[ind[0][excess],ind[1][excess],ind[2][excess]]
    return int(excess.sum())

def thicken_in(L,solid,idx,k,minth,ymid=124):
    """Engrosa hacia adentro (hacia la línea media) los cortes del piso del tórax: pecho y falda son macizos."""
    R=(L==k)&solid; NY=L.shape[1]; n=0
    any_=R.any(1)
    y0=np.where(any_,np.argmax(R,1),-1)          # cara externa del corte
    for z,x in zip(*np.nonzero(any_)):
        a=y0[z,x]
        for y in range(a,min(ymid+1,a+minth)):
            l=L[z,y,x]
            if l==k: continue
            if l<0 or not solid[z,y,x]:
                L[z,y,x]=k; solid[z,y,x]=True; n+=1
            else: break
    return n


def relabel_ventral(L,solid,idx):
    """Nomenclador IPCVA: pecho = extremo esternal de las costillas 1 a 6; falda = costillas 7 a 10 (y siguientes)."""
    A=(L==idx['asado'])&solid; zs=np.nonzero(A.any((1,2)))[0]; z0,z1=zs.min(),zs.max()
    S=np.isin(L,[idx['pecho'],idx['falda']])&solid
    zcaud0=z1-10.5/13*(z1-z0); _S=S.copy(); _S[:int(zcaud0)]=False
    cnt=np.cumsum(_S.sum((1,2)))
    zsplit=int(np.searchsorted(cnt,0.47*cnt[-1]))   # reparto de peso pecho/falda como en la media res real (3,8 y 3,5 kg)
    zi=np.arange(L.shape[0])[:,None,None]
    zcaud=z1-10.5/13*(z1-z0)                       # detrás de la costilla 10 el extremo ventral queda con el asado
    L[S&(zi>=zsplit)]=idx['pecho']; L[S&(zi<zsplit)]=idx['falda']   # la falda sigue hasta las costillas falsas y flotantes
    # lo que sube por la pared por encima del borde ventral del asado es asado (no falda)
    A=(L==idx['asado'])&solid; xa=np.where(A.any(1).any(1)[:,None],0,0)
    Ax=A.any(1)                                       # (z,x)
    NX=L.shape[2]; xmin=np.where(Ax.any(1),np.argmax(Ax,1),NX)
    xi=np.arange(NX)[None,None,:]
    up=(L==idx['falda'])&(xi>xmin[:,None,None]+3)
    L[up]=idx['asado']
    return float(zsplit)

def clean_cut(L,solid,idx,k,open3d=0,open2d=0,keep_frac=0.3):
    """Un corte = una pieza: sin islas sueltas, sin apéndices finos ni bordes en peine."""
    R=(L==k)&solid
    if not R.any(): return 0
    K=R.copy()
    if open2d:
        foot=R.any(1); fo=ndimage.binary_opening(foot,iterations=open2d)
        K&=fo[:,None,:]
    if open3d:
        K=ndimage.binary_opening(K,iterations=open3d)|(K&~ndimage.binary_erosion(R,iterations=open3d+1)&False)
    lb,n=ndimage.label(K,structure=np.ones((3,3,3)))
    if n>1:
        sz=ndimage.sum(K,lb,range(1,n+1)); keep=1+np.nonzero(sz>=keep_frac*sz.max())[0]
        K=np.isin(lb,keep)
    lost=R&~K
    if lost.any():
        other=(L>=0)&(L!=k)&solid
        _,ind=ndimage.distance_transform_edt(~other,return_indices=True)
        L[lost]=L[ind[0][lost],ind[1][lost],ind[2][lost]]
    return int(lost.sum())

def envelope(I,sigma=2.6,thr=0.42):
    """Pieza única y suave: une músculos separados, rellena huecos y corta colas."""
    F=ndimage.gaussian_filter(I.astype(np.float32),sigma)
    E=F>thr
    lb,n=ndimage.label(E)
    if n>1:
        sz=ndimage.sum(E,lb,range(1,n+1)); E=lb==(1+int(np.argmax(sz)))
    return ndimage.binary_fill_holes(E)

def tube(I,r0,r1,ends_trim=0.04):
    """Músculo fusiforme/cónico a lo largo de su eje principal (lomo, chingolo). r0 en el extremo de menor t."""
    P=np.argwhere(I).astype(float); c=P.mean(0); u,s,vt=np.linalg.svd(P-c,full_matrices=False); ax=vt[0]
    t=(P-c)@ax; t0,t1=np.percentile(t,[ends_trim*100,100-ends_trim*100])
    zz,yy,xx=np.nonzero(ndimage.binary_dilation(I,iterations=int(max(r0,r1))))
    Q=np.c_[zz,yy,xx].astype(float); tq=(Q-c)@ax
    # eje curvado: centro local de la región en cada tramo
    nb=24; edges=np.linspace(t0,t1,nb+1); cen=[]
    for i in range(nb):
        m=(t>=edges[i])&(t<edges[i+1]); cen.append(P[m].mean(0) if m.any() else c+ax*(edges[i]+edges[i+1])/2)
    cen=np.array(cen); cen=ndimage.uniform_filter1d(cen,5,axis=0); tc=(edges[:-1]+edges[1:])/2
    cq=np.stack([np.interp(tq,tc,cen[:,d]) for d in range(3)],1)
    f=np.clip((tq-t0)/(t1-t0),0,1); r=r0+(r1-r0)*f
    r=r*np.sqrt(np.clip(np.minimum(f,1-f)/0.08,0,1))   # puntas redondeadas
    d=np.linalg.norm(Q-cq,axis=1)
    keep=(d<r)&(tq>=t0)&(tq<=t1)
    O=np.zeros_like(I); q=Q[keep].astype(int); O[q[:,0],q[:,1],q[:,2]]=True
    return O

def round_leg(L,solid,idx,k,xmax,ymid=124,ratio=0.9,grow=1.0):
    """Pata delantera completa: sección casi circular a lo largo de la pata, con la cara medial contra la línea media."""
    R=(L==k)&solid
    foot=R.any(1)                                  # (z,x) vista lateral
    NZ,NY,NX=L.shape; yi=np.arange(NY)[None,:]; n=0
    for x in range(0,min(xmax,NX)):
        zs=np.nonzero(foot[:,x])[0]
        if len(zs)<2: continue
        z0,z1=zs.min(),zs.max(); zc=(z0+z1)/2; rz=max(2.0,(z1-z0)/2*grow)
        ry=rz*ratio; yc=ymid-ry
        for z in range(int(zc-rz)-1,int(zc+rz)+2):
            if z<0 or z>=NZ: continue
            dz=(z-zc)/rz
            if abs(dz)>1: continue
            half=ry*np.sqrt(1-dz*dz)
            ys=np.arange(max(0,int(yc-half)),min(NY,int(yc+half)+1))
            for y in ys:
                l=L[z,y,x]
                if l==k: continue
                if l<0 or not solid[z,y,x] or l in (idx.get('pecho',-9),idx.get('chingolo',-9)):
                    L[z,y,x]=k; solid[z,y,x]=True; n+=1
    return n

def flatten_slab(I,grow=10):
    """Pecho como en la foto: losa recta de espesor parejo (plano medio de la región, mismo volumen)."""
    from scipy.spatial import Delaunay
    P=np.argwhere(I).astype(float); c=P.mean(0); u,s,vt=np.linalg.svd(P-c,full_matrices=False)
    A=(P-c)@vt[0]; B=(P-c)@vt[1]
    pts=np.c_[A,B]; 
    from scipy.spatial import ConvexHull
    h=ConvexHull(pts); area=h.volume
    T=max(8.0,len(P)/area)
    D=ndimage.binary_dilation(I,iterations=grow)
    Q=np.argwhere(D).astype(float); d=(Q-c)@vt[2]; a=(Q-c)@vt[0]; b=(Q-c)@vt[1]
    tri=Delaunay(pts[h.vertices]); inside=tri.find_simplex(np.c_[a,b]*0.97)>=0
    keep=(np.abs(d)<T/2)&inside
    O=np.zeros_like(I); q=Q[keep].astype(int); O[q[:,0],q[:,1],q[:,2]]=True
    return ndimage.binary_opening(O,iterations=1)

def cap_ventral(L,solid,idx,k,pct=35):
    """Bife angosto de altura pareja: sin el bloque que cuelga hacia el vacío."""
    R=(L==k)&solid; Rx=R.any(1); NX=L.shape[2]
    zs=np.nonzero(Rx.any(1))[0]; xmin=np.array([np.argmax(Rx[z]) for z in zs])
    lim=np.percentile(xmin,pct)
    xi=np.arange(NX)[None,None,:]
    ex=R&(xi<lim)
    if ex.any():
        other=(L>=0)&(L!=k)&solid
        _,ind=ndimage.distance_transform_edt(~other,return_indices=True)
        L[ex]=L[ind[0][ex],ind[1][ex],ind[2][ex]]
    return int(ex.sum())

LOIN={}
LOIN2={}
def drop_islands(L,solid,k,zr=None,frac=0.08):
    """Islas de un corte desconectadas de su cuerpo principal pasan al vecino más cercano (nada vuela suelto)."""
    M=(L==k)&solid
    Mo=ndimage.binary_opening(M,iterations=3)                  # corta puentes finos
    lb,n=ndimage.label(Mo)
    if n<1: return 0
    sz=ndimage.sum(Mo,lb,range(1,n+1)); big=np.argmax(sz)+1
    main=ndimage.binary_dilation(lb==big,iterations=4)&M
    lb2,n2=ndimage.label(main); 
    if n2>1:
        s2=ndimage.sum(main,lb2,range(1,n2+1)); main=lb2==(np.argmax(s2)+1)
    isl=M&~main
    if not isl.any(): return 0
    other=solid&(L>=0)&(L!=k)
    zz=np.nonzero(isl.any((1,2)))[0]; sub=slice(max(zz.min()-3,0),zz.max()+4)
    _,ind=ndimage.distance_transform_edt(~other[sub],return_indices=True)
    r=isl[sub]; Ls=L[sub]; Ls[r]=L[sub][ind[0][r],ind[1][r],ind[2][r]]
    return int(isl.sum())
def loin_template(L,solid,idx,ymid=124,nv=7):
    """Bife angosto como en la res real (corte transversal tipo T-bone, IPCVA):
    apófisis espinosa en la línea media, cuerpo vertebral (media vértebra por el aserrado),
    apófisis transversa hacia lateral; el ojo de bife apoyado en el ángulo espinosa/transversa con su
    tapa de grasa y cordón, y el lomo (psoas) debajo de la transversa, contra el cuerpo."""
    NZ,NY,NX=L.shape
    ka,kl=idx['bife_angosto'],idx['lomo']
    R=(L==ka)&solid; Lo=(L==kl)&solid
    zs=np.nonzero((R|Lo).any((1,2)))[0]
    zr=[z for z in zs if Lo[z].sum()>150]
    if not zr: return 0
    z0,z1=min(zr),max(zr)+1
    zz=np.arange(z0,z1)
    xt=np.array([np.nonzero(solid[z,ymid-6:ymid+1].any(0))[0].max() for z in zz],float)
    xt=ndimage.uniform_filter1d(xt,9,mode='nearest')
    yi=np.arange(NY)[:,None].astype(float); xi=np.arange(NX)[None,:].astype(float)
    bone=np.zeros(L.shape,bool); eye=np.zeros(L.shape,bool); cap=np.zeros(L.shape,bool); pso=np.zeros(L.shape,bool)
    part=np.zeros(L.shape,np.int8)
    Lv=(z1-z0)/nv
    for j,z in enumerate(zz):
        t=xt[j]; ph=((z-z0)%Lv)/Lv; u=(z-z0)/max(z1-z0-1,1)
        e=1.0-0.25*np.clip(abs(u-0.5)*2-0.6,0,1)/0.4             # extremos levemente más chicos (sierra)
        dy=ymid-yi; dx=t-xi
        q=ph-0.5                                                   # posición dentro de la vértebra (-.5 .. .5)
        # apófisis espinosa: lámina fina inclinada hacia craneal, punta redondeada
        hs=np.clip((dx-1.5)/22.5,0,1)                              # 0 en la punta dorsal, 1 en la base
        qs=q+0.16*(1-hs)                                           # inclinación
        ws=0.16+0.12*hs                                            # más ancha en la base
        spin=(dy>=-0.5)&(dy<=1.0+0.5*hs)&(dx>=1.5)&(dx<=24)&(np.abs(qs)<ws)
        spin&=~((dx<4.5)&(np.abs(qs)>ws*np.sqrt(np.clip((dx-1.5)/3.0,0,1))))   # redondeo de la punta
        # cuerpo vertebral: medio cilindro, más angosto en los discos
        rb=7.2*(1-0.16*np.exp(-((np.abs(q)-0.5)/0.07)**2))
        body=((dy/(rb+0.8))**2+((dx-30)/rb)**2<1)&(dy>=-0.5)
        # apófisis transversa: se afina y se angosta hacia la punta, levemente caída
        L_tp=22*e
        s_=np.clip((dy-6)/L_tp,0,1)
        th=1.6+1.3*(1-s_)
        xc=24.9+1.2*s_**2
        wq=0.30-0.14*s_
        tp=(np.abs(dx-xc)<th/2)&(dy>=6)&(dy<=6+L_tp)&(np.abs(q-0.04)<wq)
        tp&=~((s_>0.85)&(np.abs(q-0.04)>wq*np.sqrt(np.clip((1-s_)/0.15,0,1))))
        b=spin|body|tp
        # ojo (longissimus): superelipse que llena el ángulo espinosa/transversa
        ey=(dy-1.2-14.0*e)/(14.0*e); ex=(dx-12.5)/(11.0)
        oj=(np.abs(ey)**2.6+np.abs(ex)**2.6<1)&(dy>1.2)&(dx>1.0)&(dx<23.5)
        oj|=(dy>=-0.5)&(dy<=4)&(dx>0.8)&(dx<23.5)                 # carne entre espinosas, a ras del aserrado
        cp=ndimage.binary_dilation(oj,iterations=2)&~oj&(dx>-0.5)&(dx<16)&(dy>1.2)
        cord=((dy-1.2-29*e)/(5.0))**2+((dx-9)/7.0)**2<1                 # cordón lateral del bife angosto
        cp|=cord&(dx>0)&~oj
        ps=(((dy-14.0)/11.0)**2+((dx-33.4)/8.2)**2<1)&(dx>26.2)&(dy>6.5)
        ps|=(dx>=23.5)&(dx<=26.4)&(dy>6)&(dy<=6+18*e)            # entre transversas: músculos intertransversos, sin hueco
        bone[z]=b; eye[z]=oj&~b; cap[z]=cp&~b&~oj; pso[z]=ps&~b&~oj&~cp
        pz=np.zeros(b.shape,np.int8); pz[oj|cp]=1; pz[(cord|((dy>1.2+24*e)&cp))&~oj]=2
        pso_z=ps&~b&~oj&~cp; pz[pso_z]=3; pz[pso_z&(dy<10.5)&(dx<31.0)]=4
        part[z]=pz
    new=eye|cap|pso|bone
    allowed=(L<0)|~solid|R|Lo|np.isin(L,[idx[c] for c in ('vacio','matambre','hueso') if c in idx])
    new&=allowed
    # lo viejo del bife/lomo fuera de la plantilla pasa al vecino más cercano
    old=(R|Lo); old[:z0]=False; old[z1:]=False
    keep=R&old&ndimage.binary_dilation(new,iterations=2)&~new
    L[keep]=ka
    rest=old&~new&~keep
    solid[new]=True
    L[(eye|cap|bone)&new]=ka; L[pso&new]=kl
    if rest.any():
        other=solid&(L>=0)&~np.isin(L,[ka,kl])
        sub=slice(max(z0-2,0),min(z1+2,NZ))
        _,ind=ndimage.distance_transform_edt(~other[sub],return_indices=True)
        rz=rest[sub]; tgt=L[sub][ind[0][rz],ind[1][rz],ind[2][rz]]
        Ls=L[sub]; Ls[rz]=tgt
    drop_islands(L,solid,ka); drop_islands(L,solid,kl)
    LOIN['bone']=bone&new; LOIN['z']=(z0,z1); LOIN['part']=np.where(new,part,0).astype(np.int8)
    return int(new.sum()),int(rest.sum()),(z0,z1)


def forearm(L,solid,idx,X0,Z0,Y0,VOX,bonedir,ymid=124):
    """Brazuelo completo: columna muscular redonda a lo largo del radio, del codo (olécranon) hasta el carpo."""
    import trimesh as _tm
    def vox(f):
        v=_tm.load(f,process=False).vertices
        return np.c_[(Z0-v[:,2])/VOX,(v[:,1]-Y0)/VOX,(v[:,0]-X0)/VOX]
    R=vox(bonedir+'/radius_L.ply'); U=vox(bonedir+'/ulna_L.ply')
    c=R.mean(0); _,_,vt=np.linalg.svd(R-c,full_matrices=False); ax=vt[0]
    if ax[2]<0: ax=-ax                                  # t crece hacia el codo (x dorsal)
    tR=(R-c)@ax; tU=(U-c)@ax
    t0=tR.min()+1.0; t1=max(tR.max(),tU.max())-2.0
    k=idx['brazuelo']; NZ,NY,NX=L.shape
    lo=np.floor(np.minimum(R.min(0),U.min(0))-18).astype(int); hi=np.ceil(np.maximum(R.max(0),U.max(0))+18).astype(int)
    lo=np.maximum(lo,0); hi=np.minimum(hi,[NZ-1,NY-1,NX-1])
    zz,yy,xx=np.mgrid[lo[0]:hi[0]+1,lo[1]:hi[1]+1,lo[2]:hi[2]+1]
    Q=np.stack([zz,yy,xx],-1).reshape(-1,3).astype(float)
    t=(Q-c)@ax
    f=np.clip((t-t0)/(t1-t0),0,1)
    cen=c+np.outer(t,ax)
    cen[:,0]-=3.0*(0.4+0.6*f)                           # la masa muscular va por detrás (caudal) del radio
    cen[:,1]=np.minimum(cen[:,1],ymid+4-(9+7*f))       # pata entera: sección redonda pegada a la línea media
    r=9.0+7.5*f**0.8
    r*=np.sqrt(np.clip(f/0.05,0,1))*0.25+0.75           # extremo distal redondeado
    d=Q-cen; d-=np.outer(d@ax,ax); dist=np.sqrt((d[:,0]/1.0)**2+(d[:,1]/0.92)**2+(d[:,2])**2)
    keep=(dist<r)&(t>=t0)&(t<=t1)
    q=Q[keep].astype(int)
    lab=L[q[:,0],q[:,1],q[:,2]]; sol=solid[q[:,0],q[:,1],q[:,2]]
    low=q[:,2]<70
    okm=(lab<0)|(~sol)|(lab==k)|np.isin(lab,[idx[n] for n in ('canilla',) if n in idx])|(low&np.isin(lab,[idx[n] for n in ('pecho','chingolo') if n in idx]))
    q=q[okm]
    L[q[:,0],q[:,1],q[:,2]]=k; solid[q[:,0],q[:,1],q[:,2]]=True
    return int(len(q))

def twin_lobes(I,a=6.5,b=5.2,sep=5.0,trim=0.07,stretch=1.0):
    """Entraña gruesa (pilares del diafragma): dos lóbulos carnosos lado a lado con su veta, el extremo tendinoso más fino."""
    P=np.argwhere(I).astype(float); c=P.mean(0); _,_,vt=np.linalg.svd(P-c,full_matrices=False); ax,v1,v2=vt
    t=(P-c)@ax; t0,t1=np.percentile(t,[trim*100,100-trim*100])
    _e=(stretch-1)*(t1-t0)/2; t0-=_e; t1+=_e
    zz,yy,xx=np.nonzero(ndimage.binary_dilation(I,iterations=int(a+sep+12+_e)))
    Q=np.c_[zz,yy,xx].astype(float); tq=(Q-c)@ax
    nb=16; edges=np.linspace(t0,t1,nb+1); cen=[]
    for i in range(nb):
        m=(t>=edges[i])&(t<edges[i+1]); cen.append(P[m].mean(0) if m.any() else c+ax*(edges[i]+edges[i+1])/2)
    cen=ndimage.uniform_filter1d(np.array(cen),5,axis=0); tc=(edges[:-1]+edges[1:])/2
    cq=np.stack([np.interp(tq,tc,cen[:,d]) for d in range(3)],1)
    cq+=np.outer(tq-np.clip(tq,tc[0],tc[-1]),ax)             # prolonga el eje en línea recta
    ext=abs(v1[1])*(sep+a)+abs(v2[1])*b+1.5
    cq[:,1]=np.minimum(cq[:,1],I.shape[1]-9-ext)          # entera, sin chocar con la línea media
    f=np.clip((tq-t0)/(t1-t0),0,1)
    s=(0.55+0.45*np.sqrt(f))*np.sqrt(np.clip(np.minimum(f,1-f)/0.07,0,1))
    d=Q-cq; p1=d@v1; p2=d@v2
    O=np.zeros(len(Q),bool)
    for sg,sc in ((-1,1.0),(1,0.86)):
        O|=((p1-sg*sep*s)/(a*s*sc+1e-6))**2+(p2/(b*s*sc+1e-6))**2<1
    O&=(tq>=t0)&(tq<=t1)
    R=np.zeros_like(I); q=Q[O].astype(int); R[q[:,0],q[:,1],q[:,2]]=True
    return R


def rib_template(L,solid,idx,ymid=124,nv=5):
    """Bife ancho con hueso (IPCVA): media vértebra torácica aserrada, apófisis espinosa alta inclinada hacia caudal,
    cuerpo vertebral y cabeza/cuello de costilla saliendo hacia lateral; el ojo de bife (longísimo + espinal) con su tapa
    apoyado entre la espinosa y la costilla, carne a ras del aserrado."""
    NZ,NY,NX=L.shape
    ka=idx['bife_ancho']; R=(L==ka)&solid
    zs=np.nonzero(R.any((1,2)))[0]
    if not len(zs): return 0
    cnt=R.sum((1,2)); zs=np.nonzero(cnt>400)[0]
    z0=max(int(zs.min()),LOIN.get('z',(0,0))[1]); z1=int(zs.max())+1
    if z1-z0<10: return 0
    zz=np.arange(z0,z1)
    xt=np.array([np.nonzero(solid[z,ymid-6:ymid+1].any(0))[0].max() if solid[z,ymid-6:ymid+1].any() else np.nan for z in zz],float)
    ok=~np.isnan(xt); xt=np.interp(np.arange(len(zz)),np.nonzero(ok)[0],xt[ok]); xt=ndimage.uniform_filter1d(xt,9,mode='nearest')
    yi=np.arange(NY)[:,None].astype(float); xi=np.arange(NX)[None,:].astype(float)
    bone=np.zeros(L.shape,bool); eye=np.zeros(L.shape,bool); cap=np.zeros(L.shape,bool)
    part=np.zeros(L.shape,np.int8)
    Lv=(z1-z0)/nv
    for j,z in enumerate(zz):
        t=xt[j]; ph=((z-z0)%Lv)/Lv; q=ph-0.5; u=(z-z0)/max(z1-z0-1,1)
        dy=ymid-yi; dx=t-xi
        H=30.0+6.0*u                                          # espinosas más altas hacia la cruz
        hs=np.clip((dx-1.5)/H,0,1)
        qs=q-0.20*(1-hs)                                      # torácicas: inclinadas hacia caudal
        ws=0.13+0.12*hs
        spin=(dy>=-0.5)&(dy<=1.0+0.6*hs)&(dx>=1.5)&(dx<=H+1.5)&(np.abs(qs)<ws)
        spin&=~((dx<4.5)&(np.abs(qs)>ws*np.sqrt(np.clip((dx-1.5)/3.0,0,1))))
        bx=H+8.5
        rb=7.0*(1-0.16*np.exp(-((np.abs(q)-0.5)/0.07)**2))
        body=((dy/(rb+0.8))**2+((dx-bx)/rb)**2<1)&(dy>=-0.5)
        # cabeza y cuello de costilla: del cuerpo hacia lateral y abajo (sigue hacia el asado)
        s_=np.clip((dy-4)/26,0,1)
        xc=bx-4+9*s_**1.4
        rib=(np.abs(dx-xc)<1.7+0.5*(1-s_))&(dy>=4)&(dy<=30)&(np.abs(q-0.1)<0.22-0.05*s_)
        b=spin|body|rib
        # ojo de bife: redondo, apoyado sobre la costilla y contra la espinosa
        cy,cx,ry,rx=13.5,H*0.60,12.5,H*0.40
        rr=np.sqrt(((dy-cy)/ry)**2+((dx-cx)/rx)**2)
        oj=(rr<1.0)&(dy>1.0)
        oj|=(dy>=-0.5)&(dy<=4)&(dx>0.8)&(dx<bx-rb)               # carne entre espinosas, a ras del aserrado
        oj|=(dy>=-0.5)&(dy<=cy+ry*0.7)&(dx>cx)&(dx<bx)           # sin huecos entre el ojo, el cuerpo y la costilla
        oj&=dx<xc-1.6
        # tapa / ceja: medialuna chata (~2 cm) que envuelve al ojo por arriba y por el costado, con su veta de grasa
        th=np.arctan2(-(dx-cx)/rx,(dy-cy)/ry)                     # 0 = lateral, +pi/2 = dorsal
        band=(rr>1.10)&(rr<1.10+5.2/ry*(0.55+0.45*np.sin(np.clip((th+0.55)/(2.55)*np.pi,0,np.pi))))
        crest=band&(th>-0.55)&(th<2.0)&(dx>-0.5)&(dy>1.0)
        seam=(rr>=1.0)&(rr<=1.10)&(th>-0.55)&(th<2.0)&(dx>-0.5)&(dy>1.0)   # veta (grasa intermuscular) – pertenece a la tapa
        tapa=crest|seam
        cp=ndimage.binary_dilation(oj|tapa,iterations=2)&~oj&~tapa&(dx>-0.5)&(dx<cx)&(dy>1.0)   # cobertura de grasa
        cp|=tapa
        bone[z]=b; eye[z]=oj&~b; cap[z]=cp&~b&~oj
        pz=np.zeros(b.shape,np.int8); pz[oj|cp]=1
        pz[(tapa|cp)&~oj]=6                                        # tapa / ceja (con su cobertura)
        esp=(tapa|cp)&~oj&(th>1.15)                                     # extremo medial de la medialuna junto a la espinosa: espinal
        pz[esp]=5
        part[z]=pz
    new=eye|cap|bone
    allowed=(L<0)|~solid|R|np.isin(L,[idx[c] for c in ('hueso','asado','espinazo') if c in idx])
    new&=allowed
    old=R.copy(); old[:z0]=False; old[z1:]=False
    keep=old&ndimage.binary_dilation(new,iterations=2)&~new
    rest=old&~new&~keep
    solid[new]=True
    L[new]=ka
    if rest.any():
        other=solid&(L>=0)&(L!=ka)
        sub=slice(max(z0-2,0),min(z1+2,NZ))
        _,ind=ndimage.distance_transform_edt(~other[sub],return_indices=True)
        rz=rest[sub]; tgt=L[sub][ind[0][rz],ind[1][rz],ind[2][rz]]
        Ls=L[sub]; Ls[rz]=tgt
    drop_islands(L,solid,ka)
    LOIN2['bone']=bone&new; LOIN2['z']=(z0,z1); LOIN2['part']=np.where(new,part,0).astype(np.int8)
    return int(new.sum()),int(rest.sum()),(z0,z1)
