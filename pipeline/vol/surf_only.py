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
lab2,names=ns['outer_label_np'](GX,GY)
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
Yout=-(C+np.maximum(Tb*prof-groove*prof+nz*prof,0.002))

np.savez(_W+'/vol/surf.npz',X=(xs-95)*S,Z=(520-ys)*S,Yin=np.where(inside,Yin,0.0),Yout=np.where(inside,Yout,0.0))
print('surf ok')
