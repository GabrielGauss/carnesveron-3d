import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import numpy as np, trimesh, glob, os, json, fast_simplification
from scipy import ndimage
from skimage import measure
D=np.load('lfull.npz',allow_pickle=True); N=list(D['names']); X0,Z0,Y0,V=[float(D[k]) for k in ('X0','Z0','Y0','VOX')]
xs0=float(D['xs0']); ys0=float(D['ys0']); step=float(D['step'])
B=np.load('bonevox.npz'); PBB=B['PBB']; PBC=B['PBC']; Lf=D['L']
NZ,NY,NX=PBB.shape
ns={}; exec(open(_W+'/vol/mr_data_v4.py').read(),ns); S=ns['S']
def to_world(v):
    iz,iy,ix=v[:,0],v[:,1],v[:,2]
    return np.stack([(xs0+ix*step-95)*S, Y0+iy*V, (520-(ys0+iz*step))*S],1)
def mk(I,up=1):
    if I.sum()<20: return None
    zz,yy,xx=np.nonzero(I); p=4
    z0,z1=max(zz.min()-p,0),min(zz.max()+p+1,NZ); y0,y1=max(yy.min()-p,0),min(yy.max()+p+1,NY); x0,x1=max(xx.min()-p,0),min(xx.max()+p+1,NX)
    Ib=I[z0:z1,y0:y1,x0:x1]
    sd=(ndimage.distance_transform_edt(Ib)-ndimage.distance_transform_edt(~Ib)).astype(np.float32)
    F=ndimage.gaussian_filter(np.clip(sd,-5,5),0.8)+(0.55 if up>1 else 0.25)   # el hueso llena su lecho en la carne
    if up>1: F=ndimage.zoom(F,up,order=3); F=ndimage.gaussian_filter(F,0.6)
    F=np.pad(F,1,constant_values=-3)
    if F.max()<=0: return None
    try: v,f,_,_=measure.marching_cubes(F,0.0)
    except Exception: return None
    v=(v-1)/up+np.array([z0,y0,x0])
    m=trimesh.Trimesh(to_world(v),f[:,::-1],process=True)
    trimesh.smoothing.filter_taubin(m,lamb=0.5,nu=-0.53,iterations=8 if up==1 else 14)
    tgt=max(800,int(m.area*(16000 if up==1 else 30000)))
    if len(m.faces)>tgt*1.3:
        v2,f2=fast_simplification.simplify(m.vertices.astype(np.float32),m.faces.astype(np.int32),1-tgt/len(m.faces),agg=3); m=trimesh.Trimesh(v2,f2,process=True)
    m.fix_normals(); return m
for f in glob.glob('bones_out/hb_*.ply')+glob.glob('bones_out/hc_*.ply'): os.remove(f)
rep={}
for i,c in enumerate(N):
    I=PBB==i+1
    if I.any():
        m=mk(I,2 if c in ('bife_angosto','bife_ancho','aguja','espinazo','brazuelo','garron') else 1)
        if m is not None: m.export(f'bones_out/hb_{c}.ply'); rep[c]=[int(I.sum()),len(m.faces)]
    Ic=PBC&(Lf==i)
    if Ic.any():
        m=mk(Ic)
        if m is not None: m.export(f'bones_out/hc_{c}.ply'); rep['cart_'+c]=[int(Ic.sum()),len(m.faces)]
print(json.dumps(rep))
