import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import numpy as np, trimesh, os, math
from scipy import ndimage
from skimage import measure
from scipy.interpolate import RegularGridInterpolator
ns={}; exec(open(_W+'/vol/mr_data_v4.py').read(), ns)
S=ns['S']; dx=ns['dorsal_x']; vx=ns['ventral_x']; pip=ns['pip']; OUT=ns['OUTLINE']
P2W=lambda px,py: np.array([(px-95)*S,(520-py)*S])
geo=np.load('surf.npz'); X=geo['X']; Z=geo['Z']
fin=RegularGridInterpolator((Z,X),geo['Yin'],bounds_error=False,fill_value=0.0)
fout=RegularGridInterpolator((Z,X),geo['Yout'],bounds_error=False,fill_value=-0.05)
os.makedirs('tissues',exist_ok=True)
for f in os.listdir('tissues'): os.remove('tissues/'+f)
# --- grasa de riñonada: lóbulos en la cavidad, sobre el lomo (región lumbar)
V=0.004
xs=np.arange(-5,170,V/S); ys=np.arange(200,360,V/S); yv=np.arange(-0.30,0.01,V)
GX,GY=np.meshgrid(xs,ys)
ins=np.vectorize(lambda a,b: pip(a,b,OUT))(GX,GY)
XD=np.array([dx(y) for y in ys])[:,None]
wx=(GX-95)*S; wz=(520-GY)*S
YI=fin(np.stack([wz.ravel(),wx.ravel()],1)).reshape(GX.shape)
lob=np.exp(-((GY-262)/26)**2)+0.8*np.exp(-((GY-305)/22)**2)
T=0.055*lob*np.exp(-((XD-GX-30)/12)**2)*ins
T+=0.012*ndimage.gaussian_filter(np.random.default_rng(2).standard_normal(T.shape),4)*(T>0.01)
Y=yv[None,:,None]
fld=np.minimum(Y-YI[:,None,:]+0.003, (YI+T)[:,None,:]-Y)       # entre la pared y la superficie de grasa
fld=np.minimum(fld, -Y)                                          # no pasar del plano medio
vol=ndimage.gaussian_filter((fld/V).astype(np.float32),1.2)
vt,fc,_,_=measure.marching_cubes(np.pad(vol,1,constant_values=-3),0.0)
vt-=1
W=np.stack([(xs[0]-95)*S+vt[:,2]*V, yv[0]+vt[:,1]*V, (520-ys[0])*S - vt[:,0]*V],1)
m=trimesh.Trimesh(W,fc[:,::-1],process=True)
parts=[p for p in m.split(only_watertight=False) if p.area>0.01]; m=trimesh.util.concatenate(parts)
trimesh.smoothing.filter_taubin(m,iterations=10)
import fast_simplification
v2,f2=fast_simplification.simplify(m.vertices.astype(np.float32),m.faces.astype(np.int32),0.86); m=trimesh.Trimesh(v2,f2,process=True); m.fix_normals()
m.export('tissues/tejido_rinonada.ply'); print('riñonada',len(m.faces),round(m.area,3))
# --- tubos (ligamento nucal, tendón calcáneo)
def tube(path,r0,r1,seg=12,flat=0.7):
    n=len(path); Tg=np.gradient(path,axis=0); Tg/=np.linalg.norm(Tg,axis=1)[:,None]
    N=np.cross(Tg[0],[0,1.,0]); N/=np.linalg.norm(N); vs=[]
    for i in range(n):
        N=N-Tg[i]*np.dot(N,Tg[i]); N/=np.linalg.norm(N); B=np.cross(Tg[i],N); r=r0+(r1-r0)*i/(n-1)
        for a in np.linspace(0,2*np.pi,seg,endpoint=False): vs.append(path[i]+r*(np.cos(a)*N+flat*np.sin(a)*B))
    vs=np.array(vs); Fc=[]
    for i in range(n-1):
        for j in range(seg):
            a=i*seg+j; b=i*seg+(j+1)%seg; Fc+=[[a,b,b+seg],[a,b+seg,a+seg]]
    vs=np.vstack([vs,path[0],path[-1]]); c0=len(vs)-2; c1=len(vs)-1
    for j in range(seg): Fc.append([c0,(j+1)%seg,j]); Fc.append([c1,(n-1)*seg+j,(n-1)*seg+(j+1)%seg])
    return trimesh.Trimesh(vs,np.array(Fc),process=True)
def inner_path(pxy, ydepth):
    P=[]
    for px,py in pxy:
        x,z=P2W(px,py); yi=float(fin([[z,x]])[0]); yo=float(fout([[z,x]])[0])
        P.append([x, min(yi-0.004, yo+(yi-yo)*ydepth), z])
    return np.array(P)
# nucal: por encima de las cervicales, del cruz al cogote
pts=[(dx(py)-7,py) for py in np.linspace(438,470,9)]+[(dx(470)-7+(100-dx(470)+7)*t,470+34*t**1.3) for t in np.linspace(0.12,1,8)]
nuc=inner_path(pts,0.88); nuc[:,1]=np.minimum(nuc[:,1],-0.006)
tube(nuc,0.016,0.010,flat=0.45).export('tissues/hl__cogote.ply')
# tendón calcáneo: de la tortuguita al calcáneo (garrón)
ach=inner_path([(96+(66-96)*t, 172+(108-172)*t) for t in np.linspace(0,1,14)],0.45)
tube(ach,0.012,0.008,flat=0.6).export('tissues/hl__garron.ply')
print('ok tubos')
