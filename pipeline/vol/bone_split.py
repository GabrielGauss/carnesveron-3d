import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import numpy as np, trimesh, glob, os, json, fast_simplification
from scipy import ndimage
D=np.load('lfull.npz',allow_pickle=True)
L=D['L']; NAMES=list(D['names']); X0=float(D['X0']); Z0=float(D['Z0']); Y0=float(D['Y0']); VOX=float(D['VOX'])
NZ,NY,NX=L.shape
BONE_IN=json.load(open('bone_in.json'))
ns={}; exec(open(_W+'/vol/mr_data_v4.py').read(), ns)
S=ns['S']; dxf=ns['dorsal_x']; vxf=ns['ventral_x']
# etiqueta robusta: moda en vecindario 5x5x5 ignorando -1
def lab_at(P):
    iz=np.round((Z0-P[:,2])/VOX).astype(int); iy=np.round((P[:,1]-Y0)/VOX).astype(int); ix=np.round((P[:,0]-X0)/VOX).astype(int)
    out=np.full(len(P),-1)
    for r in (0,1,2,3):
        need=out<0
        if not need.any(): break
        best=np.full(need.sum(),-1); 
        cand=[]
        for dz in range(-r,r+1):
            for dy in range(-r,r+1):
                for dx in range(-r,r+1):
                    a=np.clip(iz[need]+dz,0,NZ-1); b=np.clip(iy[need]+dy,0,NY-1); c=np.clip(ix[need]+dx,0,NX-1)
                    cand.append(L[a,b,c])
        C=np.stack(cand,1)
        for k in range(C.shape[0]):
            v=C[k][C[k]>=0]
            if len(v): best[k]=np.bincount(v).argmax()
        out[np.where(need)[0]]=best
    return out
def remesh(m,pitch=0.003,faces=2600,thick=0):
    """Hueso cerrado y suave: voxeliza la malla del atlas, cierra, SDF suavizado y marching cubes."""
    from scipy import ndimage as _nd
    from skimage import measure as _ms
    try:
        vg=m.voxelized(pitch); M=vg.matrix.copy()
    except Exception: return dec(m,0.28)
    M=np.pad(M,4); M=_nd.binary_closing(M,iterations=2); M=_nd.binary_fill_holes(M)
    if thick: M=_nd.binary_dilation(M,iterations=thick)
    lb,n=_nd.label(M)
    if n>1:
        sz=_nd.sum(M,lb,range(1,n+1)); M=np.isin(lb,1+np.nonzero(sz>=0.02*sz.max())[0])
    sd=(_nd.distance_transform_edt(M)-_nd.distance_transform_edt(~M)).astype(np.float32)
    F=_nd.gaussian_filter(np.clip(sd,-4,4),0.9)+0.15
    try: v,f,_,_=_ms.marching_cubes(F,0.0)
    except Exception: return dec(m,0.28)
    T=vg.transform.copy(); v=(v-4)@T[:3,:3].T+T[:3,3]
    r=trimesh.Trimesh(v,f[:,::-1],process=True)
    trimesh.smoothing.filter_taubin(r,lamb=0.5,nu=-0.53,iterations=10)
    if len(r.faces)>faces:
        v2,f2=fast_simplification.simplify(r.vertices.astype(np.float32),r.faces.astype(np.int32),1-faces/len(r.faces)); r=trimesh.Trimesh(v2,f2,process=True)
    r.fix_normals()
    return r
def dec(m,frac=0.3,minf=300):
    tgt=max(minf,int(len(m.faces)*frac))
    if len(m.faces)<=tgt: return m
    v,f=fast_simplification.simplify(m.vertices.astype(np.float32),m.faces.astype(np.int32),1-tgt/len(m.faces))
    return trimesh.Trimesh(v,f,process=True)
# campos de etiqueta 'más cercana permitida'
def nearest_field(allowed, remap={}):
    Lm=L.copy()
    for k,v in remap.items(): Lm[L==NAMES.index(k)]=NAMES.index(v)
    ok=np.isin(Lm,[NAMES.index(a) for a in allowed])
    _,ind=ndimage.distance_transform_edt(~ok,return_indices=True)
    F=Lm[ind[0],ind[1],ind[2]]
    out=np.empty(F.shape,dtype=object); 
    for a in allowed: out[F==NAMES.index(a)]=a
    return out
CERVLAB=nearest_field(['cogote','espinazo'])
DP=ndimage.distance_transform_edt(L!=NAMES.index('pecho'))*VOX
DF=ndimage.distance_transform_edt(L!=NAMES.index('falda'))*VOX
DA=ndimage.distance_transform_edt(L!=NAMES.index('asado'))*VOX
os.makedirs('bones_out',exist_ok=True)
for f in glob.glob('bones_out/*.ply'): os.remove(f)
from scipy.interpolate import RegularGridInterpolator as _RGI
_geo=np.load(_W+'/vol/surf.npz'); _Zg=_geo['Z']; _o=np.argsort(_Zg)
_fYO=_RGI((_Zg[_o],_geo['X']),_geo['Yout'][_o],bounds_error=False,fill_value=0.0)
percut={}; stats={}
for f in sorted(glob.glob('bones/*.ply')):
    bn=os.path.basename(f)[:-4]; m=trimesh.load(f,process=True)
    _v=m.vertices.copy(); _yo=_fYO(np.stack([_v[:,2],_v[:,0]],1)); _in=_yo<-0.004
    _v[:,1]=np.where(_in,np.maximum(_v[:,1],_yo+0.012),_v[:,1]); m.vertices=_v
    lab=lab_at(m.triangles_center)
    assign=np.full(len(m.faces),'',dtype=object)
    C=m.triangles_center
    iz=np.clip(np.round((Z0-C[:,2])/VOX).astype(int),0,NZ-1); iy=np.clip(np.round((C[:,1]-Y0)/VOX).astype(int),0,NY-1); ix=np.clip(np.round((C[:,0]-X0)/VOX).astype(int),0,NX-1)
    if bn.startswith('cartilago'):
        import re
        k=int(re.findall(r'\d+',bn)[0])
        if k<=6: assign[:]=np.where(DP[iz,iy,ix]<0.02,'pecho','')
        else: assign[:]=np.where(DF[iz,iy,ix]<0.03,'falda','')
    elif bn.startswith('ribs'):
        import re
        k=int(re.findall(r'\d+',bn)[0]); top='aguja' if k<=3 else ('bife_ancho' if k<=10 else 'bife_angosto')
        px=C[:,0]/S+95; py=520-C[:,2]/S
        xd=np.array([dxf(y) for y in py]); xv=np.array([vxf(y) for y in py]); u=np.clip((xd-px)/np.maximum(xd-xv,1),0,1)
        low='pecho' if k<=6 else 'falda'
        da=DA[iz,iy,ix]; midc=np.where(da<0.02,'asado',np.where(DF[iz,iy,ix]<0.035,'falda',''))
        lowcut=np.where(DP[iz,iy,ix]<0.02,'pecho',np.where(DF[iz,iy,ix]<0.03,'falda',np.where(da<0.02,'asado','')))
        LN=np.array([NAMES[i] if i>=0 else '' for i in lab],dtype=object)
        inside=np.isin(LN,['asado','falda','pecho'])
        assign[:]=np.where(u<0.30,top,np.where(inside,LN,''))
    elif bn=='sternum':
        pyv=520-C[:,2]/S; mid=np.median(pyv); assign[:]=np.where(pyv>mid,'pecho','falda')
    elif bn.startswith('vertebrae-caudal'):
        assign[:]=''
    elif bn.startswith('vertebrae') or bn in ('atlas','axis'):
        import re
        if bn.startswith('vertebrae-thoracic'):
            k=int(re.findall(r'\d+',bn)[-1]); assign[:]='aguja' if k<=3 else ('bife_ancho' if k<=10 else 'bife_angosto')
        elif bn.startswith('vertebrae-lumbar'): assign[:]='bife_angosto'
        else:
            vl=CERVLAB[iz,iy,ix]; vals,cnt=np.unique(vl,return_counts=True); assign[:]=vals[cnt.argmax()]
    elif bn in ('radius_L','ulna_L','humerus_L','carpus_L'): assign[:]='brazuelo'
    elif bn=='tibia_L': assign[:]=np.where((520-C[:,2]/S)<150,'garron','')
    elif bn=='tarsus_L': assign[:]='garron'
    else:
        for i,l in enumerate(lab):
            if l<0: continue
            cut=NAMES[l]
            if cut in BONE_IN and any(bn.startswith(p) for p in BONE_IN[cut]): assign[i]=cut
    assign[:]=''   # los huesos de cada corte salen de bone_vox.py
    # suavizar asignación: componentes pequeños vuelven a estructura
    rest=np.where(assign=='')[0]
    for cut in set(assign)-{''}:
        idx=np.where(assign==cut)[0]
        sub=m.submesh([idx],append=True)
        if sub.area<0.0004: assign[idx]=''; continue
        key=('hc_' if bn.startswith('cartilago') else 'hb_')+cut
        percut.setdefault(key,[]).append(sub); stats.setdefault(cut,[]).append(bn)
    rest=np.where(assign=='')[0]
    if len(rest):
        r=m.submesh([rest],append=True)
        if bn.startswith('cartilago'): continue          # los cartílagos costales se generan en cartilagos.py
        (remesh(r) if bn.startswith(('ribs','sternum')) else remesh(r,0.0025,3200,1) if bn.startswith(('vertebrae','atlas','axis','sacrum')) else dec(r,0.28)).export(f'bones_out/hueso_{bn}.ply')
for key,lst in percut.items():
    mm=dec(trimesh.util.concatenate(lst),0.5 if key.startswith('hc_') else 0.3,500)
    mm.export(f'bones_out/{key}.ply')
print(json.dumps({k:sorted(set(v)) for k,v in stats.items()},indent=0,ensure_ascii=False))
