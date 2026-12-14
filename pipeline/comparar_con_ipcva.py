import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import json,numpy as np,trimesh,cv2,glob,os
from PIL import Image
M=json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'refmap.json')))
R='/mnt/user-data/uploads/CarnesVeron_3D/nomenclador_ipcva/img/'
def photo_mask(f):
    a=np.asarray(Image.open(f).convert('RGB')).astype(np.float32)
    h,w,_=a.shape; b=np.concatenate([a[:8].reshape(-1,3),a[-8:].reshape(-1,3),a[:,:8].reshape(-1,3),a[:,-8:].reshape(-1,3)])
    bg=np.median(b,0); d=np.linalg.norm(a-bg,axis=2)
    sat=a.max(2)-a.min(2)
    m=((d>38)|(sat>45)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(m)
    if n<2: return m
    k=1+np.argmax(st[1:,cv2.CC_STAT_AREA]); m=(lab==k).astype(np.uint8)
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); mm=np.zeros_like(m); cv2.drawContours(mm,cs,-1,1,-1); return mm
def model_mask(c):
    m=trimesh.load(f'{_W}/vol/out/{c}.ply'); v=m.vertices-m.vertices.mean(0)
    u,s,vt=np.linalg.svd(v,full_matrices=False); P=v@vt.T
    ext=np.ptp(P,0)
    xy=P[:,:2]; sc=480/np.ptp(xy,0).max(); xy=(xy-xy.min(0))*sc+10
    W=int(xy[:,0].max()+12); H=int(xy[:,1].max()+12); img=np.zeros((H,W),np.uint8)
    for f in m.faces: cv2.fillConvexPoly(img,np.round(xy[f]).astype(np.int32),1)
    return img,ext
def desc(m):
    ys,xs=np.nonzero(m); pts=np.c_[xs,ys].astype(float); pts-=pts.mean(0)
    ev=np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]; ar=np.sqrt(ev[0]/ev[1])
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); c=max(cs,key=cv2.contourArea)
    hull=cv2.convexHull(c); sol=cv2.contourArea(c)/max(cv2.contourArea(hull),1)
    return ar,sol
rows=[];sheet=[]
for c,s in M.items():
    pm=photo_mask(R+s+'/principal.webp'); mm,ext=model_mask(c)
    ap,sp=desc(pm); am,sm=desc(mm)
    rows.append((c,round(ap,2),round(am,2),round(sp,2),round(sm,2),[round(e*100) for e in ext],round(ext[2]/ext[1],2)))
    ph=np.asarray(Image.open(R+s+'/principal.webp').convert('RGB'))
    ov=ph.copy(); ov[pm==0]=(ov[pm==0]*0.35).astype(np.uint8)
    t1=cv2.resize(ov,(300,int(300*ov.shape[0]/ov.shape[1])))
    t2=cv2.resize(np.dstack([mm*200]*3).astype(np.uint8),(300,int(300*mm.shape[0]/mm.shape[1])))
    hh=max(t1.shape[0],t2.shape[0]); tile=np.full((hh+18,600,3),30,np.uint8); tile[18:18+t1.shape[0],:300]=t1; tile[18:18+t2.shape[0],300:]=t2
    cv2.putText(tile,c,(4,13),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1); sheet.append(tile)
print(f"{'corte':16s} AR foto/modelo  solidez foto/modelo  ejes modelo cm  espesor/ancho")
for r in rows: print(f"{r[0]:16s} {r[1]:5} {r[2]:5}   {r[3]:5} {r[4]:5}   {r[5]}  {r[6]}")
W=600*2; cols=[]
for i in range(0,len(sheet),2):
    a=sheet[i]; b=sheet[i+1] if i+1<len(sheet) else np.zeros_like(a)
    hh=max(a.shape[0],b.shape[0]); r=np.full((hh,1200,3),30,np.uint8); r[:a.shape[0],:600]=a; r[:b.shape[0],600:]=b; cols.append(r)
Image.fromarray(np.vstack(cols)).save('/tmp/sheet.png')
