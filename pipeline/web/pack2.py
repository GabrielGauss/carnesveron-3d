import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import numpy as np, trimesh, json, os, glob
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
P=_W+'/vol/out/'
GROUPS={
 "rueda":["garron","nalga_afuera","bola_lomo","cuadril","colita_cuadril","tortuguita","nalga_adentro","aranita"],
 "tren_bifes":["bife_angosto","bife_ancho","lomo"],
 "costillar":["asado","vacio","matambre","entrana","falda"],
 "delantero":["cogote","aguja","carnaza_paleta","chingolo","marucha","brazuelo","pecho","azotillo","roast_beef","espinazo"],
}
CUT2G={c:g for g,cs in GROUPS.items() for c in cs}
M=np.array([[1,0,0],[0,0,1],[0,-1,0]],float)   # Blender Z-up -> three Y-up
SAW={frozenset(p) for p in [('bife_angosto','bife_ancho'),('bife_ancho','aguja'),('bife_angosto','cuadril'),('asado','falda'),('asado','bife_ancho'),('asado','bife_angosto'),('garron','nalga_afuera'),('garron','tortuguita'),('garron','bola_lomo'),('brazuelo','carnaza_paleta'),('brazuelo','pecho'),('cogote','aguja'),('espinazo','cogote'),('pecho','falda'),('roast_beef','aguja'),('roast_beef','asado'),('pecho','asado'),('cogote','pecho')]}
# unidades = (corte, músculo, malla)
units=[]
for c in CUT2G:
    for f in sorted(glob.glob(P+c+'__*.ply')):
        units.append((c,os.path.basename(f)[len(c)+2:-4],trimesh.load(f,process=False)))
bones={}; hb={}; tissues={}
for f in sorted(glob.glob(_W+'/vol/bones_out/*.ply')):
    n=os.path.basename(f)[:-4]; m=trimesh.load(f,process=True)
    if n.startswith('hb_'): hb['hb__'+n[3:]]=m
    elif n.startswith('hc_'): hb['hc__'+n[3:]]=m
    else: bones[n[len('hueso_'):]]=m
for f in sorted(glob.glob(_W+'/vol/tissues/*.ply')):
    tissues[os.path.basename(f)[:-4]]=trimesh.load(f,process=True)
LF=np.load(_W+'/vol/lfull.npz',allow_pickle=True)
S=0.00512; xs=float(LF['xs0'])+np.arange(LF['Yout'].shape[1])*float(LF['step']); ys=float(LF['ys0'])+np.arange(LF['Yout'].shape[0])*float(LF['step'])
fYout=RegularGridInterpolator(((520-ys)*S,(xs-95)*S),LF['Yout'],bounds_error=False,fill_value=0.0)
pts=[];own=[]
for i,(c,mn,m) in enumerate(units): pts.append(m.vertices); own.append(np.full(len(m.vertices),i))
for b in list(bones.values())+list(hb.values())+list(tissues.values()):
    pts.append(b.vertices); own.append(np.full(len(b.vertices),-1))
pts=np.vstack(pts); own=np.concatenate(own); tree=cKDTree(pts)
R=0.012
def unit_attrs(i):
    c,mn,m=units[i]; v=m.vertices; nr=m.vertex_normals
    d,ix=tree.query(v,k=14,distance_upper_bound=R)
    cut=np.zeros(len(v)); saw=np.zeros(len(v)); seam=np.zeros(len(v))
    for k in range(d.shape[1]):
        valid=np.isfinite(d[:,k]); o=own[np.where(valid,ix[:,k],0)]
        w=np.where(valid,1-d[:,k]/R,0); oth=valid&(o!=i)
        cut=np.maximum(cut,np.where(oth,w,0))
        issaw=np.array([(oo<0) or (units[oo][0]!=c and frozenset((c,units[oo][0])) in SAW) for oo in o])
        saw=np.maximum(saw,np.where(oth&issaw,w,0)); seam=np.maximum(seam,np.where(oth&~issaw,w,0))
    cut,saw,seam=[np.clip(a*1.6,0,1) for a in (cut,saw,seam)]
    depth=np.clip(v[:,1]-fYout(np.stack([v[:,2],v[:,0]],1)),0,0.4)
    ext=1-cut
    fat=np.clip((-nr[:,1]-0.15)/0.6,0,1)*ext
    cav=np.clip((nr[:,1]-0.2)/0.6,0,1)*ext
    if c in ('garron','bola_lomo','nalga_afuera','nalga_adentro','tortuguita','brazuelo'):
        fat=np.maximum(fat,cav*0.85); cav=cav*0
    elif c not in ('asado','vacio','falda','matambre','entrana','pecho'):
        cut=np.maximum(cut,cav); cav=cav*0          # cara medial = corte de sierra / corte limpio
    TRIM={'nalga_adentro':.25,'nalga_afuera':.25,'bola_lomo':.2,'cuadril':.7,'lomo':.1,'tortuguita':.2,'carnaza_paleta':.25,'chingolo':.2,'marucha':.3,'brazuelo':.35,'garron':.35,'colita_cuadril':.4,'aranita':.2,'azotillo':.3,'roast_beef':.5,'cogote':.5}
    col=np.stack([cut,fat,cav,np.ones(len(v))],1)
    tis=np.stack([seam,saw,np.clip(depth/0.1,0,1),cav],1)
    return v,nr,m.faces,col,tis
scene=trimesh.Scene(); root='media_res'
scene.graph.update(frame_from=scene.graph.base_frame, frame_to=root)
for g in list(GROUPS)+['estructura']: scene.graph.update(frame_from=root, frame_to=g)
info={}
for c in CUT2G:
    ids=[i for i,u in enumerate(units) if u[0]==c]
    V=[];N=[];F=[];CO=[];TI=[];MU=[];off=0;mus=[]
    for i in ids:
        v,nr,f,col,tis=unit_attrs(i); V.append(v);N.append(nr);F.append(f+off);CO.append(col);TI.append(tis);MU.append(np.full(len(v),len(mus)));off+=len(v);mus.append(units[i][1])
    v=np.vstack(V);nr=np.vstack(N);f=np.vstack(F);col=np.vstack(CO);tis=np.vstack(TI)
    center=v.mean(0)
    mm=trimesh.Trimesh((v-center)@M.T,f,vertex_normals=nr@M.T,process=False)
    mm.visual=trimesh.visual.ColorVisuals(mm,vertex_colors=(col*255).astype(np.uint8))
    mm.vertex_attributes['_tissue']=np.round(tis*255).astype(np.uint8)
    mu=np.zeros((len(v),4),np.uint8); mu[:,0]=np.concatenate(MU); mm.vertex_attributes['_mus']=mu
    T=np.eye(4); T[:3,3]=center@M.T
    scene.add_geometry(mm,node_name=c,geom_name=c,parent_node_name=CUT2G[c],transform=T)
    info[c]={'muscles':mus,'faces':int(len(f))}
def addextra(b,node,parent,flagcut=False):
    c=b.vertices.mean(0); vl=(b.vertices-c)@M.T
    bb=trimesh.Trimesh(vl,b.faces,process=False)
    colr=np.zeros((len(vl),4)); colr[:,3]=1
    # cara aserrada (plano medio y=0): marca R
    nr=b.vertex_normals
    colr[:,0]=((b.vertices[:,1]>-0.0035)&(nr[:,1]>0.6)).astype(float)
    bb.visual=trimesh.visual.ColorVisuals(bb,vertex_colors=(colr*255).astype(np.uint8))
    T=np.eye(4); T[:3,3]=c@M.T
    scene.add_geometry(bb,node_name=node,geom_name=node,parent_node_name=parent,transform=T)
for n,b in bones.items():
    if n in ('carpus_L','tarsus_L'): continue   # la media res se corta en carpo y tarso: no quedan sueltos
    addextra(b,'hueso_'+n,'estructura')
for n,b in hb.items(): addextra(b,n,CUT2G[n[4:]])
for n,b in tissues.items():
    if n in ('hl__garron','hl__cogote'): continue
    if n.startswith('hl__'): addextra(b,n,CUT2G[n[4:]])
    else: addextra(b,n,'estructura')
scene.export(_W+'/web/media_res_raw.glb')
json.dump(info,open(_W+'/web/pieces.json','w'),indent=1,ensure_ascii=False)
print('ok', sum(v['faces'] for v in info.values()))
