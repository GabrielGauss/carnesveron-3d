import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import trimesh, xatlas, numpy as np, json, sys
src=sys.argv[1]; dst=sys.argv[2]
cuts=set(json.load(open(_W+'/web/pieces.json')).keys())
sc=trimesh.load(src)
info={}
for name,g in list(sc.geometry.items()):
    if name not in cuts: continue
    V=g.vertices; F=g.faces; N=g.vertex_normals
    C=np.asarray(g.visual.vertex_colors)
    T=np.asarray(g.vertex_attributes['_tissue']); M=np.asarray(g.vertex_attributes['_mus'])
    atl=xatlas.Atlas(); atl.add_mesh(V.astype(np.float32),F.astype(np.uint32),N.astype(np.float32))
    po=xatlas.PackOptions(); po.padding=4; po.resolution=1024 if g.area>0.12 else 512; po.bilinear=True
    co=xatlas.ChartOptions(); co.max_iterations=2
    atl.generate(co,po)
    vm,idx,uv=atl[0]
    nm=trimesh.Trimesh(V[vm],idx,vertex_normals=N[vm],process=False)
    nm.visual=trimesh.visual.TextureVisuals(uv=uv)
    nm.vertex_attributes['_col']=C[vm].astype(np.uint8)
    nm.vertex_attributes['_tissue']=T[vm]; nm.vertex_attributes['_mus']=M[vm]
    sc.geometry[name]=nm
    info[name]={'res':po.resolution,'faces':int(len(idx))}
    print(name,len(F),'->',len(idx),po.resolution,flush=True)
sc.export(dst)
json.dump(info,open(_W+'/bake/uvinfo.json','w'))
