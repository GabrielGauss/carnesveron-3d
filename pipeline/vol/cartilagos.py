"""Cartílagos costales: cada uno continúa la punta ventral de su costilla y se curva hacia craneal hasta el esternón
(costillas 1-8, esternales); las 9-12 (asternales) se apoyan en el cartílago anterior formando el arco costal; la 13 es flotante."""
import numpy as np, trimesh, glob, os
B='bones_out/'
def load(n): return trimesh.load(B+f'hueso_{n}.ply',process=False)
st=load('sternum').vertices
# eje del esternón: centroide por tramos de z (marco: x vertical, y lateral con 0 = línea media, z longitudinal)
zb=np.linspace(st[:,2].min(),st[:,2].max(),12); sc=[]
for a,b in zip(zb[:-1],zb[1:]):
    m=(st[:,2]>=a)&(st[:,2]<b)
    if m.any(): sc.append([st[m,0].min()*0.6+st[m,0].mean()*0.4, min(st[m,1].mean(),-0.015), (a+b)/2])
sc=np.array(sc)
def ster(z): return np.array([np.interp(z,sc[:,2],sc[:,0]),np.interp(z,sc[:,2],sc[:,1]),z])
def bez(p0,p1,p2,p3,n=40):
    t=np.linspace(0,1,n)[:,None]; return (1-t)**3*p0+3*(1-t)**2*t*p1+3*(1-t)*t**2*p2+t**3*p3
def tube(P,r0,r1,flat=0.65,seg=14):
    T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)
    up=np.array([0,1.,0]); V=[];F=[]
    for i,(p,t) in enumerate(zip(P,T)):
        a=np.cross(t,up); a/=np.linalg.norm(a)+1e-9; b=np.cross(t,a)
        r=r0+(r1-r0)*i/(len(P)-1)
        for k in range(seg):
            th=2*np.pi*k/seg; V.append(p+a*np.cos(th)*r+b*np.sin(th)*r*flat)
    n=len(P)
    for i in range(n-1):
        for k in range(seg):
            a=i*seg+k; b=i*seg+(k+1)%seg; c=a+seg; d=b+seg; F+=[[a,c,b],[b,c,d]]
    V=np.array(V); c0=len(V); V=np.vstack([V,P[0],P[-1]])
    for k in range(seg): F+=[[c0,k,(k+1)%seg],[c0+1,(n-1)*seg+(k+1)%seg,(n-1)*seg+k]]
    m=trimesh.Trimesh(V,np.array(F),process=True); m.fix_normals(); return m
ends={}
for i in range(1,14):
    v=load(f'ribs_{i}_L').vertices
    lo=v[:,0].min(); e0=v[v[:,0]<lo+0.012].mean(0); e1=v[(v[:,0]>=lo+0.03)&(v[:,0]<lo+0.06)].mean(0)
    d=e0-e1; d/=np.linalg.norm(d); ends[i]=(e0,d)
zs0,zs1=sc[0,2]+0.03,sc[-1,2]-0.01
out={}
sternales=sorted(range(1,9),key=lambda i:ends[i][0][2])          # orden real de las puntas a lo largo del cuerpo
rank={i:k for k,i in enumerate(sternales)}
for i in sternales:
    p0,d=ends[i]
    T=ster(zs0+(zs1-zs0)*rank[i]/7)
    T[1]=min(T[1],-0.018-0.004*rank[i])
    L=np.linalg.norm(T-p0)
    P=bez(p0,p0+d*L*0.38,T+np.array([0.0,-0.02,0.30*(p0[2]-T[2])]),T)
    out[i]=P; tube(P,0.0095,0.0075).export(B+f'hueso_cartilago_{i}.ply')
for i in sorted(range(9,13),key=lambda i:ends[i][0][2]):
    p0,d=ends[i]
    prev=max((j for j in out if out[j][0][2]<p0[2]),key=lambda j:out[j][0][2],default=max(out,key=lambda j:out[j][0][2]))
    T=out[prev][int(len(out[prev])*0.3)]+np.array([0.004,-0.006,0])     # arco costal: se apoya sobre el cartílago anterior
    L=np.linalg.norm(T-p0)
    P=bez(p0,p0+d*L*0.4,T+np.array([0.01,-0.004,0.25*(p0[2]-T[2])]),T)
    out[i]=P; tube(P,0.0085,0.0055).export(B+f'hueso_cartilago_{i}.ply')
p0,d=ends[13]
P=bez(p0,p0+d*0.02,p0+d*0.035+np.array([0,0,-0.01]),p0+d*0.05+np.array([0,0,-0.015]),16)
tube(P,0.0075,0.003).export(B+'hueso_cartilago_13.ply')
print('cartilagos',len(out)+1)
