import trimesh,glob,os,collections
W=collections.defaultdict(float)
for f in glob.glob('out/*__*.ply'):
  c=os.path.basename(f).split('__')[0]; W[c]+=abs(trimesh.load(f).volume)*1050
T=sum(W.values())
REAL={'nalga_adentro':7,'nalga_afuera':6.5,'bola_lomo':4.5,'cuadril':4.8,'colita_cuadril':1,'tortuguita':1.7,'garron':2,'bife_angosto':4.2,'bife_ancho':4,'lomo':1.8,'asado':9.5,'vacio':3.2,'matambre':1.5,'falda':3.5,'entrana':0.75,'pecho':3.8,'carnaza_paleta':3.5,'chingolo':1,'marucha':1.5,'aguja':4,'cogote':5,'brazuelo':3.2,'roast_beef':2.6,'azotillo':1.2,'aranita':0.3,'espinazo':2}
RT=sum(REAL.values())
for c in sorted(W,key=lambda c:-W[c]/T/(REAL.get(c,1)/RT)):
  r=W[c]/T/(REAL.get(c,1)/RT); print(f"{c:16s} {W[c]:5.1f} kg  {100*W[c]/T:4.1f}%  real {100*REAL.get(c,0)/RT:4.1f}%  x{r:.2f}")
