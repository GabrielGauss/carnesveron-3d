import json, base64, os, re, sqlite3, html, sys
SRC=sys.argv[1]; OUT=os.path.dirname(os.path.abspath(__file__))
B=json.load(open(SRC,encoding='utf-8'))
def txt(s):
    s=s or ''; s=re.sub(r'<br\s*/?>|</p>','\n',s); s=re.sub(r'<[^>]+>','',s); s=html.unescape(s)
    return re.sub(r'\n\s*\n+','\n',s).strip()
def cap(s):  # el sitio tiene textos en mayúsculas: los paso a oración
    if s and s.upper()==s and len(s)>40: return '. '.join(p.strip().capitalize() for p in s.split('. '))
    return s
# vínculo con el modelo 3D (claves de corte del visor)
MODEL={'nalga-de-adentro':'nalga_adentro','tapa-de-nalga':'nalga_adentro','nalga-de-adentro-sin-tapa':'nalga_adentro','nalga-de-afuera':'nalga_afuera','carnaza-de-cola-o-cuadrada':'nalga_afuera','peceto':'nalga_afuera',
 'bola-de-lomo':'bola_lomo','cuadril':'cuadril','cuadril-d':'cuadril','cuadril-con-colita-de-cuadril':'cuadril','tapa-de-cuadril-picanha':'cuadril','cuadril-sin-tapa':'cuadril','corazon-de-cuadril':'cuadril',
 'colita-de-cuadril':'colita_cuadril','tortuguita-sin-bananita':'tortuguita','bananita':'tortuguita','garron':'garron','garron-brazuelo':'garron',
 'bife-angosto-3-4-costillas-sin-cordon':'bife_angosto','bife-angosto-a-1-costilla-con-cordon':'bife_angosto','bife-angosto-con-lomo-a-4-costillas':'bife_angosto',
 'bife-ancho-con-hueso-de-4-costillas':'bife_ancho','bife-ancho-con-tapa-de-7-costillas':'bife_ancho','bife-ancho-sin-tapa-a-7-costillas':'bife_ancho','bife-ancho-sin-tapa-a-4-7-costillas':'bife_ancho',
 'bife-ancho-sin-tapa-a-6-costillas':'bife_ancho','bife-ancho-sin-tapa-a-5-costillas':'bife_ancho','bife-ancho-sin-tapa-a-4-costillas':'bife_ancho',
 'lomo':'lomo','asado-con-vacio':'asado','asado-de-10-costillas':'asado','vacio':'vacio','bife-de-vacio':'vacio','medialuna-de-vacio':'vacio','matambre':'matambre',
 'entrana-fina':'entrana','entrana-gruesa':'entrana','falda':'falda','pecho-a-6-costillas':'pecho','pecho-a-6-costillas-sin-tapa':'pecho','pecho-10-costillas':'pecho','pecho-a-10-costillas-sin-tapa':'pecho',
 'carnaza-de-paleta':'carnaza_paleta','centro-de-carnaza-de-paleta':'carnaza_paleta','carnaza-de-paleta-con-marucha':'carnaza_paleta','chingolo':'chingolo','marucha':'marucha',
 'aguja':'aguja','aguja-con-cogote':'aguja','aguja-con-cogote-87':'aguja','tapa-de-aguja':'aguja','tapa-de-aguja-asado-de-carnicero':'aguja','cogote':'cogote','cogote-aguja-y-paleta':'cogote','brazuelo':'brazuelo'}
TIPO={'con_hueso':'Con hueso','sin_hueso':'Sin hueso','menudencias':'Menudencias'}
SUB={'cuarto_delantero':'Cuarto delantero','cuarto_trasero':'Cuarto trasero','':''}
os.makedirs(f'{OUT}/img',exist_ok=True)
F=B['files']
def save(url,dst):
    if not url: return None
    p=url.split('meat_nomenclature/')[1].split('?')[0]
    if p not in F: return None
    os.makedirs(os.path.dirname(f'{OUT}/{dst}'),exist_ok=True)
    open(f'{OUT}/{dst}','wb').write(base64.b64decode(F[p])); return dst
cuts=[]
for d in sorted(B['cuts'],key=lambda d:(d['type'],d.get('subtype') or '',d['title'].strip())):
    s=d['slug']; imgs=[]
    a=save(d.get('thumb'),f'img/{s}/principal.webp'); a and imgs.append(('principal',a))
    a=save(d.get('cover'),f'img/{s}/portada.webp'); a and imgs.append(('portada',a))
    for i,g in enumerate(d.get('gallery') or []):
        a=save(g.get('desktop'),f'img/{s}/galeria_{i+1}.webp'); a and imgs.append(('galeria',a))
    cuts.append({'id':d['id'],'slug':s,'nombre':d['title'].strip(),'codigo':(d.get('code') or '').replace('COD','').strip(),
      'tipo':TIPO.get(d['type'],d['type']),'cuarto':SUB.get(d.get('subtype') or '',d.get('subtype')),
      'descripcion':txt(d.get('description')),'preparacion':cap(txt(d.get('preparation'))),'composicion':cap(txt(d.get('composition'))),
      'info_adicional':txt(d.get('additional_information')),'relacionados':[r['slug'] for r in d.get('related') or []],
      'imagenes':[{'tipo':t,'archivo':f} for t,f in imgs],'modelo_3d':MODEL.get(s),
      'url':'https://carneargentina.org.ar/nomenclador-de-cortes/'+s})
meta={'fuente':B['source'],'descargado':B['fetched'],'total_cortes':len(cuts),'total_imagenes':sum(len(c['imagenes']) for c in cuts)}
json.dump({'meta':meta,'cortes':cuts},open(f'{OUT}/nomenclador.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
open(f'{OUT}/datos.js','w',encoding='utf-8').write('window.NOMENCLADOR='+json.dumps({'meta':meta,'cortes':cuts},ensure_ascii=False)+';')
db='/tmp/nomenclador_ipcva.db'
if os.path.exists(db): os.remove(db)
c=sqlite3.connect(db)
c.executescript('''CREATE TABLE cortes(id INTEGER PRIMARY KEY,slug TEXT UNIQUE,nombre TEXT,codigo TEXT,tipo TEXT,cuarto TEXT,descripcion TEXT,preparacion TEXT,composicion TEXT,info_adicional TEXT,modelo_3d TEXT,url TEXT);
CREATE TABLE imagenes(corte_slug TEXT,tipo TEXT,archivo TEXT);
CREATE TABLE relacionados(corte_slug TEXT,relacionado_slug TEXT);''')
for x in cuts:
    c.execute('INSERT INTO cortes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(x['id'],x['slug'],x['nombre'],x['codigo'],x['tipo'],x['cuarto'],x['descripcion'],x['preparacion'],x['composicion'],x['info_adicional'],x['modelo_3d'],x['url']))
    c.executemany('INSERT INTO imagenes VALUES(?,?,?)',[(x['slug'],i['tipo'],i['archivo']) for i in x['imagenes']])
    c.executemany('INSERT INTO relacionados VALUES(?,?)',[(x['slug'],r) for r in x['relacionados']])
c.commit(); c.close()
import shutil; shutil.copyfile(db,f'{OUT}/nomenclador_ipcva.db')
print(json.dumps(meta,ensure_ascii=False))
