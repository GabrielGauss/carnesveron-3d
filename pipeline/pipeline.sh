#!/usr/bin/env bash
# Reconstruye la media res completa: volumen -> mallas -> GLB -> UV -> texturas horneadas.
# Uso:  bash pipeline/pipeline.sh            (deja el resultado en viewer/)
# Requisitos: python3 (numpy scipy scikit-image trimesh fast-simplification pygltflib playwright pillow),
#             node + npx @gltf-transform/cli, Google Chrome (para hornear texturas con WebGL).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export MR_WORK="${MR_WORK:-$REPO/work}"
mkdir -p "$MR_WORK"/{vol/out,vol/bones_out,web,bake,solo,webtest}
# 1) copiar scripts y assets al directorio de trabajo
cp "$REPO"/pipeline/vol/*.py "$REPO"/pipeline/vol/bone_in.json "$MR_WORK/vol/"
rm -rf "$MR_WORK/vol/bones" "$MR_WORK/vol/tissues"
cp -r "$REPO/pipeline/vol/assets/bones" "$MR_WORK/vol/bones"
cp -r "$REPO/pipeline/vol/assets/tissues" "$MR_WORK/vol/tissues"
cp "$REPO/pipeline/web/pack2.py" "$MR_WORK/web/"
cp "$REPO"/pipeline/bake/*.py "$MR_WORK/bake/"
cp "$REPO/pipeline/refmap.json" "$MR_WORK/solo/"
cp "$REPO/viewer/index.html" "$MR_WORK/web/index.html"
[ -d "$MR_WORK/webtest/node_modules/three" ] || (cd "$MR_WORK/webtest" && npm i three@0.170.0 camera-controls@2.9.0 >/dev/null)
# 2) volumen, músculos y huesos
cd "$MR_WORK/vol"
python3 surf_only.py >/dev/null
python3 build_vol.py | grep -E "TOTAL|rror" || true
python3 bone_split.py >/dev/null
python3 cartilagos.py
python3 bone_vox.py
# 3) empaquetado GLB + simplificación
cd "$MR_WORK/web"
python3 pack2.py >/dev/null
npx -y @gltf-transform/cli simplify media_res_raw.glb simp.glb --ratio 0.45 --error 0.0006 >/dev/null
# 4) UV + compresión
cd "$MR_WORK/bake"
python3 unwrap.py "$MR_WORK/web/simp.glb" unwrapped.glb >/dev/null
npx -y @gltf-transform/cli meshopt unwrapped.glb unwrapped_c.glb --level high >/dev/null
# 5) inyectar músculos y GLB en el visor
python3 - <<'P'
import json,re,base64,os
W=os.environ['MR_WORK']
s=open(W+'/web/index.html').read()
pm={k:v['muscles'] for k,v in json.load(open(W+'/web/pieces.json')).items()}
s=re.sub(r"const PIECES_MUS=\{.*?\};","const PIECES_MUS="+json.dumps(pm,ensure_ascii=False)+";",s,count=1,flags=re.S)
open(W+'/web/index.html','w').write(s); open(W+'/bake/index.html','w').write(s)
g='window.__GLB="'+base64.b64encode(open(W+'/bake/unwrapped_c.glb','rb').read()).decode()+'";'
open(W+'/bake/modelo.js','w').write(g); open(W+'/web/modelo.js','w').write(g)
P
# 6) horneado de texturas (Chrome headless + WebGL)
rm -rf raw tex && mkdir tex && cp "$REPO/viewer/tex/sello.png" tex/
python3 runbake.py | grep baked || true
python3 post.py >/dev/null
# 7) publicar en viewer/
cp "$MR_WORK/web/index.html" "$MR_WORK/web/modelo.js" "$REPO/viewer/"
mkdir -p "$REPO/viewer/tex" && cp tex/*.webp tex/sello.png "$REPO/viewer/tex/"
echo PIPE_OK
