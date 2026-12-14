# Carnes Verón — Media res 3D interactiva

Media res bovina argentina en 3D para **www.carnesveron.com**:

- despiece por **grupo → corte → subcorte**;
- huesos adheridos en los cortes que se venden con hueso;
- grasa y marmoleo horneados a partir de fotos reales;
- sello de Carnes Verón sobre la rueda.

Nomenclatura según el **Nomenclador de Cortes del IPCVA**. Incluye la base de datos local del nomenclador para consulta.

```
viewer/     El visor listo para publicar (three.js r170, sin build). index.html + modelo.js + tex/
embed/      Integración en el sitio: web component <media-res-3d> + sección "Tocá la vaca" de ejemplo
data/       cortes.json (26 cortes, 4 grupos, subcortes, pesos, huesos, usos)
            nomenclador/ base local del IPCVA: 89 cortes, 267 fotos, SQLite + JSON + visor offline
pipeline/   Scripts que regeneran el modelo desde cero (volumen → mallas → GLB → texturas)
```

---

## 1. Ponerlo en carnesveron.com (5 minutos)

1. Subí al hosting estas tres cosas, dentro de una carpeta `/3d/`:
   - `viewer/`
   - `embed/`
   - `data/cortes.json`

   La carpeta `data/nomenclador/` **no hace falta** en el sitio.
2. Abrí `embed/ejemplo-seccion-cortes.html`.
3. Copiá desde `<section id="cortes">` hasta el último `</script>`, junto con el bloque `<style>`.
4. Reemplazá con eso la sección `#cortes` actual de la página.
5. Si la carpeta no se llama `/3d/`, cambiá `const BASE = '/3d/'`.
6. Opcional: completá `const WHATSAPP = '549…'`. Así cada ficha muestra el botón **"Pedir …"**.

Qué ya resuelve la sección de ejemplo:

- **Botones de grupo**: Media res entera, Rueda, Tren de bifes, Costillar y Delantero.
- **Ficha del corte**, armada desde `data/cortes.json`: peso, grasa, hueso, músculos y usos.
- **Links compartibles**: `carnesveron.com/#cortes/vacio` abre directamente el vacío.
- **Cualquier elemento con `data-corte="asado"`** en la página enfoca ese corte al tocarlo. Por ejemplo, desde la calculadora de asado:
  ```html
  <a href="#cortes" data-corte="vacio">Ver el vacío en 3D</a>
  ```
- **Carga diferida (`lazy`)**: el modelo (~5 MB) solo baja cuando la sección está por entrar en pantalla.

### Requisitos del hosting

Solo archivos estáticos: no necesita servidor, base de datos ni build.

- Funciona con Netlify, Vercel, GitHub Pages, cPanel o un S3.
- El visor carga three.js desde `cdn.jsdelivr.net`.
- Si el sitio usa una Content-Security-Policy, permití ese dominio en `script-src`.

## 2. El componente `<media-res-3d>`

```html
<script type="module" src="/3d/embed/media-res-3d.js"></script>
<media-res-3d src="/3d/viewer/index.html" lazy sin-ficha style="height:640px"></media-res-3d>
```

| Atributo | Qué hace |
|---|---|
| `src` | URL del visor (obligatorio; puede estar en otro dominio o un CDN) |
| `corte` / `grupo` | Arranca enfocado (`corte="bife_angosto"`, `grupo="rueda"`) |
| `esqueleto` | Arranca mostrando el esqueleto |
| `lazy` | No carga hasta que se ve |
| `sin-ficha` | Oculta la ficha propia del visor (para usar la del sitio) |

```js
const v = document.querySelector('media-res-3d');
await v.listo;                 // el modelo terminó de cargar
v.enfocar('vacio');            // despieza hasta un corte
v.enfocar('cuadril','tapa-cuadril'); // ...o hasta un subcorte (picaña)
v.enfocar('bife_angosto','t-bone');     // bife angosto con lomo y hueso en T
v.grupo('costillar');          // abre un grupo
v.reset();                     // media res entera
v.esqueleto(true);             // ver esqueleto
v.separacion(1.5);             // 0 … 2.5
v.voltear();                   // cara interna / externa
v.cortes; v.grupos;            // ids disponibles

v.addEventListener('corte-seleccionado', e => {
  // e.detail = { nivel, grupo, corte, sub, nombre, hash }
  gtag?.('event', 'ver_corte', { corte: e.detail.corte });   // ej.: medir qué cortes miran
});
```

### API directa del iframe (sin el componente)

Si preferís usar un `<iframe>` a mano, cargá `viewer/index.html` con estos parámetros:

- `?embed=1&panel=0`
- `&origin=https://www.carnesveron.com`: restringe con quién habla el visor.

Mensajes entre la página y el visor (`postMessage`):

| Dirección | Mensaje |
|---|---|
| → visor | `{type:'mr:go', level:'all'\|'group'\|'cut', group, cut, sub}` |
| → visor | `{type:'mr:skeleton', on}` |
| → visor | `{type:'mr:separation', value}` |
| → visor | `{type:'mr:flip'}` |
| ← visor | `{type:'mr:ready', cuts, groups}` |
| ← visor | `{type:'mr:change', level, group, cut, sub, name, hash}` |

El visor también funciona solo: también se puede abrir `viewer/index.html#rueda` o `#rueda/cuadril`.

## 3. Datos

- **`data/cortes.json`** es la fuente de las fichas. Si se cambia un texto, un peso o los usos ahí, la página lo toma al recargar. No hace falta tocar el 3D.

  Ids de grupo: `rueda`, `tren_bifes`, `costillar`, `delantero`.

  Cada corte tiene: `id`, `nombre`, `grupo`, `descripcion`, `usos[]`, `peso`, `grasa`, `musculos`, `hueso`, `subcortes[]`, `ipcva` (slug en el nomenclador) y `ancla`.
- **`data/nomenclador/`** es la copia local del Nomenclador de Cortes del IPCVA:
  - `index.html`: visor offline con búsqueda y filtros; se abre con doble clic.
  - `nomenclador.json` y `nomenclador_ipcva.db` (SQLite): mismos datos en dos formatos.
  - `build_db.py`: regenera la base.

  Sirve para comparar cada corte del modelo con las fotos oficiales (`pipeline/comparar_con_ipcva.py`).

> ⚠️ Las fotos y textos de `data/nomenclador/` son © IPCVA (carneargentina.org.ar). Por eso el repo
> conviene mantenerlo **privado**. Si se publica, sacar esa carpeta o pedir autorización al IPCVA. Para el
> sitio no se usan.

## 4. Regenerar el modelo (`pipeline/`)

```bash
pip install numpy scipy scikit-image trimesh fast-simplification pygltflib playwright pillow
npm i -g @gltf-transform/cli      # o se usa vía npx
bash pipeline/pipeline.sh         # ~15 min; deja el resultado en viewer/
```

Etapas:

1. **Volumen**: grilla de vóxeles de 4 mm. Etiqueta cada corte a partir de las láminas de despiece y del atlas veterinario.
2. **Huesos procedurales**:
   - vértebras partidas al medio, apófisis y costillas;
   - las costillas siguen la trayectoria real;
   - el cartílago va en la falda.
3. **Músculos**:
   - marching cubes por músculo;
   - formas guiadas por las fotos del IPCVA (el peceto es tubular, el pecho es plano, etc.).
4. **GLB**: simplificación, UV y compresión meshopt.
5. **Horneado**: Chrome headless con WebGL hornea el albedo y la grasa/altura, con colores calibrados contra las fotos.

Variables de entorno:

- `MR_WORK`: carpeta de trabajo (default `./work`).
- `CHROME`: ruta a Chrome si no está en `/usr/bin/google-chrome`.

---

Hecho para Carnes Verón · Est. 1987
