/*!
 * <media-res-3d> — Web component para embeber la media res interactiva de Carnes Verón.
 * Sin dependencias. Envuelve el visor (viewer/index.html) en un iframe y traduce su API postMessage
 * a atributos, métodos y eventos DOM.
 *
 * Uso mínimo:
 *   <script type="module" src="/3d/embed/media-res-3d.js"></script>
 *   <media-res-3d src="/3d/viewer/index.html" style="height:640px"></media-res-3d>
 *
 * Atributos:
 *   src        URL del visor (obligatorio). Puede ser otro dominio.
 *   corte      id de corte inicial (ej. "bife_angosto")      — opcional
 *   grupo      id de grupo inicial (ej. "rueda")             — opcional
 *   esqueleto  presente = arranca mostrando el esqueleto     — opcional
 *   lazy       presente = no carga hasta que entra en pantalla (recomendado: el modelo pesa ~5 MB)
 *   sin-ficha  presente = oculta la ficha lateral del visor (cuando el sitio muestra la suya)
 *
 * Métodos:  enfocar(corte) · grupo(id) · reset() · esqueleto(bool) · separacion(0..2.5) · voltear()
 * Propiedades: .cortes (lista de ids), .grupos, .estado (último estado conocido), .listo (Promise)
 * Eventos (CustomEvent, bubbles):
 *   'media-res-listo'      detail: {cortes, grupos}
 *   'corte-seleccionado'   detail: {nivel, grupo, corte, sub, nombre, hash}   (cada cambio de vista)
 */
const TAG = 'media-res-3d';

class MediaRes3D extends HTMLElement {
  static get observedAttributes() { return ['src', 'corte', 'grupo', 'esqueleto']; }

  constructor() {
    super();
    this.attachShadow({ mode: 'open' }).innerHTML = `
      <style>
        :host{display:block;position:relative;width:100%;height:600px;background:#1a1110;border-radius:14px;overflow:hidden}
        iframe{position:absolute;inset:0;width:100%;height:100%;border:0}
        .ph{position:absolute;inset:0;display:grid;place-items:center;color:#d9c7bd;font:500 15px system-ui;letter-spacing:.02em}
      </style>
      <div class="ph" part="placeholder"><slot>Cargando media res 3D…</slot></div>`;
    this.cortes = []; this.grupos = []; this.estado = null;
    this.listo = new Promise(r => (this._resolve = r));
    this._onMsg = this._onMsg.bind(this);
  }

  connectedCallback() {
    window.addEventListener('message', this._onMsg);
    if (this.hasAttribute('lazy') && 'IntersectionObserver' in window) {
      this._io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { this._io.disconnect(); this._mount(); } }, { rootMargin: '300px' });
      this._io.observe(this);
    } else this._mount();
  }
  disconnectedCallback() { window.removeEventListener('message', this._onMsg); this._io?.disconnect(); }

  attributeChangedCallback(n, a, b) {
    if (a === b || !this._frame) return;
    if (n === 'src') { this._frame.remove(); this._frame = null; this._mount(); }
    else if (n === 'corte' && b) this.enfocar(b);
    else if (n === 'grupo' && b) this.grupo(b);
    else if (n === 'esqueleto') this.esqueleto(this.hasAttribute('esqueleto'));
  }

  _mount() {
    if (this._frame) return;
    const src = this.getAttribute('src'); if (!src) return;
    const u = new URL(src, location.href);
    u.searchParams.set('embed', '1');
    u.searchParams.set('origin', location.origin);
    if (this.hasAttribute('sin-ficha')) u.searchParams.set('panel', '0');
    this._origin = u.origin;
    const f = document.createElement('iframe');
    f.src = u.toString(); f.title = 'Media res 3D interactiva — cortes de carne argentinos';
    f.allow = 'fullscreen'; f.loading = 'eager';
    this.shadowRoot.appendChild(f); this._frame = f;
  }

  _post(msg) {
    this.listo.then(() => this._frame?.contentWindow?.postMessage(msg, this._origin === 'null' ? '*' : this._origin));
    return this;
  }

  _onMsg(e) {
    if (!this._frame || e.source !== this._frame.contentWindow) return;
    const d = e.data || {};
    if (d.type === 'mr:ready') {
      this.cortes = d.cuts || []; this.grupos = d.groups || [];
      this.shadowRoot.querySelector('.ph')?.remove();
      this._resolve();
      this.dispatchEvent(new CustomEvent('media-res-listo', { bubbles: true, composed: true, detail: { cortes: this.cortes, grupos: this.grupos } }));
      const c = this.getAttribute('corte'), g = this.getAttribute('grupo');
      if (c) this.enfocar(c); else if (g) this.grupo(g);
      if (this.hasAttribute('esqueleto')) this.esqueleto(true);
    } else if (d.type === 'mr:change') {
      this.estado = { nivel: d.level, grupo: d.group, corte: d.cut, sub: d.sub, nombre: d.name, hash: d.hash };
      this.dispatchEvent(new CustomEvent('corte-seleccionado', { bubbles: true, composed: true, detail: this.estado }));
    }
  }

  /** Despieza hasta un corte (y opcionalmente un subcorte). */
  enfocar(corte, sub) { return this._post({ type: 'mr:go', level: sub ? 'sub' : 'cut', cut: corte, sub }); }
  /** Abre un grupo: delantero | costillar | rueda | ... (ver .grupos) */
  grupo(id) { return this._post({ type: 'mr:go', level: 'group', group: id }); }
  /** Vuelve a la media res entera. */
  reset() { return this._post({ type: 'mr:go', level: 'all' }); }
  esqueleto(on = true) { return this._post({ type: 'mr:skeleton', on: !!on }); }
  separacion(v) { return this._post({ type: 'mr:separation', value: Math.max(0, Math.min(2.5, +v)) }); }
  voltear() { return this._post({ type: 'mr:flip' }); }
}

if (!customElements.get(TAG)) customElements.define(TAG, MediaRes3D);
export default MediaRes3D;
