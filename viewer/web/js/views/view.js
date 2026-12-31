// Common view behaviour: canvas sizing (device pixel ratio), pan, zoom and satellite picking.
// Zoom with the wheel needs Ctrl/⌘ (or a trackpad pinch), so scrolling the page never zooms by accident.

export class BaseView {
  constructor(host, { onPick, onChange } = {}) {
    this.host = host; this.onPick = onPick || (() => {}); this.onChange = onChange || (() => {});
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.hint = document.createElement("div");
    this.hint.className = "map-hint"; this.hint.textContent = "Ctrl/⌘ + scroll to zoom"; this.hint.hidden = true;
    host.replaceChildren(this.canvas, this.hint);
    this.pickCells = false;                          // cells can be clicked too (set by main.js)
    this.W = this.H = 0; this.hits = [];            // [{x, y, k}] satellite positions in px, refreshed on draw
    this._bind();                                    // subclasses call resize() once their camera exists
  }

  resize() {
    const dpr = window.devicePixelRatio || 1, r = this.host.getBoundingClientRect();
    this.W = Math.max(200, Math.floor(r.width)); this.H = Math.max(150, Math.floor(r.height));
    this.canvas.width = Math.round(this.W * dpr); this.canvas.height = Math.round(this.H * dpr);
    this.canvas.style.width = this.W + "px"; this.canvas.style.height = this.H + "px";
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.clamp();
  }

  hitSat(x, y) {
    let best = -1, d0 = 14;
    for (const h of this.hits) { const d = Math.hypot(x - h.x, y - h.y); if (d < d0) { d0 = d; best = h.k; } }
    return best;
  }

  _bind() {
    const cv = this.canvas; let drag = null, hintTimer = 0;
    const pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener("wheel", e => {
      if (!(e.ctrlKey || e.metaKey)) {               // let the page scroll; show how to zoom
        this.hint.hidden = false; clearTimeout(hintTimer); hintTimer = setTimeout(() => (this.hint.hidden = true), 1200);
        return;
      }
      e.preventDefault();
      const [x, y] = pos(e); this.zoomAt(Math.exp(-e.deltaY * 0.01), x, y); this.onChange("zoom");
    }, { passive: false });
    cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, s: this.snap(), moved: false }; });
    cv.addEventListener("pointermove", e => {
      const [x, y] = pos(e);
      if (drag) {
        if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 3) drag.moved = true;
        if (drag.moved) { cv.style.cursor = "grabbing"; this.panTo(drag.s, e.clientX - drag.x, e.clientY - drag.y); this.onChange("pan"); }
      } else cv.style.cursor = this.hitSat(x, y) >= 0 || this.pickCells ? "pointer" : "grab";
      this.pointer = this.coordAt(x, y); this.onChange("pointer");
    });
    cv.addEventListener("pointerup", e => {
      cv.style.cursor = "grab";
      if (drag && !drag.moved) { const [x, y] = pos(e); this.onPick(this.hitSat(x, y), this.coordAt(x, y)); }
      drag = null;
    });
    cv.addEventListener("pointerleave", () => { this.pointer = null; this.onChange("pointer"); });
    cv.addEventListener("dblclick", () => { this.reset(); this.onChange("pan"); });
  }
}
