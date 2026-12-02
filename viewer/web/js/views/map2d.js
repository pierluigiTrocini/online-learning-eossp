// 2D equirectangular map. Camera: centre (cx, cy) in degrees (cx unbounded: the world repeats in
// longitude) and zoom z relative to the whole world fitting the width.

import { BaseView } from "./view.js";

const ZMIN = 1, ZMAX = 40;

export class Map2D extends BaseView {
  constructor(host, opts) { super(host, opts); this.kind = "2d"; this.cam = { cx: 0, cy: 0, z: 1 }; this.off = 0; this.resize(); }
  get sc() { return Math.min(this.W / 360, this.H / 180) * this.cam.z; }   // z = 1: whole world visible
  X(lon) { return this.W / 2 + (lon + this.off - this.cam.cx) * this.sc; }
  Y(lat) { return this.H / 2 - (lat - this.cam.cy) * this.sc; }
  clamp() {                                         // vertically the map never leaves the poles
    if (!this.H) return;
    const half = this.H / this.sc / 2;
    this.cam.cy = half >= 90 ? 0 : Math.max(-90 + half, Math.min(90 - half, this.cam.cy));
  }
  reset() { this.cam = { cx: 0, cy: 0, z: 1 }; this.clamp(); }
  snap() { return { ...this.cam }; }
  panTo(s, dx, dy) { this.cam.cx = s.cx - dx / this.sc; this.cam.cy = s.cy + dy / this.sc; this.clamp(); }
  zoomAt(f, x, y) {
    const c = this.cam, z1 = Math.max(ZMIN, Math.min(ZMAX, c.z * f)); if (z1 === c.z) return;
    const s0 = this.sc, lon = c.cx + (x - this.W / 2) / s0, lat = c.cy - (y - this.H / 2) / s0;
    c.z = z1; const s1 = this.sc; c.cx = lon - (x - this.W / 2) / s1; c.cy = lat + (y - this.H / 2) / s1; this.clamp();
  }
  centerOn(lon, lat) { this.cam.cx = lon + 360 * Math.round((this.cam.cx - lon) / 360); this.cam.cy = lat; this.clamp(); }
  coordAt(x, y) {
    const lat = this.cam.cy - (y - this.H / 2) / this.sc; if (Math.abs(lat) > 90) return null;
    return { lat, lon: ((this.cam.cx + (x - this.W / 2) / this.sc + 180) % 360 + 360) % 360 - 180 };
  }
  /** Longitude offsets (multiples of 360°) of the world copies that intersect the viewport. */
  copies() {
    const left = this.cam.cx - this.W / 2 / this.sc, right = this.cam.cx + this.W / 2 / this.sc, out = [];
    for (let k = Math.floor((left + 180) / 360); k <= Math.floor((right + 180) / 360); k++) out.push(360 * k);
    return out;
  }
  /** Draw `layers` (functions (ctx, P, ctxInfo)) once per world copy. */
  draw(layers, info) {
    const c = this.ctx; this.hits = [];
    c.clearRect(0, 0, this.W, this.H);
    for (this.off of this.copies()) {
      const P = (lon, lat) => [this.X(lon), this.Y(lat)];
      for (const layer of layers) layer(c, P, { ...info, view: this, wrap: true });
    }
    this.off = 0;
  }
}
