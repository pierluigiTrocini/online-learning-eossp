// 3D view: orthographic globe. Our own code, no third-party library.
// - The Earth is a full-screen WebGL quad: the fragment shader inverts the orthographic projection
//   per pixel and samples an equirectangular texture rasterised from the Natural Earth coastlines
//   (public domain). Sharp at any zoom, cheap to rotate.
// - Day/night: an approximate subsolar point (simplified solar ephemeris, ~1° accuracy) darkens
//   the night side. It is a visual aid, not the eclipse model: eclipses come from the log.
// - Data layers are the same as in 2D, drawn on a 2D canvas on top with a projection P that
//   returns null for points on the hidden side.

import { BaseView } from "./view.js";
import { LAND, SEA } from "../theme.js";

const D2R = Math.PI / 180;
const ZMIN = 0.6, ZMAX = 12;

const VERT = `attribute vec2 a; varying vec2 v; void main() { v = a; gl_Position = vec4(a, 0.0, 1.0); }`;
const FRAG = `precision highp float;
varying vec2 v;
uniform sampler2D tex;
uniform vec2 size;      // canvas size [px]
uniform float R;        // globe radius [px]
uniform vec2 cam;       // centre lon, lat [rad]
uniform vec3 sun;       // unit vector to the Sun, Earth-fixed frame
uniform float useSun;
void main() {
  vec2 px = (v * 0.5 + 0.5) * size;
  float x = (px.x - size.x * 0.5) / R, y = (px.y - size.y * 0.5) / R;
  float r2 = x * x + y * y;
  if (r2 > 1.0) { gl_FragColor = vec4(0.0); return; }
  float z = sqrt(1.0 - r2), s0 = sin(cam.y), c0 = cos(cam.y);
  float lat = asin(clamp(z * s0 + y * c0, -1.0, 1.0));
  float lon = cam.x + atan(x, c0 * z - y * s0);
  vec2 uv = vec2(fract(lon / 6.2831853 + 0.5), 0.5 - lat / 3.1415927);
  vec3 col = texture2D(tex, uv).rgb;
  vec3 n = vec3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
  float day = useSun > 0.5 ? smoothstep(-0.08, 0.08, dot(n, sun)) : 1.0;
  float limb = 0.62 + 0.38 * z;
  gl_FragColor = vec4(col * limb * mix(0.45, 1.0, day), 1.0);
}`;

/** Approximate subsolar point (deg) at a UTC date: low-precision solar ephemeris (Astronomical Almanac). */
export function subsolar(date) {
  const n = date.getTime() / 86400000 + 2440587.5 - 2451545.0;
  const L = (280.46 + 0.9856474 * n) * D2R, g = (357.528 + 0.9856003 * n) * D2R;
  const lam = L + (1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * D2R, eps = (23.439 - 4e-7 * n) * D2R;
  const dec = Math.asin(Math.sin(eps) * Math.sin(lam));
  const ra = Math.atan2(Math.cos(eps) * Math.sin(lam), Math.cos(lam));
  const gmst = (280.46061837 + 360.98564736629 * n) * D2R;
  let lon = (ra - gmst) / D2R; lon = ((lon + 180) % 360 + 360) % 360 - 180;
  return { lat: dec / D2R, lon };
}

/** Equirectangular texture (2048x1024) rasterised from the coastline rings. */
function earthTexture(coast) {
  const W = 2048, H = 1024, cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const c = cv.getContext("2d");
  c.fillStyle = SEA; c.fillRect(0, 0, W, H);
  if (coast) {
    c.fillStyle = LAND; c.strokeStyle = "rgba(255,252,249,0.45)"; c.lineWidth = 1.2;
    for (const ring of coast) {
      c.beginPath();
      ring.forEach(([lon, lat], i) => { const x = ((lon + 180) / 360) * W, y = ((90 - lat) / 180) * H; i ? c.lineTo(x, y) : c.moveTo(x, y); });
      c.closePath(); c.fill(); c.stroke();
    }
  }
  c.strokeStyle = "rgba(255,252,249,0.10)"; c.lineWidth = 1;       // graticule every 30°
  for (let lon = -180; lon <= 180; lon += 30) { const x = ((lon + 180) / 360) * W; c.beginPath(); c.moveTo(x, 0); c.lineTo(x, H); c.stroke(); }
  for (let lat = -60; lat <= 60; lat += 30) { const y = ((90 - lat) / 180) * H; c.beginPath(); c.moveTo(0, y); c.lineTo(W, y); c.stroke(); }
  return cv;
}

export class Globe3D extends BaseView {
  constructor(host, opts) {
    super(host, opts);
    this.kind = "3d"; this.cam = { lon: 0, lat: 20, z: 1 };
    this.gl = null; this.texFor = undefined;
    this.glCanvas = document.createElement("canvas");
    this.glCanvas.className = "globe-gl";
    host.insertBefore(this.glCanvas, this.canvas);
    this._initGL();
    this.resize();
  }

  get ok() { return !!this.gl; }
  get R() { return 0.45 * Math.min(this.W, this.H) * this.cam.z; }

  _initGL() {
    const gl = this.glCanvas.getContext("webgl", { antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });   // kept for PNG export
    if (!gl) return;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG)); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
    gl.useProgram(prog);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "a"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.u = Object.fromEntries(["tex", "size", "R", "cam", "sun", "useSun"].map(n => [n, gl.getUniformLocation(prog, n)]));
    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    this.gl = gl;
  }

  resize() {
    super.resize();
    if (!this.glCanvas) return;
    const dpr = window.devicePixelRatio || 1;
    this.glCanvas.width = Math.round(this.W * dpr); this.glCanvas.height = Math.round(this.H * dpr);
    this.glCanvas.style.width = this.W + "px"; this.glCanvas.style.height = this.H + "px";
  }

  clamp() { if (this.cam) this.cam.lat = Math.max(-89, Math.min(89, this.cam.lat)); }
  reset() { this.cam = { lon: 0, lat: 20, z: 1 }; }
  snap() { return { ...this.cam }; }
  panTo(s, dx, dy) {
    const k = 1 / (this.R * D2R);
    this.cam.lon = wrap(s.lon - dx * k); this.cam.lat = s.lat + dy * k; this.clamp();
  }
  zoomAt(f) { this.cam.z = Math.max(ZMIN, Math.min(ZMAX, this.cam.z * f)); }
  centerOn(lon, lat) { this.cam.lon = wrap(lon); this.cam.lat = lat; this.clamp(); }
  get followZoom() { return 2.2; }

  /** Orthographic projection; rho = radius in Earth radii (1 = surface). null on the hidden side. */
  P(lon, lat, rho = 1) {
    const f = lat * D2R, dl = (lon - this.cam.lon) * D2R, f0 = this.cam.lat * D2R;
    const cf = Math.cos(f), sf = Math.sin(f), cd = Math.cos(dl), s0 = Math.sin(f0), c0 = Math.cos(f0);
    const cosc = s0 * sf + c0 * cf * cd;
    if (cosc < 0 && rho * Math.sqrt(Math.max(0, 1 - cosc * cosc)) < 1) return null;
    const R = this.R * rho;
    return [this.W / 2 + R * cf * Math.sin(dl), this.H / 2 - R * (c0 * sf - s0 * cf * cd)];
  }

  coordAt(mx, my) {
    const x = (mx - this.W / 2) / this.R, y = (this.H / 2 - my) / this.R, r2 = x * x + y * y;
    if (r2 > 1) return null;
    const z = Math.sqrt(1 - r2), f0 = this.cam.lat * D2R, s0 = Math.sin(f0), c0 = Math.cos(f0);
    return { lat: Math.asin(z * s0 + y * c0) / D2R, lon: wrap(this.cam.lon + Math.atan2(x, c0 * z - y * s0) / D2R) };
  }

  _drawEarth(info) {
    const gl = this.gl; if (!gl) return;
    const coast = info.assets.coast || null;
    if (this.texFor !== coast) {                      // (re)build the texture once the basemap is loaded
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, earthTexture(coast));
      this.texFor = coast;
    }
    const dpr = window.devicePixelRatio || 1;
    gl.viewport(0, 0, this.glCanvas.width, this.glCanvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1i(this.u.tex, 0);
    gl.uniform2f(this.u.size, this.glCanvas.width, this.glCanvas.height);
    gl.uniform1f(this.u.R, this.R * dpr);
    gl.uniform2f(this.u.cam, this.cam.lon * D2R, this.cam.lat * D2R);
    const date = info.ep && info.ep.utc(info.t);
    if (date && info.opts.daynight !== false) {
      const s = subsolar(date), la = s.lat * D2R, lo = s.lon * D2R;
      gl.uniform3f(this.u.sun, Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)); gl.uniform1f(this.u.useSun, 1);
    } else gl.uniform1f(this.u.useSun, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  draw(layers, info) {
    const c = this.ctx; this.hits = [];
    c.clearRect(0, 0, this.W, this.H);
    this._drawEarth(info);
    if (!this.gl) { c.fillStyle = SEA; c.beginPath(); c.arc(this.W / 2, this.H / 2, this.R, 0, 2 * Math.PI); c.fill(); }
    c.strokeStyle = "rgba(242,175,41,0.6)"; c.lineWidth = 1;          // globe outline
    c.beginPath(); c.arc(this.W / 2, this.H / 2, this.R, 0, 2 * Math.PI); c.stroke();
    const P = (lon, lat, rho) => this.P(lon, lat, rho);
    for (const layer of layers) if (!layer.only2d) layer(c, P, { ...info, view: this, wrap: false });
  }
}

const wrap = x => ((x + 180) % 360 + 360) % 360 - 180;
