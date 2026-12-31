// Background layers: sea, coastlines (if the public-domain basemap is installed), graticule, cells.

import { cellMap, cellSide, shownRound } from "../data/learning.js";
import { BASE, INK, LAND, MONO, SEA, errorColor, inkOn, thetaColor } from "../theme.js";

export function background(c, P, { view, assets }) {   // 2D only: the globe draws its own Earth
  const [x0, y0] = P(-180, 90), [x1, y1] = P(180, -90);
  c.fillStyle = SEA; c.fillRect(x0, y0, x1 - x0, y1 - y0);
  if (assets.coast) {
    c.fillStyle = LAND; c.strokeStyle = "rgba(255,252,249,0.35)"; c.lineWidth = 0.8;
    for (const ring of assets.coast) {
      c.beginPath();
      ring.forEach(([lon, lat], i) => { const [x, y] = P(lon, lat); i ? c.lineTo(x, y) : c.moveTo(x, y); });
      c.closePath(); c.fill(); c.stroke();
    }
  }
}

/** Graticule with degree labels; the step adapts to the zoom (2D only). */
export function graticule(c, P, { view }) {
  const sc = view.sc, step = [5, 10, 15, 30, 45].find(g => g * sc >= 60) ?? 45;
  c.strokeStyle = INK.faint; c.lineWidth = 1; c.beginPath();
  for (let lon = -180; lon <= 180; lon += step) { const [x, ya] = P(lon, 90), [, yb] = P(lon, -90); c.moveTo(x, ya); c.lineTo(x, yb); }
  for (let lat = -90; lat <= 90; lat += step) { const [xa, y] = P(-180, lat), [xb] = P(180, lat); c.moveTo(xa, y); c.lineTo(xb, y); }
  c.stroke();
  c.fillStyle = INK.muted; c.font = `10px ${MONO}`; c.textBaseline = "top";
  const yTop = Math.max(4, P(0, 90)[1] + 4);        // on the top edge of the world (or of the canvas when zoomed in)
  for (let lon = -180 + step; lon < 180; lon += step) { const [x] = P(lon, 0); if (x > 44 && x < view.W - 30) c.fillText(`${lon}°`, x + 3, yTop); }
  c.textBaseline = "middle";
  for (let lat = -90 + step; lat < 90; lat += step) { const [x, y] = P(-180, lat); const xx = Math.max(x, 44); if (y > 14 && y < view.H - 8) c.fillText(`${lat}°`, xx + 4, y - 6); }   // clear of the zoom buttons
}

/** Cells of side γ (A6): outline and index c, numbered west→east, then south→north. */
export function cells(c, P, { ep, opts, view }) {
  const g = ep.meta.scenario?.cells?.gamma_deg;
  if (!opts.cells || !g) return;
  const nLat = Math.round(180 / g), nLon = Math.round(360 / g), ds = Math.min(g, 3);
  const line = (n, at) => {                          // sampled: cell sides are curved on the globe
    let pen = false;
    for (let i = 0; i <= n; i++) { const p = P(...at(i)); if (!p) { pen = false; continue; } pen ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); pen = true; }
  };
  c.strokeStyle = "rgba(242,175,41,0.45)"; c.lineWidth = 1; c.beginPath();
  for (let j = 0; j <= nLon; j++) line(Math.round(180 / ds), i => [-180 + j * g, -90 + i * ds]);
  for (let i = 0; i <= nLat; i++) line(Math.round(360 / ds), j => [-180 + j * ds, -90 + i * g]);
  c.stroke();
  c.font = `11px ${MONO}`; c.fillStyle = "rgba(242,175,41,0.85)"; c.textAlign = "center"; c.textBaseline = "middle";
  for (let i = 0; i < nLat; i++) for (let j = 0; j < nLon; j++) {
    const p = P(-180 + (j + 0.5) * g, -90 + (i + 0.5) * g);
    if (p && p[0] > 0 && p[0] < view.W && p[1] > 0 && p[1] < view.H) c.fillText(String(i * nLon + j), p[0], p[1]);
  }
  c.textAlign = "start";
}

/** Clear-sky probability θ_c of every cell in the round at time t: estimated by the learner, true, or
 *  their difference (opts.cellmap), with the value in text. A cell that the learner never observed in its
 *  window is hatched. On the globe a cell is drawn when its whole outline is visible. */
export function clearSky(c, P, { ep, t, opts, view }) {
  const g = cellSide(ep), map = g && cellMap(ep, shownRound(ep, t), opts.cellmap);
  if (!map) return;
  const nLon = Math.round(360 / g), n = Math.max(1, Math.round(g / 3)), color = opts.cellmap === "error" ? errorColor : thetaColor;
  c.font = `11px ${MONO}`; c.textAlign = "center"; c.textBaseline = "middle";
  map.forEach((m, k) => {
    const edge = outline(P, g, nLon, n, k);
    if (!edge) return;
    const path = () => { c.beginPath(); edge.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); };
    let ink = INK.secondary;
    if (m.seen && m.value !== null) { const rgb = color(m.value); c.fillStyle = `rgba(${rgb},0.85)`; path(); c.fill(); ink = inkOn(rgb); }
    else hatch(c, path, edge);
    const p = P(-180 + (k % nLon + 0.5) * g, -90 + (Math.floor(k / nLon) + 0.25) * g);   // below the index drawn by `cells`
    if (p && p[0] > 0 && p[0] < view.W && p[1] > 0 && p[1] < view.H) { c.fillStyle = ink; c.fillText(m.text, p[0], p[1]); }
  });
  c.textAlign = "start";
}

/** Outline of the selected cell. */
export function selectedCell(c, P, { ep, cell }) {
  const g = cellSide(ep); if (!g || cell < 0) return;
  const edge = outline(P, g, Math.round(360 / g), Math.max(1, Math.round(g / 3)), cell); if (!edge) return;
  c.strokeStyle = BASE.accent; c.lineWidth = 2.5; c.beginPath();
  edge.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); c.stroke();
}

/** Outline of cell k in px, sampled because its sides are curved on the globe; null when part of it is hidden. */
function outline(P, g, nLon, n, k) {
  const lon = -180 + (k % nLon) * g, lat = -90 + Math.floor(k / nLon) * g, edge = [];
  for (let i = 0; i < n; i++) edge.push(P(lon + g * i / n, lat));
  for (let i = 0; i < n; i++) edge.push(P(lon + g, lat + g * i / n));
  for (let i = 0; i < n; i++) edge.push(P(lon + g - g * i / n, lat + g));
  for (let i = 0; i < n; i++) edge.push(P(lon, lat + g - g * i / n));
  return edge.some(p => !p) ? null : edge;
}

/** Diagonal lines inside a cell: "not observed", which no value of θ looks like. */
function hatch(c, path, edge) {
  const xs = edge.map(p => p[0]), ys = edge.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  c.save(); path(); c.clip();
  c.strokeStyle = "rgba(255,252,249,0.22)"; c.lineWidth = 1; c.beginPath();
  for (let x = x0 - (y1 - y0); x < x1; x += 9) { c.moveTo(x, y1); c.lineTo(x + (y1 - y0), y0); }
  c.stroke(); c.restore();
}

background.only2d = true;
graticule.only2d = true;
