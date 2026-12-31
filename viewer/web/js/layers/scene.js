// Data layers: ground tracks, targets, ground stations, satellites.

import { BASE, INK, MONO, rgba, satColor, satTint } from "../theme.js";

/** Polyline over (lon, lat) samples [i0, i1], broken at the antimeridian (2D) and on the hidden side (3D). */
function polyline(c, P, lon, lat, i0, i1, wrap) {
  let pen = false;
  c.beginPath();
  for (let i = i0; i <= i1; i++) {
    if (wrap && i > i0 && Math.abs(lon[i] - lon[i - 1]) > 180) pen = false;
    const p = P(lon[i], lat[i]);
    if (!p) { pen = false; continue; }
    pen ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); pen = true;
  }
  c.stroke();
}

/** Ground tracks: one round period Π back (solid) and Π/2 ahead (dashed, replay only). */
export function tracks(c, P, { ep, t, opts, sel, wrap }) {
  if (!opts.tracks) return;
  const back = ep.period || 5700, ahead = ep.source === "replay" ? (ep.period || 5700) / 2 : 0;
  ep.tracks.forEach((tr, k) => {
    const n = tr.t.length; if (n < 2) return;
    const col = satColor(k), now = tr.at(t).i;
    const iBack = Math.max(0, lowerIndex(tr.t, t - back)), iAhead = Math.min(n - 1, lowerIndex(tr.t, t + ahead) + 1);
    c.lineWidth = k === sel ? 2 : 1.5; c.strokeStyle = rgba(col, k === sel ? 0.95 : 0.75); c.setLineDash([]);
    polyline(c, P, tr.lon, tr.lat, iBack, now, wrap);
    if (iAhead > now) { c.lineWidth = 1; c.strokeStyle = rgba(col, 0.45); c.setLineDash([4, 4]); polyline(c, P, tr.lon, tr.lat, now, iAhead, wrap); c.setLineDash([]); }
  });
}

function lowerIndex(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }

/** Round boundaries kΠ on the visible part of each track: a tick labelled with the round t that starts there. */
export function roundMarks(c, P, { ep, t, opts }) {
  if (!opts.rounds || !ep.period) return;
  const ahead = ep.source === "replay" ? ep.period / 2 : 0, T = ep.nRounds ?? Infinity;
  c.font = `10px ${MONO}`; c.textBaseline = "middle";
  for (let k = Math.max(1, Math.ceil((t - ep.period) / ep.period)); k * ep.period <= Math.min(t + ahead, ep.tEnd) && k < T; k++) {
    ep.tracks.forEach((tr, n) => {
      const a = tr.at(k * ep.period), b = tr.at(k * ep.period + 30); if (!a || !b) return;
      const p = P(a.lon, a.lat), q = P(b.lon, b.lat); if (!p || !q) return;
      const dx = q[0] - p[0], dy = q[1] - p[1], d = Math.hypot(dx, dy); if (!d || d > 200) return;   // antimeridian
      const nx = -dy / d * 6, ny = dx / d * 6;
      c.strokeStyle = satColor(n); c.lineWidth = 2.5;
      c.beginPath(); c.moveTo(p[0] - nx, p[1] - ny); c.lineTo(p[0] + nx, p[1] + ny); c.stroke();
      label(c, `t=${k + 1}`, p[0] + 9, p[1] + 9, INK.secondary);
    });
  }
}

/** Targets, size ~ priority ρ. Free: white outline, faint when the request has not arrived yet
    (a_i > t) or has expired. Assigned: the light tint of its satellite, outline = planned, filled =
    acquired. With a satellite selected, the targets of the others fade. */
export function targets(c, P, { ep, t, opts, view, sel, cache }) {
  if (!opts.targets) return;
  c.lineWidth = 1;
  const assigned = [];                               // drawn after the free ones, on top of them
  for (const g of ep.targets) {
    const p = P(g.lon_deg, g.lat_deg); if (!p) continue;
    const [x, y] = p;
    if (x < -10 || x > view.W + 10 || y < -10 || y > view.H + 10) continue;
    const r = 1.8 + 2.2 * Math.min(1, g.priority), a = cache.assigned.get(g.target_id);
    if (a) { assigned.push({ x, y, r, ...a }); continue; }
    const closed = (g.arrival_s ?? 0) > t || (g.deadline_s ?? Infinity) < t;
    c.strokeStyle = rgba("#FFFCF9", closed ? 0.16 : 0.35 + 0.45 * Math.min(1, g.priority));
    c.strokeRect(x - r + 0.5, y - r + 0.5, 2 * r - 1, 2 * r - 1);
  }
  assigned.sort((a, b) => (a.k === sel) - (b.k === sel));   // those of the selected satellite last
  for (const { x, y, r: r0, k, state } of assigned) {
    const r = r0 + (k === sel ? 1 : 0), tint = satTint(k);
    c.globalAlpha = sel >= 0 && k !== sel ? 0.25 : 1;
    if (state === "acquired") {                      // 1 px dark rim: readable over the cell map too
      c.fillStyle = BASE.bg; c.fillRect(x - r - 1, y - r - 1, 2 * r + 2, 2 * r + 2);
      c.fillStyle = tint; c.fillRect(x - r, y - r, 2 * r, 2 * r);
    } else {
      c.strokeStyle = BASE.bg; c.lineWidth = 3.5; c.strokeRect(x - r, y - r, 2 * r, 2 * r);
      c.strokeStyle = tint; c.lineWidth = 1.5; c.strokeRect(x - r, y - r, 2 * r, 2 * r);
    }
  }
  c.globalAlpha = 1; c.lineWidth = 1;
}

/** Ground stations: triangle + name. */
export function stations(c, P, { ep, view, opts }) {
  if (!opts.stations) return;
  c.font = `11px ${MONO}`; c.textBaseline = "middle";
  for (const g of ep.stations) {
    const p = P(g.lon_deg, g.lat_deg); if (!p) continue;
    const [x, y] = p;
    if (x < -40 || x > view.W + 40) continue;
    c.fillStyle = INK.primary; c.strokeStyle = "#1F0318"; c.lineWidth = 2;
    c.beginPath(); c.moveTo(x, y - 6); c.lineTo(x + 5.5, y + 4); c.lineTo(x - 5.5, y + 4); c.closePath(); c.stroke(); c.fill();
    label(c, g.name, x + 9, y, INK.secondary);
  }
}

function label(c, text, x, y, color) {
  c.lineJoin = "round"; c.lineWidth = 3; c.strokeStyle = "#1F0318"; c.strokeText(text, x, y);
  c.fillStyle = color; c.fillText(text, x, y);
}

/** Satellites: marker with a surface ring, direct name label; selected one gets a frame. */
export function satellites(c, P, { ep, view, sel, follow, cache }) {
  c.font = `11px ${MONO}`; c.textBaseline = "middle";
  ep.tracks.forEach((tr, k) => {
    const s = cache.state[k]; if (!s) return;
    const p = P(s.lon, s.lat, satRho(ep, k)); if (!p) return;
    const [x, y] = p; if (x < -20 || x > view.W + 20) return;
    const col = satColor(k);
    c.fillStyle = "#1F0318"; c.fillRect(x - 6, y - 6, 12, 12);   // 2px surface ring
    c.fillStyle = col; c.fillRect(x - 4, y - 4, 8, 8);
    if (k === sel) { c.strokeStyle = INK.primary; c.lineWidth = 1.5; c.strokeRect(x - 9.5, y - 9.5, 19, 19); if (follow) c.strokeRect(x - 13.5, y - 13.5, 27, 27); }
    label(c, tr.name, x + 12, y - 9, INK.primary);
    view.hits.push({ x, y, k });
  });
}

/** Orbit radius of satellite k in Earth radii (the 3D view draws satellites above the surface). */
export function satRho(ep, k) {
  const R = ep.meta.earth_radius_m ?? 6378136.6;
  return (ep.sats[k].a_m ?? R) / R;
}
