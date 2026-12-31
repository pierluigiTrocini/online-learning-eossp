// Activity layers: imaging footprint, station coverage, satellite→target / station links, state labels.

import { assignments } from "../data/assign.js";
import { REASON_TEXT, satActivity } from "../data/derive.js";
import { INK, MONO, STATUS, rgba, satColor } from "../theme.js";
import { satRho } from "./scene.js";

const D2R = Math.PI / 180;

/** Angular radius [rad] of the ground zone seen above elevation `elevDeg` from altitude h. */
export function zoneAngle(R, h, elevDeg) {
  const e = elevDeg * D2R;
  return Math.acos((R * Math.cos(e)) / (R + h)) - e;
}

/** Small circle of angular radius lam around (lat0, lon0), with unwrapped (continuous) longitudes. */
export function ring(lat0, lon0, lam, n = 96) {
  const p0 = lat0 * D2R, l0 = lon0 * D2R, pts = []; let prev = null;
  for (let k = 0; k <= n; k++) {
    const b = (k / n) * 2 * Math.PI;
    const p = Math.asin(Math.sin(p0) * Math.cos(lam) + Math.cos(p0) * Math.sin(lam) * Math.cos(b));
    let l = l0 + Math.atan2(Math.sin(b) * Math.sin(lam) * Math.cos(p0), Math.cos(lam) - Math.sin(p0) * Math.sin(p));
    if (prev !== null) l += 2 * Math.PI * Math.round((prev - l) / (2 * Math.PI));
    prev = l; pts.push([l / D2R, p / D2R]);
  }
  return pts;
}

/** Path of a ring; returns true if every point is visible (then it can be filled). */
function strokeRing(c, P, pts) {
  let pen = false, all = true;
  c.beginPath();
  for (const [lon, lat] of pts) {
    const p = P(lon, lat);
    if (!p) { pen = false; all = false; continue; }
    pen ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); pen = true;
  }
  return all;
}

const altitude = (ep, k) => (ep.sats[k].a_m ?? 6878136.6) - (ep.meta.earth_radius_m ?? 6378136.6);

/** Imaging field of regard (elevation ≥ the satellite's minimum imaging elevation). */
export function footprints(c, P, { ep, t, opts, cache }) {
  if (!opts.footprint) return;
  const R = ep.meta.earth_radius_m ?? 6378136.6;
  ep.tracks.forEach((tr, k) => {
    const s = cache.state[k]; if (!s) return;
    const lam = zoneAngle(R, altitude(ep, k), ep.sats[k].image_min_elev_deg ?? 45);
    const col = satColor(k);
    if (strokeRing(c, P, ring(s.lat, s.lon, lam))) { c.fillStyle = rgba(col, 0.12); c.fill(); }
    c.strokeStyle = rgba(col, 0.85); c.lineWidth = 1; c.stroke();
  });
}

/** Zone from which a ground station sees the satellite (station minimum elevation), dashed. */
export function coverage(c, P, { ep, opts, cache }) {
  if (!opts.coverage) return;
  const R = ep.meta.earth_radius_m ?? 6378136.6, el = ep.meta.gs_min_elev_deg ?? 10;
  ep.tracks.forEach((tr, k) => {
    const s = cache.state[k]; if (!s) return;
    strokeRing(c, P, ring(s.lat, s.lon, zoneAngle(R, altitude(ep, k), el), 120));
    c.setLineDash([6, 5]); c.strokeStyle = rgba(satColor(k), 0.6); c.lineWidth = 1; c.stroke(); c.setLineDash([]);
  });
}

const near = (lon, ref) => lon + 360 * Math.round((ref - lon) / 360);   // copy of lon closest to ref

/** Lines satellite → target being imaged (solid) and satellite → station during downlink (dashed). */
export function links(c, P, { ep, opts, cache }) {
  if (!opts.links) return;
  ep.tracks.forEach((tr, k) => {
    const s = cache.state[k], a = cache.activity[k]; if (!s || !a) return;
    const p0 = P(s.lon, s.lat, satRho(ep, k)), col = satColor(k); if (!p0) return;
    const [x0, y0] = p0;
    if (a.pointing) {
      const g = ep.targets[ep.targetIndex.get(a.pointing)], p1 = g && P(near(g.lon_deg, s.lon), g.lat_deg);
      if (p1) { const [x1, y1] = p1; c.strokeStyle = rgba(col, 0.9); c.lineWidth = 1.5; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke(); c.strokeRect(x1 - 6, y1 - 6, 12, 12); }
    }
    if (a.downlink) {
      const g = ep.stations.find(st => st.name === a.downlink.station), p1 = g && P(near(g.lon_deg, s.lon), g.lat_deg);
      if (p1) { const [x1, y1] = p1; c.setLineDash([5, 4]); c.strokeStyle = rgba(col, 0.9); c.lineWidth = 1.5; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke(); c.setLineDash([]); }
    }
  });
}

/** Short state tags next to targets and stations, pushed down when they would overlap. */
export function labels(c, P, { ep, opts, cache, view }) {
  if (!opts.labels) return;
  const placed = [], fs = 11, h = fs + 6;
  c.font = `${fs}px ${MONO}`; c.textBaseline = "middle";
  const tag = (x, y, k, icon, iconCol, text) => {
    const name = ep.sats[k].name + " ", w0 = c.measureText(name).width, w1 = icon ? c.measureText(icon + " ").width : 0;
    const w = w0 + w1 + c.measureText(text).width + 10;
    if (x < -10 || x > view.W + 10 || y < -h || y > view.H + h) return;   // anchor of another world copy
    let X = Math.min(Math.max(x, 4), view.W - w - 4), Y = y;
    for (let n = 0; n < 20 && placed.some(q => X < q[0] + q[2] && X + w > q[0] && Y < q[1] + q[3] + 2 && Y + h + 2 > q[1]); n++) Y += h + 2;
    placed.push([X, Y, w, h]);
    c.fillStyle = "rgba(31,3,24,0.92)"; c.fillRect(X, Y, w, h);
    c.strokeStyle = satColor(k); c.lineWidth = 1; c.strokeRect(X + 0.5, Y + 0.5, w - 1, h - 1);
    c.fillStyle = INK.primary; c.fillText(name, X + 5, Y + h / 2);
    if (icon) { c.fillStyle = iconCol; c.fillText(icon, X + 5 + w0, Y + h / 2); }
    c.fillStyle = INK.secondary; c.fillText(text, X + 5 + w0 + w1, Y + h / 2);
  };
  ep.tracks.forEach((tr, k) => {
    const s = cache.state[k], a = cache.activity[k]; if (!s || !a) return;
    const at = id => { const g = ep.targets[ep.targetIndex.get(id)]; return g ? P(near(g.lon_deg, s.lon), g.lat_deg) : null; };
    if (a.pointing) { const p = at(a.pointing); if (p) tag(p[0] + 10, p[1] - h - 4, k, "", "", `imaging ${a.pointing}`); }
    if (a.result) {
      const p = at(a.result.target);
      if (p && a.result.result === "done") tag(p[0] + 10, p[1] + 6, k, "✔", STATUS.good, `acquired ${a.result.target}`);
      else if (p && a.result.result === "missed") tag(p[0] + 10, p[1] + 6, k, "✖", STATUS.critical, `missed ${a.result.target} (${REASON_TEXT[a.result.reason] || a.result.reason})`);
    }
    const stName = a.downlink ? a.downlink.station : a.stationInView;
    if (stName) {
      const g = ep.stations.find(st => st.name === stName);
      const p = g && P(near(g.lon_deg, s.lon), g.lat_deg);
      if (p) { const [x, y] = p; tag(x + 10, y + 10, k, "⇄", INK.primary, a.downlink ? `downlink to ${stName}` : `${stName} in view`); }
    }
  });
}

/** Per-frame cache: state and activity of every satellite at t, and the satellite of every assigned
 *  target (computed once, used by all layers). */
export function frameCache(ep, t) {
  const activity = ep.sats.map((_, k) => satActivity(ep, k, t));
  return { state: ep.tracks.map(tr => tr.at(t)), activity, assigned: assignments(ep, t, activity) };
}
