// Quantities derived from the store at time t: what each satellite is doing, and the event log.
// Nothing is inferred: action results and reasons come from the `outcomes` table (log v1).

import { bisectRight } from "./store.js";

/** [s] how long a finished acquisition or a miss stays labelled on the map. */
export const HOLD_S = 300;

export const REASON_TEXT = {
  window_closed: "window closed before imaging", storage_full: "storage full",
  satellite_failed: "satellite failed", episode_end: "episode ended", stopped: "episode stopped",
};

/** Activity of satellite k at time t. */
export function satActivity(ep, k, t) {
  const acts = ep.actionsBy[k], name = ep.sats[k].name;
  const i = bisectRight(ep.actionTimesBy[k], t);
  const act = i >= 0 ? acts[i] : null;
  const out = { action: act ? act.action : null, actionT: act ? act.t : null, target: null, pointing: null, result: null, downlink: null };
  if (act && act.target_id) {
    const o = ep.outcomeOf.get(`${name}|${act.t}`);
    if (!o || t < o.t_end) out.pointing = act.target_id;       // still trying to image it
    else if (t - o.t_end <= HOLD_S) out.result = { target: act.target_id, ...o };
    out.target = act.target_id;
  }
  if (!out.result && i > 0) {                          // a just-finished previous Image action
    const prev = acts[i - 1];
    const o = prev.target_id && ep.outcomeOf.get(`${name}|${prev.t}`);
    if (o && o.t_end <= t && t - o.t_end <= HOLD_S && !out.pointing) out.result = { target: prev.target_id, ...o };
  }
  for (const d of ep.downlinksBy[k]) if (d.t0 <= t && t <= d.t1) { out.downlink = d; break; }
  out.stationInView = null;
  for (const w of ep.stationWindowsBy[k]) if (w.t0 <= t && t <= w.t1) { out.stationInView = w.object; break; }
  out.imaged = ep.acquisitions.filter(a => a.sat === name && a.t <= t).length;
  return out;
}

/** Chronological event list (built once per store version). */
export function buildEvents(ep) {
  const ev = [];
  const push = (t, sat, kind, text) => ev.push({ t, sat, k: sat === null ? -1 : ep.satIndex.get(sat), kind, text });
  for (const a of ep.actions) {
    if (a.target_id) push(a.t, a.sat, "image", `task: image ${a.target_id}`);
    else if (a.action === "downlink") push(a.t, a.sat, "downlink", "task: downlink");
    else push(a.t, a.sat, "charge", `task: ${a.action}`);
  }
  for (const o of ep.outcomes) {
    if (o.result === "missed") push(o.t_end, o.sat, "missed", `missed ${o.target_id}: ${REASON_TEXT[o.reason] || o.reason}`);
  }
  for (const q of ep.acquisitions) push(q.t, q.sat, "acquired", `acquired ${q.target_id} · off-nadir ${q.off_nadir_deg.toFixed(1)}°${q.duplicate ? " · duplicate" : ""}`);
  for (const d of ep.downlinks) push(d.t1, d.sat, "downlink", `downlinked ${(d.bits / 8e6).toFixed(1)} MB to ${d.station ?? "?"}`);
  ep.stationWindowsBy.forEach((ws, k) => {
    for (const w of ws) {
      push(w.t0, ep.sats[k].name, "contact", `contact start: ${w.object}`);
      push(w.t1, ep.sats[k].name, "contact", `contact end: ${w.object}`);
    }
  });
  ev.sort((a, b) => a.t - b.t || a.k - b.k);
  return ev;
}
