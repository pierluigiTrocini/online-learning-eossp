// Which satellite each target belongs to at time t. A pure function of the rows, so replay and live
// share it. No drawing and no DOM here (tests/viewer/assignment.test.mjs).

/** Assigned targets at time t: Map(target_id -> {k, state}); the latest assignment wins.
 *  "planned": in the plan of satellite k in the current round, or being imaged by it (policies
 *  without a plan), and not imaged yet. "acquired": imaged by satellite k. A planned task that is
 *  lost goes back to what it was when its round ends.
 *  @param activity  `satActivity` of every satellite at t */
export function assignments(ep, t, activity) {
  const out = new Map(), round = ep.roundOf(t);
  for (const a of ep.acquisitions) if (a.t <= t) out.set(a.target_id, { k: ep.satIndex.get(a.sat), state: "acquired", t: a.t });
  for (const [target, k] of ep.planned.get(round) ?? []) {
    const a = out.get(target);
    if (a && a.k === k && a.t >= (round - 1) * ep.period) continue;   // already imaged in this round
    out.set(target, { k, state: "planned" });
  }
  activity.forEach((act, k) => {
    if (!act.pointing) return;
    const a = out.get(act.pointing);
    if (a && (a.state === "planned" || (a.k === k && a.t >= act.actionT))) return;
    out.set(act.pointing, { k, state: "planned" });
  });
  return out;
}
