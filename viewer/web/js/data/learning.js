// What the learner knows, chooses and loses, round by round (log schema v8: `learner_cells`, `choices`,
// `regret`, `emergencies`). Pure functions of the rows and of the round: replay and live share them,
// so they show the same values. No drawing and no DOM here (tests/viewer/learning.test.mjs).

/** Rows about the learning of one episode, indexed by round. */
export class Learning {
  constructor() {
    this.cells = new Map();                           // round -> rows of learner_cells, by cell_id
    this.choices = new Map();                         // round -> rows of choices
    this.regret = new Map();                          // round -> row of regret
    this.emergencies = new Map();                     // round -> row of emergencies
  }

  add(table, r) {
    if (table === "learner_cells") { if (!this.cells.has(r.t)) this.cells.set(r.t, []); this.cells.get(r.t)[r.cell_id] = r; }
    else if (table === "choices") { if (!this.choices.has(r.t)) this.choices.set(r.t, []); this.choices.get(r.t).push(r); }
    else if (table === "regret") this.regret.set(r.t, r);
    else if (table === "emergencies") this.emergencies.set(r.t, r);
  }

  /** The policy has estimates to show (greedy, random, priorities and π* have none). */
  get hasEstimates() { return this.cells.size > 0; }
}

/** Round shown at time t: the current one, or the one before while its first rows are still on the way (live). */
export function shownRound(ep, t) {
  const r = ep.roundOf(t);
  return r !== null && !ep.theta.has(r) && ep.theta.has(r - 1) ? r - 1 : r;
}

/** Side γ of the cells [deg], or null. */
export const cellSide = ep => ep.meta.scenario?.cells?.gamma_deg ?? null;

/** Cell that contains a point: numbered west→east, then south→north (A6), as in core/cells.py. */
export function cellOf(gamma, lat, lon) {
  const nLat = Math.round(180 / gamma), nLon = Math.round(360 / gamma);
  const i = Math.min(nLat - 1, Math.max(0, Math.floor((lat + 90) / gamma)));
  return i * nLon + ((Math.floor((lon + 180) / gamma) % nLon) + nLon) % nLon;
}

export const CELL_MAPS = ["off", "estimated", "true", "error"];

/** Values of the cell map in a round, one per class: [{value, seen, text}], or null when there is nothing to show.
 *  estimated and true: clear-sky probability θ in 0..1; error: estimated − true. `seen` is false for a class
 *  without outcomes in the window: its estimate is missing, or only the prior. */
export function cellMap(ep, round, kind) {
  const theta = ep.theta.get(round), rows = ep.learning.cells.get(round);
  if (kind === "true") return theta ? theta.map(x => ({ value: x, seen: true, text: percent(x) })) : null;
  if ((kind !== "estimated" && kind !== "error") || !rows) return null;
  return rows.map(r => {
    const seen = r.n > 0;
    if (r.estimate === null) return { value: null, seen, text: "no data" };
    if (kind === "estimated") return { value: r.estimate, seen, text: seen ? percent(r.estimate) : `prior ${percent(r.estimate)}` };
    return seen ? { value: r.estimate - r.theta, seen, text: signed(r.estimate - r.theta) } : { value: null, seen, text: "no data" };
  });
}

export const percent = x => `${Math.round(100 * x)}%`;
/** Percentage points with their sign; "−" is a real minus. */
export const signed = x => { const v = Math.round(100 * x); return v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v)}`; };

/** What the learner knew about a cell from round 1 to `round`: columns for a chart, null where not defined. */
export function cellHistory(ep, cell, round) {
  const out = { t: [], estimate: [], low: [], high: [], truth: [] };
  for (let t = 1; t <= round; t++) {
    const r = ep.learning.cells.get(t)?.[cell];
    out.t.push(t);
    out.estimate.push(r && r.n > 0 ? r.estimate : null);   // without outcomes there is at most the prior
    out.low.push(r?.low ?? null); out.high.push(r?.high ?? null);
    out.truth.push(ep.theta.get(t)?.[cell] ?? null);
  }
  return out;
}

/** What the interval of the learner means, in words. */
export function intervalMeaning(learner) {
  if (learner?.kind === "ucb") return "estimate ± bonus of UCB: its optimism, not a calibrated confidence interval";
  if (learner?.kind === "thompson") return "90% credible interval of the posterior";
  return "";
}

/** Learner with its parameters, as in the metadata of the log. */
export function learnerText(learner) {
  if (!learner) return "";
  const w = "window" in learner ? `W = ${learner.window ?? "∞"}` : "";
  if (learner.kind === "ucb") return `UCB, ${w}, ξ = ${learner.xi}`;
  if (learner.kind === "thompson") return `Thompson sampling, ${w}`;
  return learner.kind === "known_theta" ? "π*: knows θ" : learner.kind;
}

/** Tasks planned in a round, best score first, each with the two parts of its score:
 *  weight × estimate and weight × bonus. A class never observed has no estimate, so its whole score is
 *  optimism. `estimated` is null for a policy without estimates. `imposed`: round of the emergency channel. */
export function choicesOf(ep, round) {
  const rows = (ep.learning.choices.get(round) ?? []).map(r => {
    const [sat, target] = r.task_id.split("|"), plain = r.exploration === null;
    const estimated = plain ? null : r.estimate === null ? 0 : r.weight * r.estimate;
    return { task: r.task_id, sat, target, cell: r.cell_id, weight: r.weight, score: r.score, estimated, bonus: plain ? null : r.score - estimated, observed: r.estimate !== null, exploration: r.exploration === true };
  });
  rows.sort((a, b) => b.score - a.score || (a.task < b.task ? -1 : 1));
  return { imposed: ep.learning.emergencies.has(round), rows };
}

/** Rounds in which θ changed suddenly (A11), up to `round`. Empty when θ drifts: it changes in every round. */
export function thetaChanges(ep, round) {
  const sc = ep.meta.scenario ?? {}, out = [];
  if (!sc.features?.nonstationarity || sc.nonstationarity?.theta !== "piecewise") return out;
  for (let t = 2; t <= round; t++) {
    const a = ep.theta.get(t - 1), b = ep.theta.get(t);
    if (a && b && a.some((x, c) => x !== b[c])) out.push(t);
  }
  return out;
}

/** The two regrets up to `round`, one value per round or cumulated. The rounds of the emergency channel do
 *  not count: they add 0. `trajectory` is null everywhere when the log has no episode of π* to compare with;
 *  `reference` is then false, or null while no round of the learner is there yet. */
export function regretSeries(ep, round, cumulative) {
  const rows = []; for (let t = 1; t <= round; t++) if (ep.learning.regret.has(t)) rows.push(ep.learning.regret.get(t));
  const mine = rows.filter(r => r.controlled), reference = mine.length ? mine.every(r => r.trajectory_regret !== null) : null;
  const column = key => { let sum = 0; return rows.map(r => (sum = cumulative ? sum + r[key] : r[key])); };
  return {
    t: rows.map(r => r.t), perRound: column("per_round_regret"), trajectory: reference ? column("trajectory_regret") : rows.map(() => null),
    reference, emergencies: rows.filter(r => !r.controlled).map(r => r.t), changes: thetaChanges(ep, round),
  };
}

/** Command that computes π* for this episode. In live only π* runs: the episode is then restarted. */
export function referenceCommand(ep) {
  const m = ep.meta, base = `uv run python scripts/run_episode.py --config configs/scenarios/${m.scenario?.name}.yaml --seed ${m.seed} --rounds ${ep.nRounds}`;
  if (ep.source === "live") return `${base} --policy known_theta`;
  return `${base} ${m.learner && m.learner.kind !== "known_theta" ? "--learner" : "--policy"} ${m.policy} --reference`;
}
