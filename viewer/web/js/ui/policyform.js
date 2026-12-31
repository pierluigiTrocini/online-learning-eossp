// Choice of what decides the plans, in the scenario dialog: a demonstration policy, π*, or a learner with
// its window W, its ξ and an initial state saved by run_episode.py --save-state. It is read only when the
// episode is restarted. Pure functions first (tests/viewer/learning.test.mjs), then the form.

const DEMOS = [["greedy", "greedy (no learning)"], ["random", "random (no learning)"], ["known_theta", "π*: knows the true θ"]];

/** Learner of the form as the server wants it: the approved description, or the same kind with other
 *  parameters and a label that says so. Throws an Error with a message for the user. */
export function learnerOf(base, windowText, xiText) {
  const out = { ...base }, w = windowText.trim();
  if (w === "") out.window = null;
  else if (/^\d+$/.test(w) && +w >= 1) out.window = +w;
  else throw new Error("W must be a whole number of rounds, or empty for no window");
  if (base.kind === "ucb") {
    const xi = Number(xiText);
    if (xiText.trim() === "" || !(xi > 0)) throw new Error("ξ must be a number greater than 0");
    out.xi = xi;
  }
  if (out.window !== base.window || out.xi !== base.xi) out.label = `${base.kind}_custom`;
  return out;
}

/** Saved states that this learner can load: same algorithm and same parameters. */
export const statesFor = (states, learner) => states.filter(s => s.kind === learner.kind && s.window === learner.window && (learner.kind !== "ucb" || s.xi === learner.xi));

export class PolicyForm {
  constructor(root) {
    this.root = root; this.learners = []; this.states = [];
    root.innerHTML = `
      <label class="field">Policy <select id="sd-policy"></select></label>
      <label class="field" data-for="learner">W <input id="sd-window" type="text" inputmode="numeric" size="5" title="Window in rounds; empty = no window"></label>
      <label class="field" data-for="ucb">ξ <input id="sd-xi" type="text" inputmode="decimal" size="5" title="Width of the bonus"></label>
      <label class="field" data-for="learner">Start from <select id="sd-state"></select></label>
      <span class="muted small pf-note"></span>`;
    this.q = s => root.querySelector(s);
    this.q("#sd-policy").addEventListener("change", () => this._chosen());
    for (const id of ["#sd-window", "#sd-xi"]) this.q(id).addEventListener("input", () => this._states());
  }

  /** Fill the form with what the server offers and what it is running now. */
  set(learners, states, status) {
    this.states = states;
    const own = status?.learner && status.learner.kind !== "known_theta" && !learners.some(x => JSON.stringify(x) === JSON.stringify(status.learner)) ? [status.learner] : [];
    this.learners = [...learners.filter(x => x.kind === "ucb" || x.kind === "thompson"), ...own];
    const group = (label, items) => { const g = document.createElement("optgroup"); g.label = label; g.append(...items); return g; };
    this.q("#sd-policy").replaceChildren(
      group("Learners", this.learners.map((x, i) => new Option(x.label, `learner:${i}`))),
      group("Others", DEMOS.map(([v, l]) => new Option(l, v))),
    );
    const at = this.learners.findIndex(x => x.label === status?.policy);
    this.q("#sd-policy").value = status?.learner && at >= 0 ? `learner:${at}` : status?.policy ?? "greedy";
    this._chosen(status?.load_state);
  }

  get base() { const v = this.q("#sd-policy").value; return v.startsWith("learner:") ? this.learners[+v.slice(8)] : null; }

  _chosen(state = "") {
    const b = this.base;
    for (const el of this.root.querySelectorAll("[data-for]")) el.hidden = !b || (el.dataset.for === "ucb" && b.kind !== "ucb");
    if (b) { this.q("#sd-window").value = b.window ?? ""; this.q("#sd-xi").value = b.xi ?? ""; }
    this._states(state);
  }

  _states(chosen = this.q("#sd-state").value) {
    const note = this.q(".pf-note"); note.textContent = "";
    if (!this.base) { this.q("#sd-state").replaceChildren(); return; }
    let fit = [];
    try { fit = statesFor(this.states, learnerOf(this.base, this.q("#sd-window").value, this.q("#sd-xi").value)); } catch (e) { note.textContent = e.message; }
    this.q("#sd-state").replaceChildren(new Option("nothing", ""), ...fit.map(s => new Option(`${s.name} (${s.scenario}, seed ${s.seed}, ${s.rounds} rounds)`, s.name)));
    this.q("#sd-state").value = fit.some(s => s.name === chosen) ? chosen : "";
    const others = this.states.length - fit.length;
    if (!note.textContent && others) note.textContent = `${others} saved ${others === 1 ? "state belongs" : "states belong"} to other learners`;
  }

  /** What to send to the server. Throws an Error with a message for the user. */
  value() {
    const b = this.base; if (!b) return { policy: this.q("#sd-policy").value };
    const state = this.q("#sd-state").value;
    return { policy: learnerOf(b, this.q("#sd-window").value, this.q("#sd-xi").value), ...(state ? { load_state: state } : {}) };
  }
}
