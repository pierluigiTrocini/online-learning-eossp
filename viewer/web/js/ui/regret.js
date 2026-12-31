// "Regret" tab: regret per round and trajectory regret, by orbit, up to the current instant.
// The two curves differ in colour and in dash. Vertical rules: sudden changes of θ; bands: rounds of
// the emergency channel, which do not count. Click = go to that round.

import { referenceCommand, regretSeries, shownRound } from "../data/learning.js";
import { BASE, INK, MONO, SERIES } from "../theme.js";

const uPlot = window.uPlot;
const LEGEND_H = 26;

export class RegretPanel {
  constructor(root, onRound) {
    this.root = root; this.onRound = onRound; this.ep = null; this.key = ""; this.cumulative = true; this.plots = [];
    root.innerHTML = `
      <div class="rg-head"><div class="seg" role="group" aria-label="Regret shown">
          <button class="rg-cum on" aria-pressed="true">Cumulative</button><button class="rg-one" aria-pressed="false">Per orbit</button></div>
        <span class="rg-now"></span><button class="export-regret" title="Export the chart as PNG (with caption)">Export PNG</button></div>
      <p class="rg-note" hidden></p>
      <figure class="chart"><figcaption></figcaption><div class="plot"></div></figure>
      <p class="muted small charts-note">Dotted rules: sudden changes of θ · bands: rounds imposed by the emergency channel, not counted · click to go to a round.</p>`;
    this.q = s => root.querySelector(s);
    for (const [cls, on] of [["rg-cum", true], ["rg-one", false]]) this.q(`.${cls}`).addEventListener("click", () => {
      this.cumulative = on; this.key = "";
      for (const [c, v] of [["rg-cum", true], ["rg-one", false]]) { this.q(`.${c}`).classList.toggle("on", v === on); this.q(`.${c}`).setAttribute("aria-pressed", String(v === on)); }
      this.update(this.t, true);
    });
    new ResizeObserver(() => this.resize()).observe(root);
  }

  setEpisode(ep) { this.ep = ep; this.key = ""; this.plots.forEach(p => p.destroy()); this.plots = []; }

  _size() { const host = this.q(".plot"); return { width: Math.max(200, host.clientWidth), height: Math.max(80, host.clientHeight - LEGEND_H) }; }
  resize() { for (const p of this.plots) p.setSize(this._size()); }

  _build() {
    const axis = { stroke: INK.muted, grid: { stroke: "rgba(255,252,249,0.07)", width: 1 }, ticks: { stroke: "rgba(255,252,249,0.15)", width: 1 }, font: `11px ${MONO}` };
    const value = (u, v) => (v == null ? "–" : v.toFixed(2));
    const plot = new uPlot({
      ...this._size(),
      cursor: { drag: { x: false, y: false }, points: { size: 6 } },
      scales: { x: { time: false, range: () => [0.5, (this.ep.nRounds ?? 1) + 0.5] }, y: { range: (u, lo, hi) => { const a = Math.min(0, lo ?? 0), b = Math.max(0, hi ?? 0), pad = Math.max(0.05, (b - a) * 0.08); return [a - pad, b + pad]; } } },
      axes: [{ ...axis, size: 28, incrs: [1, 2, 5, 10, 20, 50] }, { ...axis, size: 48 }],
      series: [
        { label: "round" },
        { label: "per round", stroke: SERIES.perRound, width: 2, points: { show: true, size: 4, fill: SERIES.perRound }, value },
        { label: "trajectory", stroke: SERIES.trajectory, width: 2, dash: [7, 4], points: { show: false }, value },
      ],
      hooks: { drawClear: [u => this._under(u)], draw: [u => this._over(u)] },
    }, this._columns(), this.q(".plot"));
    plot.over.addEventListener("click", e => {
      const left = e.clientX - plot.over.getBoundingClientRect().left;
      this.onRound(Math.max(1, Math.round(plot.posToVal(left, "x"))));
    });
    this.plots = [plot];
  }

  _columns() { const d = this.data; return [d.t, d.perRound, d.trajectory]; }

  /** Emergency bands, changes of θ and the zero line, under the curves. */
  _under(u) {
    const c = u.ctx, { left, top, width, height } = u.bbox, x = r => u.valToPos(r, "x", true);
    c.save(); c.beginPath(); c.rect(left, top, width, height); c.clip();
    c.fillStyle = "rgba(255,252,249,0.12)";
    for (const r of this.data.emergencies) c.fillRect(x(r - 0.5), top, x(r + 0.5) - x(r - 0.5), height);
    c.strokeStyle = INK.secondary; c.lineWidth = 1.5; c.setLineDash([2, 4]);
    c.font = `${11 * (window.devicePixelRatio || 1)}px ${MONO}`; c.fillStyle = INK.secondary; c.textBaseline = "top";
    for (const r of this.data.changes) { const v = x(r - 0.5); c.beginPath(); c.moveTo(v, top); c.lineTo(v, top + height); c.stroke(); c.fillText("θ changes", v + 5, top + 3); }
    c.setLineDash([]); const zero = Math.round(u.valToPos(0, "y", true));
    c.strokeStyle = "rgba(255,252,249,0.55)"; c.lineWidth = 1; c.beginPath(); c.moveTo(left, zero + 0.5); c.lineTo(left + width, zero + 0.5); c.stroke();
    c.restore();
  }

  _over(u) { const x = Math.round(u.valToPos(this.round, "x", true)); u.ctx.fillStyle = BASE.accent; u.ctx.fillRect(x - 1, u.bbox.top, 2, u.bbox.height); }

  /** Called every frame; cheap unless the round or the data changed. */
  update(t, visible) {
    this.t = t; const ep = this.ep; if (!ep || !visible) return;
    const round = shownRound(ep, t), key = `${round}|${ep.learning.regret.size}|${ep.theta.size}`;
    if (key === this.key) return;
    this.key = key; this.round = round;
    const d = this.data = regretSeries(ep, round, this.cumulative), none = !ep.learning.regret.size;
    const note = this.q(".rg-note"), last = a => a[a.length - 1];
    this.q("figure").hidden = none;
    this.q("figcaption").textContent = `${this.cumulative ? "Cumulated regret" : "Regret of each orbit"}: per round (solid), trajectory (dashed)`;
    this.q(".rg-now").textContent = none ? "" : `Round ${last(d.t)}: per round ${last(d.perRound).toFixed(2)}${d.reference ? `, trajectory ${last(d.trajectory).toFixed(2)}` : ""}`;
    note.hidden = !none && d.reference !== false;
    if (none) note.textContent = "This log has no regret: it needs joint plans, ground reward and log schema 8.";
    else if (d.reference === false) {
      const code = document.createElement("code"); code.textContent = referenceCommand(ep);
      note.replaceChildren(document.createTextNode("No trajectory regret: π* has not run on this episode. Compute it with "), code,
        document.createTextNode(ep.source === "live" ? " where the server runs, then restart the episode." : ", then open the log again."));
    }
    if (none) return;
    if (!this.plots.length) this._build(); else this.plots[0].setData(this._columns());
  }
}
