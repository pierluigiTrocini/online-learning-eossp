// "Learner" tab: what the learner knows about one cell, now and in the previous rounds, and why it
// chose the tasks of the round (ui/choices.js).
// Estimate as a solid line, true θ dashed (the learner never sees it), interval as a band.

import { cellHistory, intervalMeaning, percent, shownRound } from "../data/learning.js";
import { BASE, INK, MONO, SERIES, rgba } from "../theme.js";
import { ChoiceList } from "./choices.js";

const uPlot = window.uPlot;
const LEGEND_H = 26;

export class LearnerPanel {
  /** @param {HTMLElement} root; @param {{onCell(cell), onRound(round)}} h */
  constructor(root, h) {
    this.root = root; this.h = h; this.ep = null; this.key = ""; this.plot = null; this.last = 0;
    root.innerHTML = `<div class="ln-grid">
        <p class="ln-none muted" hidden></p>
        <section class="ln-cell" aria-label="Selected cell">
          <div class="ln-head"><label class="field">Cell <input class="ln-id" type="number" min="0" step="1" aria-label="Cell number"></label><span class="ln-hint muted small">or click the map</span></div>
          <dl class="ln-facts"></dl>
        </section>
        <figure class="chart ln-chart"><figcaption>θ of the cell by round: estimate (line), interval (band), true and hidden (dashed)</figcaption><div class="plot"></div></figure>
        <section class="ln-choices" aria-label="Planned tasks"></section>
      </div>`;
    this.q = s => root.querySelector(s);
    this.choices = new ChoiceList(this.q(".ln-choices"), k => this.h.onCell(k));
    this.q(".ln-id").addEventListener("change", e => {
      const v = e.target.value.trim(), k = Number(v);
      this.h.onCell(v !== "" && Number.isInteger(k) && k >= 0 && k < this.nCells ? k : -1);
    });
    new ResizeObserver(() => this.resize()).observe(root);
  }

  get nCells() { return this.ep?.theta.get(1)?.length ?? this.ep?.learning.cells.get(1)?.length ?? 0; }

  setEpisode(ep) { this.ep = ep; this.key = ""; this.choices.setEpisode(ep); if (this.plot) { this.plot.destroy(); this.plot = null; } }

  _size() { const host = this.q(".plot"); return { width: Math.max(200, host.clientWidth), height: Math.max(80, host.clientHeight - LEGEND_H) }; }
  resize() { if (this.plot) this.plot.setSize(this._size()); }

  _build() {
    const axis = { stroke: INK.muted, grid: { stroke: "rgba(255,252,249,0.07)", width: 1 }, ticks: { stroke: "rgba(255,252,249,0.15)", width: 1 }, font: `11px ${MONO}` };
    const pct = (u, v) => (v == null ? "–" : percent(v)), step = uPlot.paths.stepped({ align: 1 });   // a value holds until the next round
    const line = (label, stroke, more) => ({ label, stroke, width: 2, points: { show: false }, value: pct, ...more });
    this.plot = new uPlot({
      ...this._size(),
      cursor: { drag: { x: false, y: false }, points: { size: 6 } },
      scales: { x: { time: false, range: () => [0.5, (this.ep.nRounds ?? 1) + 0.5] }, y: { range: [-0.03, 1.03] } },
      axes: [{ ...axis, size: 28, incrs: [1, 2, 5, 10, 20, 50] }, { ...axis, size: 48, values: (u, v) => v.map(x => (x < 0 || x > 1 ? "" : percent(x))) }],
      series: [
        { label: "round" },
        line("high", "transparent", { paths: step }), line("low", "transparent", { paths: step }),
        line("estimate", SERIES.estimate, { points: { show: true, size: 4, fill: SERIES.estimate } }),
        line("true", INK.primary, { dash: [5, 4], width: 1.5, paths: step }),
      ],
      bands: [{ series: [1, 2], fill: rgba(SERIES.estimate, 0.25) }],
      hooks: { draw: [u => { const x = Math.round(u.valToPos(this.round, "x", true)); u.ctx.fillStyle = BASE.accent; u.ctx.fillRect(x - 1, u.bbox.top, 2, u.bbox.height); }] },
    }, this._data(), this.q(".plot"));
    this.plot.over.addEventListener("click", e => {
      const left = e.clientX - this.plot.over.getBoundingClientRect().left;
      this.h.onRound(Math.max(1, Math.round(this.plot.posToVal(left, "x"))));
    });
  }

  _data() { const h = cellHistory(this.ep, this.cell, this.round); return [h.t, h.high, h.low, h.estimate, h.truth]; }

  /** Called every frame; cheap unless the round, the cell or the data changed. */
  update(t, cell, visible) {
    const ep = this.ep; if (!ep || !visible) return;
    this.choices.update(t, cell);
    const round = shownRound(ep, t), key = `${round}|${cell}|${ep.learning.cells.size}|${ep.theta.size}`;
    if (key === this.key) return;
    this.key = key; this.round = round; this.cell = cell;
    const none = !ep.learning.hasEstimates;
    this.q(".ln-none").hidden = !none; this.q(".ln-cell").hidden = none; this.q(".ln-chart").hidden = none;
    if (none) { this.q(".ln-none").textContent = "The policy of this episode has no estimates to show. With a learner, such as ucb_window, this is where they are."; return; }
    const input = this.q(".ln-id"); input.max = String(this.nCells - 1);
    if (document.activeElement !== input) input.value = cell < 0 ? "" : String(cell);
    this.q(".ln-chart").classList.toggle("empty", cell < 0);
    this._facts(cell < 0 ? null : ep.learning.cells.get(round)?.[cell], ep.theta.get(round)?.[cell]);
    if (cell < 0) return;
    if (!this.plot) this._build(); else this.plot.setData(this._data());
  }

  _facts(r, truth) {
    const rows = !r ? [] : [
      ["Outcomes", `${r.n} in the window, ${r.s} clear`],
      ["Estimate", r.n > 0 ? percent(r.estimate) : r.estimate === null ? "none, never observed" : `${percent(r.estimate)}, only the prior`],
      ["Interval", r.low == null ? "not in this older log" : `${percent(r.low)} – ${percent(r.high)}`],
      ["", r.low == null ? "" : intervalMeaning(this.ep.meta.learner)],
      ["True θ", `${percent(truth ?? r.theta)}, hidden from the learner`],
    ];
    this.q(".ln-facts").replaceChildren(...rows.filter(([a, b]) => a || b).flatMap(([a, b]) => {
      const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = a; dd.textContent = b;
      if (!a) dd.className = "muted small"; return [dt, dd];
    }));
  }
}
