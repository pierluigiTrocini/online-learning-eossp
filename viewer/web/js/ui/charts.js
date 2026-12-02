// Time-series charts (uPlot, vendor/uplot): battery and storage of every satellite over the
// episode, one measure per chart (never two y-scales). Round boundaries as vertical rules,
// eclipses of the selected satellite as shaded bands, current time as an accent line.
// Hover shows the values at that instant (uPlot legend); click = go to that instant.

import { bisectRight } from "../data/store.js";
import { BASE, INK, MONO, rgba, satColor } from "../theme.js";
import { fmtT } from "./timeline.js";

const uPlot = window.uPlot;
const LEGEND_H = 26;   // [px] uPlot legend row below each plot

const MEASURES = [
  { key: "battery", title: "Battery (charge fraction, %)" },
  { key: "storage", title: "Storage used (%)" },
];

export class Charts {
  constructor(root, onSeek) {
    this.root = root; this.onSeek = onSeek; this.ep = null; this.key = ""; this.t = 0; this.sel = -1; this.plots = [];
    root.innerHTML = `<div class="charts-grid">${MEASURES.map(m => `<figure class="chart" data-key="${m.key}"><figcaption>${m.title}</figcaption><div class="plot"></div></figure>`).join("")}</div>
      <div class="charts-tools"><p class="muted small charts-note">Shaded: eclipse of the selected satellite · vertical rules: round boundaries · click a chart to go to that instant.</p>
      <button class="export-charts" title="Export the charts as PNG (with caption)">Export PNG</button></div>`;
    new ResizeObserver(() => this.resize()).observe(root);
  }

  setEpisode(ep) { this.ep = ep; this.key = ""; }

  /** Data as uPlot columns: x = common sample times, one column per satellite (step values, %). */
  _data(key) {
    const ep = this.ep, base = ep.tracks.reduce((a, tr) => (tr.t.length > a.t.length ? tr : a), ep.tracks[0]);
    const xs = base.t.slice();
    const cols = ep.tracks.map(tr => xs.map(x => { const i = bisectRight(tr.t, x); return i < 0 ? null : tr[key][i] * 100; }));
    return [xs, ...cols];
  }

  _build() {
    const ep = this.ep;
    this.plots.forEach(p => p.destroy()); this.plots = [];
    if (!ep || !ep.tracks.length || !uPlot) return;
    const self = this;
    for (const m of MEASURES) {
      const host = this.root.querySelector(`.chart[data-key=${m.key}] .plot`);
      const axis = { stroke: INK.muted, grid: { stroke: "rgba(255,252,249,0.07)", width: 1 }, ticks: { stroke: "rgba(255,252,249,0.15)", width: 1 }, font: `11px ${MONO}` };
      const opts = {
        width: Math.max(200, host.clientWidth), height: Math.max(80, host.clientHeight - LEGEND_H),
        legend: { live: true },
        cursor: { drag: { x: false, y: false }, points: { size: 6 } },
        scales: { x: { time: false }, y: { range: [0, 100] } },
        axes: [
          { ...axis, values: (u, vals) => vals.map(v => `T+${fmtT(v).slice(0, 5)}`) },
          { ...axis, size: 42, values: (u, vals) => vals.map(v => `${v}`) },
        ],
        series: [
          { label: "T+", value: (u, v) => (v == null ? "–" : fmtT(v)) },
          ...ep.sats.map((s, k) => ({ label: s.name, stroke: satColor(k), width: 1.5, points: { show: false }, value: (u, v) => (v == null ? "–" : `${v.toFixed(0)} %`) })),
        ],
        hooks: {
          drawClear: [u => self._drawBands(u)],
          draw: [u => self._drawCursor(u)],
        },
      };
      const plot = new uPlot(opts, this._data(m.key), host);
      plot.over.addEventListener("click", e => {          // position from the event itself, not uPlot's cursor
        const left = e.clientX - plot.over.getBoundingClientRect().left;
        if (left >= 0) this.onSeek(plot.posToVal(left, "x"));
      });
      this.plots.push(plot);
    }
    this._emphasize();
  }

  /** Eclipse bands of the selected satellite and round boundaries, under the series. */
  _drawBands(u) {
    const ep = this.ep, c = u.ctx, { left, top, width, height } = u.bbox;
    c.save(); c.beginPath(); c.rect(left, top, width, height); c.clip();
    const k = this.sel;
    if (k >= 0) {
      const tr = ep.tracks[k]; c.fillStyle = "rgba(255,252,249,0.12)";
      let start = null;
      for (let i = 0; i <= tr.t.length; i++) {
        const on = i < tr.t.length && tr.eclipse[i];
        if (on && start === null) start = tr.t[i];
        if (!on && start !== null) {
          const x0 = u.valToPos(start, "x", true), x1 = u.valToPos(tr.t[Math.min(i, tr.t.length - 1)], "x", true);
          c.fillRect(x0, top, Math.max(1, x1 - x0), height); start = null;
        }
      }
    }
    if (ep.period) {
      c.fillStyle = "rgba(255,252,249,0.22)";
      for (let t = ep.period; t < ep.duration; t += ep.period) c.fillRect(Math.round(u.valToPos(t, "x", true)), top, 1, height);
    }
    c.restore();
  }

  _drawCursor(u) {
    const { top, height } = u.bbox, x = Math.round(u.valToPos(this.t, "x", true));
    u.ctx.fillStyle = BASE.accent; u.ctx.fillRect(x - 1, top, 2, height);
  }

  /** Selected satellite drawn thicker; the others stay visible (colour follows the entity). */
  _emphasize() {
    for (const p of this.plots) p.series.forEach((s, i) => { if (i > 0) s.width = this.sel === i - 1 ? 2.5 : 1.5; });
  }

  resize() {
    for (const p of this.plots) {
      const host = p.root.parentElement; if (!host) continue;
      p.setSize({ width: Math.max(200, host.clientWidth), height: Math.max(80, host.clientHeight - LEGEND_H) });
    }
  }

  /** Called every frame; cheap unless data or selection changed. */
  update(t, sel, visible) {
    if (!this.ep || !visible) { this.t = t; this.sel = sel; return; }
    if (this.key !== `${this.ep.version}`) {           // new data: rebuild, or refresh at most twice a second (live)
      const now = performance.now();
      if (!this.plots.length || this.builtFor !== this.ep) { this.builtFor = this.ep; this.key = `${this.ep.version}`; this.sel = sel; this.t = t; this.lastData = now; this._build(); return; }
      if (now - (this.lastData || 0) > 500) {
        this.key = `${this.ep.version}`; this.lastData = now;
        MEASURES.forEach((m, i) => this.plots[i].setData(this._data(m.key)));
      }
    }
    const selChanged = sel !== this.sel;
    if (!selChanged && Math.abs(t - this.t) < 1e-6) return;
    this.t = t; this.sel = sel;
    if (selChanged) this._emphasize();
    for (const p of this.plots) p.redraw(selChanged, false);
  }
}
