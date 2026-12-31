// List of the tasks planned in the round, with the reason of each choice: a bar split into
// weight × estimate (solid) and weight × bonus (hatched), the numbers in text and the label
// "exploration" (the task is not in the plan that the oracle makes without the bonus).

import { choicesOf, shownRound } from "../data/learning.js";
import { satColor } from "../theme.js";

const f3 = x => x.toFixed(3).replace("-", "−");

export class ChoiceList {
  /** @param {HTMLElement} root; @param {(cell) => void} onCell */
  constructor(root, onCell) {
    this.root = root; this.onCell = onCell; this.ep = null; this.key = "";
    root.innerHTML = `
      <div class="ch-head"><span class="ch-title"></span>
        <select class="ch-sat" aria-label="Satellite of the planned tasks"></select></div>
      <p class="ch-legend muted small"><span class="ch-key est"></span>weight × estimate <span class="ch-key bon"></span>weight × bonus <span class="ch-key neg"></span>removed by a negative bonus</p>
      <ol class="ch-list"></ol>`;
    this.q = s => root.querySelector(s);
    this.q(".ch-sat").addEventListener("change", () => { this.key = ""; this.update(this.t, this.cell); });
    const pick = e => { const li = e.target.closest("li[data-cell]"); if (li) this.onCell(+li.dataset.cell); };
    this.q(".ch-list").addEventListener("click", pick);
    this.q(".ch-list").addEventListener("keydown", e => { if (e.key === "Enter") pick(e); });
  }

  setEpisode(ep) {
    this.ep = ep; this.key = "";
    this.q(".ch-sat").replaceChildren(new Option("All satellites", ""), ...ep.sats.map(s => new Option(s.name, s.name)));
  }

  update(t, cell) {
    this.t = t; this.cell = cell;
    const ep = this.ep; if (!ep) return;
    const round = shownRound(ep, t), sat = this.q(".ch-sat").value, key = `${round}|${cell}|${sat}|${ep.learning.choices.get(round)?.length}`;
    if (key === this.key) return;
    const sameList = this.key.split("|").filter((_, i) => i !== 1).join() === key.split("|").filter((_, i) => i !== 1).join();
    this.key = key;
    if (sameList) { for (const li of this.q(".ch-list").children) li.classList.toggle("on", +li.dataset.cell === cell); return; }

    const { imposed, rows } = choicesOf(ep, round), shown = rows.filter(r => !sat || r.sat === sat), split = rows.some(r => r.estimated !== null);
    const explored = shown.filter(r => r.exploration).length;
    const absent = ep.source === "replay" && !ep.learning.regret.size;      // older log, or no ground reward
    this.q(".ch-title").textContent = absent ? "This log does not hold the reasons of the choices" : imposed ? `Round ${round}: plan imposed by the emergency channel` : `Round ${round}: ${shown.length} tasks planned${split ? `, ${explored} to explore` : ""}`;
    this.q(".ch-legend").hidden = !split; this.q(".ch-sat").hidden = absent;
    const widest = Math.max(1e-9, ...rows.map(r => Math.max(r.score, r.estimated ?? 0)));
    this.q(".ch-list").replaceChildren(...shown.map(r => this._row(r, widest)));
  }

  _row(r, widest) {
    const li = document.createElement("li"), pct = x => `${(100 * x / widest).toFixed(2)}%`;
    li.dataset.cell = String(r.cell); li.tabIndex = 0; li.classList.toggle("on", r.cell === this.cell);
    li.title = `${r.task}: weight ${f3(r.weight)}, cell ${r.cell}. Click to see what the learner knows about the cell.`;
    const part = (cls, from, to) => { const i = document.createElement("i"); i.className = cls; i.style.left = pct(from); i.style.width = pct(Math.max(0, to - from)); return i; };
    const span = (cls, text) => { const s = document.createElement("span"); s.className = cls; s.textContent = text; return s; };
    const name = span("ch-sn", r.sat); name.style.borderLeftColor = satColor(this.ep.satIndex.get(r.sat) ?? 99);
    const bar = document.createElement("span"); bar.className = "ch-bar"; bar.setAttribute("aria-hidden", "true");
    let text = f3(r.score);
    if (r.estimated === null) bar.append(part("est", 0, r.score));
    else {
      bar.append(part("est", 0, Math.min(r.estimated, r.score)));
      bar.append(r.bonus >= 0 ? part("bon", r.estimated, r.score) : part("neg", r.score, r.estimated));
      text = r.observed ? `${f3(r.estimated)} ${r.bonus < 0 ? "−" : "+"} ${f3(Math.abs(r.bonus))} = ${f3(r.score)}` : `never observed, ${f3(r.score)}`;
    }
    li.append(name, span("ch-tg", r.target), bar, span("ch-num", text), span("ch-tag", r.exploration ? "exploration" : ""));
    return li;
  }
}
