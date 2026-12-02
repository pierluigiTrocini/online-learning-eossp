// Event log up to the time cursor: filters by kind and satellite, text search, and
// click on an event = the whole view returns to that instant (time, selected satellite).

import { buildEvents } from "../data/derive.js";
import { satColor } from "../theme.js";
import { fmtT } from "./timeline.js";

const KINDS = [
  ["all", "All events"], ["image", "Tasks: image"], ["acquired", "Acquired"], ["missed", "Missed"],
  ["downlink", "Downlink"], ["contact", "Station contacts"], ["charge", "Charge / other"],
];
const MAX_ROWS = 400;

export class EventLog {
  constructor(root, onSeek) {
    this.root = root; this.onSeek = onSeek; this.ep = null; this.events = []; this.key = ""; this.lastRender = 0;
    root.innerHTML = `
      <div class="log-head">
        <h2>Event log</h2>
        <select class="lg-kind" aria-label="Event kind">${KINDS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select>
        <select class="lg-sat" aria-label="Satellite"></select>
        <input class="lg-q" type="search" placeholder="search (e.g. c032, gs_a)" aria-label="Search events">
        <span class="lg-count muted small"></span>
        <button class="lg-toggle" aria-expanded="true" title="Collapse or expand the log">Hide</button>
      </div>
      <ol class="lg-list" aria-live="polite"></ol>`;
    this.q = s => root.querySelector(s);
    for (const s of [".lg-kind", ".lg-sat", ".lg-q"]) this.q(s).addEventListener("input", () => this.render(this.t, true));
    this.q(".lg-toggle").addEventListener("click", () => {
      const open = root.classList.toggle("collapsed") === false;
      this.q(".lg-toggle").textContent = open ? "Hide" : "Show"; this.q(".lg-toggle").setAttribute("aria-expanded", String(open));
      window.dispatchEvent(new Event("resize"));
    });
    this.q(".lg-list").addEventListener("click", e => {
      const li = e.target.closest("li[data-i]"); if (!li) return;
      this.onSeek(this.events[+li.dataset.i]);
    });
  }

  setEpisode(ep) {
    this.ep = ep; this.key = "";
    this.q(".lg-sat").replaceChildren(new Option("All satellites", "all"), ...ep.sats.map(s => new Option(s.name, s.name)));
  }

  /** Re-render at most 4 times per second unless forced. */
  render(t, force = false) {
    this.t = t; const ep = this.ep; if (!ep) return;
    const now = performance.now(); if (!force && now - this.lastRender < 250) return; this.lastRender = now;
    if (this.key !== `${ep.version}`) { this.events = buildEvents(ep); this.key = `${ep.version}`; }
    const kind = this.q(".lg-kind").value, sat = this.q(".lg-sat").value, text = this.q(".lg-q").value.trim().toLowerCase();
    const shown = [];
    let total = 0;
    for (let i = this.events.length - 1; i >= 0; i--) {             // newest first
      const e = this.events[i];
      if (e.t > t) continue;
      if (kind !== "all" && e.kind !== kind) continue;
      if (sat !== "all" && e.sat !== sat) continue;
      if (text && !(e.text.toLowerCase().includes(text) || (e.sat || "").toLowerCase().includes(text))) continue;
      total++; if (shown.length < MAX_ROWS) shown.push(i);
    }
    this.q(".lg-count").textContent = `${total} events up to T+${fmtT(t)}${total > shown.length ? ` · latest ${shown.length}` : ""}`;
    const list = this.q(".lg-list");
    if (!shown.length) { list.innerHTML = `<li class="empty muted">No events up to this instant.</li>`; return; }
    const frag = document.createDocumentFragment();
    for (const i of shown) {
      const e = this.events[i], li = document.createElement("li");
      li.dataset.i = String(i); li.tabIndex = 0; li.title = "Go to this instant";
      const tm = document.createElement("time"); tm.textContent = fmtT(e.t);
      const sn = document.createElement("span"); sn.className = "sn"; sn.textContent = e.sat ?? "ground";
      if (e.k >= 0) sn.style.borderLeftColor = satColor(e.k);
      const kd = document.createElement("span"); kd.className = `kind ${e.kind}`; kd.textContent = e.kind;
      const tx = document.createElement("span"); tx.textContent = e.text;
      li.append(tm, sn, kd, tx); frag.append(li);
    }
    list.replaceChildren(frag);
  }
}

export function bindLogKeyboard(root, onSeek, getEvents) {
  root.addEventListener("keydown", e => {
    if (e.key !== "Enter") return;
    const li = e.target.closest("li[data-i]"); if (li) onSeek(getEvents()[+li.dataset.i]);
  });
}
