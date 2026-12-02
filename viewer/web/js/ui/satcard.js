// Card of the followed satellite (as in the reference viewer): next to the satellite, draggable by
// its header (it then keeps that offset), double-click on the header to dock it back, × to hide.

import { REASON_TEXT } from "../data/derive.js";
import { satColor } from "../theme.js";

const ACTION = { charge: "Charge", downlink: "Downlink" };

export class SatCard {
  constructor(stage, onClose) {
    this.stage = stage; this.offset = null;
    const el = this.el = document.createElement("div");
    el.className = "satcard"; el.hidden = true; el.setAttribute("role", "region"); el.setAttribute("aria-label", "Selected satellite");
    el.innerHTML = `
      <div class="sc-head"><span class="sw"></span><b class="sc-name"></b><button class="sc-close" title="Hide card" aria-label="Hide card">×</button></div>
      <div class="sc-act"><span class="badge"></span><span class="sc-tgt"></span></div>
      <div class="sc-res small"></div>
      <dl class="sc-dl"></dl>
      <div class="sc-bar"><span>Storage</span><span class="sc-sto"></span></div><div class="meter"><i class="sto"></i></div>
      <div class="sc-bar"><span>Battery</span><span class="sc-bat"></span></div><div class="meter"><i class="bat"></i></div>`;
    stage.append(el);
    el.querySelector(".sc-close").addEventListener("click", onClose);
    this._drag(el.querySelector(".sc-head"));
  }

  _drag(head) {
    let d = null;
    head.addEventListener("pointerdown", e => {
      if (e.target.closest("button")) return;
      head.setPointerCapture(e.pointerId); d = { x: e.clientX, y: e.clientY, left: this.el.offsetLeft, top: this.el.offsetTop };
    });
    head.addEventListener("pointermove", e => {
      if (!d || !this.anchor) return;
      this.offset = { x: d.left + e.clientX - d.x - this.anchor.x, y: d.top + e.clientY - d.y - this.anchor.y };
      this.place();
    });
    head.addEventListener("pointerup", () => { d = null; });
    head.addEventListener("dblclick", () => { this.offset = null; this.place(); });
  }

  hide() { this.el.hidden = true; }

  /** Fill and position the card for satellite k. `anchor` = {x, y} of the satellite in stage px. */
  show(ep, k, t, state, act, anchor) {
    if (!anchor || !state) { this.hide(); return; }
    const q = s => this.el.querySelector(s), sat = ep.sats[k];
    this.el.hidden = false; this.anchor = anchor;
    q(".sw").style.background = satColor(k); q(".sc-name").textContent = sat.name;
    const badge = q(".badge");
    let label = "Idle", target = "";
    if (act.pointing) { label = "Image"; target = `→ ${act.pointing}`; }
    else if (act.downlink) { label = "Downlink"; target = `→ ${act.downlink.station}`; }
    else if (act.action) { label = ACTION[act.action] || (act.action.startsWith("image") ? "Image" : act.action); }
    badge.textContent = label; badge.dataset.kind = label.toLowerCase();
    q(".sc-tgt").textContent = target;
    const r = act.result;
    q(".sc-res").textContent = !r ? "" : r.result === "done" ? `✔ acquired ${r.target}` : r.result === "missed" ? `✖ missed ${r.target}: ${REASON_TEXT[r.reason] || r.reason}` : "";
    q(".sc-res").dataset.kind = r ? r.result : "";
    const rows = [
      ["Round t", ep.roundOf(t) ?? "–"],
      ["Images (to t)", act.imaged],
      ["Eclipse", state.eclipse ? "yes" : "no"],
      ["Station", act.stationInView ?? "none in view"],
      ["Position", `${state.lat.toFixed(2)}°, ${state.lon.toFixed(2)}°`],
      ["Orbit", `${((sat.a_m - (ep.meta.earth_radius_m ?? 6378136.6)) / 1000).toFixed(0)} km · i ${sat.i_deg.toFixed(1)}°`],
    ];
    q(".sc-dl").replaceChildren(...rows.flatMap(([a, b]) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = a; dd.textContent = String(b); return [dt, dd]; }));
    q(".sc-sto").textContent = `${(state.storage * 100).toFixed(0)} %`; q("i.sto").style.width = `${state.storage * 100}%`;
    q(".sc-bat").textContent = `${(state.battery * 100).toFixed(0)} %`; q("i.bat").style.width = `${state.battery * 100}%`;
    this.place();
  }

  place() {
    const a = this.anchor; if (!a || this.el.hidden) return;
    const W = this.stage.clientWidth, H = this.stage.clientHeight, w = this.el.offsetWidth, h = this.el.offsetHeight;
    let x, y;
    if (this.offset) { x = a.x + this.offset.x; y = a.y + this.offset.y; }
    else { x = a.x + 64; if (x + w > W - 8) x = a.x - 24 - w; y = a.y - h / 2; }   // clear of the name label
    this.el.style.left = `${Math.max(8, Math.min(W - w - 8, x))}px`;
    this.el.style.top = `${Math.max(8, Math.min(H - h - 8, y))}px`;
  }
}
