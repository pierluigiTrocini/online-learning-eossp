// Timeline: play/pause, time slider with round and acquisition marks, replay speed, clock.

import { BASE, INK } from "../theme.js";

export const fmtT = s => {
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}`;
};
const fmtUTC = d => d.toISOString().replace("T", " ").slice(0, 19) + " UTC";

export class Timeline {
  constructor(root, { onSeek, onPlay }) {
    this.el = {
      play: root.querySelector("#tl-play"), range: root.querySelector("#tl-range"), marks: root.querySelector("#tl-marks"),
      speed: root.querySelector("#tl-speed"), clock: root.querySelector("#tl-clock"), utc: root.querySelector("#tl-utc"),
      round: root.querySelector("#tl-round"),
    };
    this.onSeek = onSeek; this.onPlay = onPlay; this.ep = null; this.marksKey = "";
    this.el.range.addEventListener("input", () => this.onSeek(+this.el.range.value));
    this.el.play.addEventListener("click", () => this.onPlay());
    new ResizeObserver(() => { this.marksKey = ""; this.drawMarks(); }).observe(this.el.marks);
  }

  get speed() { return +this.el.speed.value; }

  setEpisode(ep) { this.ep = ep; this.marksKey = ""; }

  update(t, playing) {
    const ep = this.ep; if (!ep) return;
    const dur = ep.duration;
    this.el.range.max = String(dur); this.el.range.step = "1"; this.el.range.value = String(t);
    this.el.play.textContent = playing ? "Pause" : "Play";
    this.el.play.setAttribute("aria-pressed", String(playing));
    this.el.clock.textContent = `T+${fmtT(t)} / ${fmtT(dur)}`;
    const d = ep.utc(t); this.el.utc.textContent = d ? fmtUTC(d) : "";
    const r = ep.roundOf(t), T = ep.nRounds ?? (ep.period ? Math.ceil(dur / ep.period - 1e-6) : null);
    this.el.round.textContent = r ? `round ${Math.min(r, T)} / ${T}` : "";
    this.drawMarks();
  }

  /** Round boundaries (tall ticks) and acquisitions (short ticks), redrawn only when data changes. */
  drawMarks() {
    const ep = this.ep, cv = this.el.marks; if (!ep) return;
    const key = `${ep.version}|${ep.duration}|${cv.clientWidth}`; if (key === this.marksKey) return; this.marksKey = key;
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    const x = t => (t / ep.duration) * W;
    if (ep.period) {
      c.fillStyle = INK.muted;
      for (let k = 1, t = ep.period; t < ep.duration && k < (ep.nRounds ?? Infinity); k++, t += ep.period) c.fillRect(Math.round(x(t)), 0, 1, H);
    }
    c.fillStyle = BASE.accent;
    for (const a of ep.acquisitions) c.fillRect(Math.round(x(a.t)), H - 4, 1, 4);
  }
}
