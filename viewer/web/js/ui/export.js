// PNG export of the map and of the charts, for the thesis: the image carries a caption with
// scenario, seed, policy, simulated time (relative and UTC), round, and the satellite legend.

import { INK, MONO, satColor } from "../theme.js";
import { fmtT } from "./timeline.js";

const BG = "#1F0318";

function caption(ep, t) {
  const m = ep.meta, d = ep.utc(t), r = ep.roundOf(t);
  return [
    `eosol · ${m.scenario?.name ?? "?"} · seed ${m.seed} · policy ${m.policy}`,
    `T+${fmtT(t)}${d ? ` · ${d.toISOString().replace("T", " ").slice(0, 19)} UTC` : ""}${r ? ` · round ${r}` : ""} · ${ep.source === "live" ? "live" : ep.name}`,
  ];
}

/** Draw caption lines and satellite legend in a band of height `h` starting at y0. */
function drawCaption(c, ep, t, W, y0, s) {
  c.fillStyle = BG; c.fillRect(0, y0, W, 64 * s);
  c.textBaseline = "top"; c.font = `${12 * s}px ${MONO}`;
  const [l1, l2] = caption(ep, t);
  c.fillStyle = INK.primary; c.fillText(l1, 12 * s, y0 + 8 * s);
  c.fillStyle = INK.secondary; c.fillText(l2, 12 * s, y0 + 26 * s);
  let x = 12 * s;
  ep.sats.forEach((sat, k) => {
    c.fillStyle = satColor(k); c.fillRect(x, y0 + 46 * s, 10 * s, 10 * s);
    c.fillStyle = INK.secondary; c.fillText(sat.name, x + 14 * s, y0 + 45 * s);
    x += (22 + sat.name.length * 8) * s;
  });
}

function download(canvas, name) {
  canvas.toBlob(b => {
    const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }, "image/png");
}

const slug = (ep, t, what) => `eosol_${ep.meta.scenario?.name ?? "run"}_s${ep.meta.seed}_t${Math.round(t)}_${what}.png`;

/** Map (2D or 3D) as shown, at device resolution, plus caption band. */
export function exportMap(view, ep, t) {
  const src = view.canvas, s = src.width / view.W;
  const out = document.createElement("canvas"); out.width = src.width; out.height = src.height + Math.round(64 * s);
  const c = out.getContext("2d");
  c.fillStyle = BG; c.fillRect(0, 0, out.width, out.height);
  if (view.glCanvas) c.drawImage(view.glCanvas, 0, 0);
  c.drawImage(src, 0, 0);
  drawCaption(c, ep, t, out.width, src.height, s);
  download(out, slug(ep, t, view.kind));
}

/** Charts side by side with their titles, plus caption band. */
export function exportCharts(charts, ep, t, what = "charts") {
  const plots = charts.plots; if (!plots.length) return;
  const cvs = plots.map(p => p.ctx.canvas), s = cvs[0].width / plots[0].width;
  const gap = 16 * s, title = 22 * s;
  const W = cvs.reduce((a, cv) => a + cv.width, 0) + gap * (cvs.length + 1), H = Math.max(...cvs.map(cv => cv.height)) + title + 64 * s + gap;
  const out = document.createElement("canvas"); out.width = Math.round(W); out.height = Math.round(H);
  const c = out.getContext("2d"); c.fillStyle = BG; c.fillRect(0, 0, out.width, out.height);
  let x = gap;
  cvs.forEach((cv, i) => {
    c.fillStyle = INK.secondary; c.font = `${12 * s}px ${MONO}`; c.textBaseline = "top";
    c.fillText(charts.root.querySelectorAll("figcaption")[i].textContent, x, gap / 2);
    c.drawImage(cv, x, title + gap / 2); x += cv.width + gap;
  });
  drawCaption(c, ep, t, out.width, out.height - 64 * s, s);
  download(out, slug(ep, t, what));
}
