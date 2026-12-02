// eosol viewer — entry point: replay of episode logs served under /runs/ (step 4 of plan 02).
// State lives in `S`; the canvas is redrawn only when something changed (`dirty`).

import { listRuns, loadRun } from "./data/replay.js";
import { background, graticule } from "./layers/base.js";
import { satellites, stations, targets, tracks } from "./layers/scene.js";
import { satColor } from "./theme.js";
import { Timeline, fmtT } from "./ui/timeline.js";
import { Map2D } from "./views/map2d.js";

const $ = id => document.getElementById(id);
const S = { ep: null, t: 0, playing: false, sel: -1, opts: { tracks: true, targets: true } };
const assets = { coast: null };
let dirty = true;
const touch = () => { dirty = true; };

const view = new Map2D($("map"), {
  onPick: k => { S.sel = k === S.sel ? -1 : k; touch(); },
  onChange: what => { if (what === "pointer") showCoord(); else touch(); },
});
new ResizeObserver(() => { view.resize(); touch(); }).observe($("stage"));

const timeline = new Timeline(document.querySelector(".timeline"), {
  onSeek: t => { S.t = t; setPlaying(false); touch(); },
  onPlay: () => { if (!S.playing && S.ep && S.t >= S.ep.duration - 1) S.t = 0; setPlaying(!S.playing); },
});

function setPlaying(p) { S.playing = p; touch(); }

function showCoord() {
  const q = view.pointer;
  $("coord").textContent = q ? `${q.lat.toFixed(2)}°, ${q.lon.toFixed(2)}°` : "";
}

// ---------------------------------------------------------------- side panel
function fillEpisode(ep) {
  const m = ep.meta, sc = m.scenario || {};
  const rows = [
    ["Scenario", sc.name ?? "–"], ["Seed", m.seed], ["Policy", m.policy],
    ["Satellites", ep.sats.length], ["Targets", ep.targets.length],
    ["Round Π", ep.period ? `${(ep.period / 60).toFixed(1)} min` : "–"],
    ["Rounds T", sc.horizon?.n_rounds ?? "–"],
    ["Acquired", `${ep.firstAcq.size} unique / ${ep.acquisitions.length}`],
    ["Log schema", `v${ep.schema}`],
  ];
  $("episode").replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = String(v); return [dt, dd];
  }));
  const li = (sw, text) => { const e = document.createElement("li"); e.innerHTML = `${sw}<span></span>`; e.lastChild.textContent = text; return e; };
  $("legend").replaceChildren(
    ...ep.sats.map((s, k) => li(`<span class="sw" style="background:${satColor(k)}"></span>`, s.name)),
    li('<span class="sw hollow"></span>', "target, not yet acquired (size ∝ priority ρ)"),
    li('<span class="sw filled"></span>', "target acquired"),
    li('<span class="sw tri"></span>', "ground station"),
    li('<span class="sw" style="border-top:2px solid #d9cfc9;height:0"></span>', "track: last round Π (solid), next Π/2 (dashed)"),
  );
}

// ---------------------------------------------------------------- loading
async function openRun(name) {
  $("msg").hidden = true; $("status").textContent = `loading ${name}…`;
  try {
    const ep = await loadRun(name);
    S.ep = ep; S.t = Math.min(S.t, ep.duration); S.sel = -1; setPlaying(false);
    timeline.setEpisode(ep); fillEpisode(ep);
    $("status").textContent = "";
    writeHash();
  } catch (e) {
    $("msg").hidden = false; $("msg").textContent = String(e.message || e); $("status").textContent = "";
  }
  touch();
}

function readHash() { return Object.fromEntries(new URLSearchParams(location.hash.slice(1))); }
function writeHash() {
  if (!S.ep) return;
  const h = new URLSearchParams({ run: S.ep.name, t: String(Math.round(S.t)) });
  history.replaceState(null, "", "#" + h.toString());
}

async function boot() {
  fetch("static/coast.json").then(r => (r.ok ? r.json() : null)).then(j => {
    assets.coast = j; $("basemap-note").hidden = !!j; touch();
  }).catch(() => { $("basemap-note").hidden = false; });

  let runs = [];
  try { runs = await listRuns(); } catch (e) { /* no /runs/ listing */ }
  if (!runs.length) {
    $("msg").hidden = false;
    $("msg").textContent = "No episode logs in runs/. Generate one with: uv run python scripts/run_episode.py --config configs/scenarios/walker_4sat.yaml";
    return;
  }
  $("run").replaceChildren(...runs.map(r => new Option(r.name, r.name)));
  const want = readHash();
  if (want.t) S.t = +want.t || 0;
  const first = runs.some(r => r.name === want.run) ? want.run : runs[0].name;
  $("run").value = first;
  await openRun(first);
}

// ---------------------------------------------------------------- controls
$("run").addEventListener("change", e => { S.t = 0; openRun(e.target.value); });
$("ly-tracks").addEventListener("change", e => { S.opts.tracks = e.target.checked; touch(); });
$("ly-targets").addEventListener("change", e => { S.opts.targets = e.target.checked; touch(); });
$("zoom-in").addEventListener("click", () => { view.zoomAt(1.5, view.W / 2, view.H / 2); touch(); });
$("zoom-out").addEventListener("click", () => { view.zoomAt(1 / 1.5, view.W / 2, view.H / 2); touch(); });
$("zoom-reset").addEventListener("click", () => { view.reset(); touch(); });
addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) && e.target.type !== "range") return;
  if (!S.ep) return;
  const step = e.shiftKey ? (S.ep.period || 600) : (S.ep.meta.state_dt_s || 30);
  if (e.code === "Space") { e.preventDefault(); $("tl-play").click(); }
  else if (e.code === "ArrowRight") { e.preventDefault(); S.t = Math.min(S.ep.duration, S.t + step); setPlaying(false); }
  else if (e.code === "ArrowLeft") { e.preventDefault(); S.t = Math.max(0, S.t - step); setPlaying(false); }
});

// ---------------------------------------------------------------- render loop
const LAYERS = [background, graticule, tracks, targets, stations, satellites];
let last = performance.now(), lastHash = 0;
function frame(now) {
  const dt = (now - last) / 1000; last = now;
  if (S.playing && S.ep) {
    S.t += dt * timeline.speed;
    if (S.t >= S.ep.duration) { S.t = S.ep.duration; S.playing = false; }
    dirty = true;
  }
  if (dirty && S.ep) {
    dirty = false;
    view.draw(LAYERS, { ep: S.ep, t: S.t, opts: S.opts, sel: S.sel, assets });
    timeline.update(S.t, S.playing);
    if (now - lastHash > 500) { writeHash(); lastHash = now; }
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
boot();

// exposed for debugging in the browser console only
window.eosol = { S, view, fmtT };
