// eosol viewer — entry point: replay of episode logs served under /runs/ (plan 02, steps 4–5).
// State lives in `S`; the canvas is redrawn only when something changed (`dirty`).

import { listRuns, loadRun } from "./data/replay.js";
import { coverage, footprints, frameCache, labels, links } from "./layers/activity.js";
import { background, graticule } from "./layers/base.js";
import { satellites, stations, targets, tracks } from "./layers/scene.js";
import { satColor } from "./theme.js";
import { Charts } from "./ui/charts.js";
import { EventLog, bindLogKeyboard } from "./ui/log.js";
import { LayersPanel } from "./ui/layers.js";
import { SatCard } from "./ui/satcard.js";
import { Timeline, fmtT } from "./ui/timeline.js";
import { Globe3D } from "./views/globe3d.js";
import { Map2D } from "./views/map2d.js";

const $ = id => document.getElementById(id);
const S = { ep: null, t: 0, playing: false, sel: -1 };
const assets = { coast: null };
let dirty = true;
const touch = () => { dirty = true; };

const layers = new LayersPanel($("layers"), (opts, id) => {
  if (id === "follow" && opts.follow && S.sel < 0 && S.ep) S.sel = 0;   // following needs a satellite
  if (id === "follow" && opts.follow) card.offset = null;
  touch();
});
const opts = layers.opts;

const viewHandlers = {
  onPick: k => {
    if (k < 0) return;
    if (k === S.sel && opts.follow) layers.set("follow", false);    // second click: stop following
    else { S.sel = k; card.offset = null; layers.set("follow", true); }
    touch();
  },
  onChange: what => {
    if (what === "pointer") return showCoord();
    if (what === "pan" && opts.follow) layers.set("follow", false);   // dragging the map ends following; zoom keeps it
    touch();
  },
};
let view = new Map2D($("map"), viewHandlers);

/** Switch 2D <-> 3D keeping the point being looked at. Falls back to 2D without WebGL. */
function setView(kind) {
  if (kind === view.kind) return;
  const c = view.kind === "2d" ? { lon: ((view.cam.cx + 180) % 360 + 360) % 360 - 180, lat: view.cam.cy } : { lon: view.cam.lon, lat: view.cam.lat };
  let next = kind === "3d" ? new Globe3D($("map"), viewHandlers) : new Map2D($("map"), viewHandlers);
  if (kind === "3d" && !next.ok) {
    $("status").textContent = "WebGL is not available: staying in 2D";
    next = new Map2D($("map"), viewHandlers); kind = "2d";
  }
  next.centerOn(c.lon, c.lat);
  view = next;
  for (const k of ["2d", "3d"]) { const b = $(`view-${k}`); b.classList.toggle("on", k === kind); b.setAttribute("aria-pressed", String(k === kind)); }
  card.offset = null; touch(); writeHash();
}
$("view-2d").addEventListener("click", () => setView("2d"));
$("view-3d").addEventListener("click", () => setView("3d"));
new ResizeObserver(() => { view.resize(); touch(); }).observe($("stage"));

const card = new SatCard($("stage"), () => layers.set("card", false));

const timeline = new Timeline(document.querySelector(".timeline"), {
  onSeek: t => { S.t = t; setPlaying(false); touch(); },
  onPlay: () => { if (!S.playing && S.ep && S.t >= S.ep.duration - 1) S.t = 0; setPlaying(!S.playing); },
});

/** Clicking an event brings the whole view back to that instant (time, satellite, follow). */
function seekEvent(e) {
  if (!e) return;
  S.t = e.t; setPlaying(false);
  if (e.k >= 0) { S.sel = e.k; card.offset = null; layers.set("follow", true); }
  touch();
}
const log = new EventLog($("log"), seekEvent);
const charts = new Charts($("charts"), t => { S.t = Math.max(0, Math.min(S.ep.duration, t)); setPlaying(false); touch(); });

// bottom dock: tabs (event log | charts) and collapse
const dock = { pane: "log", open: true };
document.querySelectorAll(".dock-tabs [role=tab]").forEach(b => b.addEventListener("click", () => {
  dock.pane = b.dataset.pane;
  document.querySelectorAll(".dock-tabs [role=tab]").forEach(x => { const on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-selected", String(on)); });
  $("log").hidden = dock.pane !== "log"; $("charts").hidden = dock.pane !== "charts";
  if (!dock.open) toggleDock();
  charts.resize(); touch();
}));
function toggleDock() {
  dock.open = !dock.open;
  document.querySelector(".dock").classList.toggle("collapsed", !dock.open);
  $("dock-toggle").textContent = dock.open ? "Hide" : "Show"; $("dock-toggle").setAttribute("aria-expanded", String(dock.open));
  touch();
}
$("dock-toggle").addEventListener("click", toggleDock);
bindLogKeyboard($("log"), seekEvent, () => log.events);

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
    ["Acquired (episode)", `${ep.firstAcq.size} unique / ${ep.acquisitions.length}`],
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
    li('<span class="sw" style="border:1px solid #d9cfc9;border-radius:50%!important"></span>', `field of regard (off-nadir ≤ ${m.max_off_nadir_deg ?? "?"}°)`),
    li('<span class="sw" style="border:1px dashed #d9cfc9;border-radius:50%!important"></span>', `station coverage (elevation ≥ ${m.gs_min_elev_deg ?? "?"}°)`),
    li('<span class="sw" style="color:#0ca30c">✔</span>', "acquired / ✖ missed (label shows the reason)"),
  );
}

// ---------------------------------------------------------------- loading
async function openRun(name) {
  $("msg").hidden = true; $("status").textContent = `loading ${name}…`;
  try {
    const ep = await loadRun(name);
    S.ep = ep; S.t = Math.min(S.t, ep.duration); S.sel = -1; layers.set("follow", false); setPlaying(false);
    timeline.setEpisode(ep); log.setEpisode(ep); charts.setEpisode(ep); fillEpisode(ep);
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
  if (S.sel >= 0) h.set("sat", S.ep.sats[S.sel].name);
  if (view.kind === "3d") h.set("view", "3d");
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
  if (want.sat && S.ep && S.ep.satIndex.has(want.sat)) { S.sel = S.ep.satIndex.get(want.sat); touch(); }
  if (want.view === "3d") setView("3d");
}

// ---------------------------------------------------------------- controls
$("run").addEventListener("change", e => { S.t = 0; openRun(e.target.value); });
$("zoom-in").addEventListener("click", () => { view.zoomAt(1.5, view.W / 2, view.H / 2); touch(); });
$("zoom-out").addEventListener("click", () => { view.zoomAt(1 / 1.5, view.W / 2, view.H / 2); touch(); });
$("zoom-reset").addEventListener("click", () => { layers.set("follow", false); view.reset(); touch(); });
addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) && e.target.type !== "range") return;
  if (!S.ep) return;
  const step = e.shiftKey ? (S.ep.period || 600) : (S.ep.meta.state_dt_s || 30);
  if (e.code === "Space") { e.preventDefault(); $("tl-play").click(); }
  else if (e.code === "ArrowRight") { e.preventDefault(); S.t = Math.min(S.ep.duration, S.t + step); setPlaying(false); }
  else if (e.code === "ArrowLeft") { e.preventDefault(); S.t = Math.max(0, S.t - step); setPlaying(false); }
  else if (e.key === "f" || e.key === "F") { if (S.sel < 0) S.sel = 0; layers.set("follow", !opts.follow); }
  else if (e.key === "Escape") { layers.set("follow", false); S.sel = -1; touch(); }
  else if (e.key === "2") setView("2d");
  else if (e.key === "3") setView("3d");
});

// ---------------------------------------------------------------- render loop
const LAYERS = [background, graticule, coverage, tracks, footprints, targets, stations, links, satellites, labels];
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
    const cache = frameCache(S.ep, S.t);
    const follow = opts.follow && S.sel >= 0;
    if (follow && cache.state[S.sel]) { const zf = view.followZoom ?? 3; if (view.cam.z < zf) view.cam.z = zf; view.centerOn(cache.state[S.sel].lon, cache.state[S.sel].lat); }
    view.draw(LAYERS, { ep: S.ep, t: S.t, opts, sel: S.sel, follow, assets, cache });
    timeline.update(S.t, S.playing);
    if (dock.open && dock.pane === "log") log.render(S.t, !S.playing);
    charts.update(S.t, S.sel, dock.open && dock.pane === "charts");
    const hit = view.hits.find(h => h.k === S.sel && h.x >= 0 && h.x <= view.W);
    if (follow && opts.card && hit) card.show(S.ep, S.sel, S.t, cache.state[S.sel], cache.activity[S.sel], hit);
    else card.hide();
    if (now - lastHash > 500) { writeHash(); lastHash = now; }
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
boot();

// exposed for debugging in the browser console only
window.eosol = { S, opts, fmtT, frameCache, LAYERS, assets, get view() { return view; } };
