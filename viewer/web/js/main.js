// eosol viewer — entry point: replay of episode logs under /runs/ and live episodes from /live/ (plan 02).
// State lives in `S`; the canvas is redrawn only when something changed (`dirty`).

import { LiveClient, liveAvailable } from "./data/live.js";
import { cellOf, cellSide, learnerText } from "./data/learning.js";
import { listRuns, loadRun } from "./data/replay.js";
import { coverage, footprints, frameCache, labels, links } from "./layers/activity.js";
import { background, cells, clearSky, graticule, selectedCell } from "./layers/base.js";
import { roundMarks, satellites, stations, targets, tracks } from "./layers/scene.js";
import { ERROR_CSS, THETA_CSS, satColor, satTint } from "./theme.js";
import { Charts } from "./ui/charts.js";
import { ScenarioEditor } from "./ui/editor.js";
import { exportCharts, exportMap } from "./ui/export.js";
import { LearnerPanel } from "./ui/learner.js";
import { EventLog, bindLogKeyboard } from "./ui/log.js";
import { LayersPanel } from "./ui/layers.js";
import { RegretPanel } from "./ui/regret.js";
import { SatCard } from "./ui/satcard.js";
import { Timeline, fmtT } from "./ui/timeline.js";
import { Globe3D } from "./views/globe3d.js";
import { Map2D } from "./views/map2d.js";

const $ = id => document.getElementById(id);
const S = { ep: null, t: 0, playing: false, sel: -1, cell: -1 };
const L = { on: false, follow: true, status: null, client: null };     // live mode
const LIVE_RUN = "__live__";
const assets = { coast: null };
let dirty = true;
const touch = () => { dirty = true; };

const layers = new LayersPanel($("layers"), (opts, id) => {
  if (id === "follow" && opts.follow && S.sel < 0 && S.ep) S.sel = 0;   // following needs a satellite
  if (id === "follow" && opts.follow) card.offset = null;
  if (id === "cellmap") cellLegend();
  touch();
});
const opts = layers.opts;

const viewHandlers = {
  onPick: (k, at) => {
    if (k < 0) {                                                     // no satellite there: a cell of the clear-sky map
      const g = S.ep && cellSide(S.ep);
      if (at && g && opts.cellmap !== "off") { selectCell(cellOf(g, at.lat, at.lon)); showPane("learner"); }
      return;
    }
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

/** Go to simulated time t (clamped to the data available; in live this leaves "follow latest"). */
function seekTo(t) {
  if (!S.ep) return;
  const tMax = S.ep.source === "live" ? S.ep.tEnd : S.ep.duration;
  S.t = Math.max(0, Math.min(tMax, t)); setPlaying(false);
  if (L.on) { L.follow = false; updateLiveBar(); }
  touch();
}

const timeline = new Timeline(document.querySelector(".timeline"), {
  onSeek: t => seekTo(t),
  onPlay: () => { if (!S.playing && S.ep && S.t >= S.ep.duration - 1) S.t = 0; setPlaying(!S.playing); },
});

/** Clicking an event brings the whole view back to that instant (time, satellite, follow). */
function seekEvent(e) {
  if (!e) return;
  seekTo(e.t);
  if (e.k >= 0) { S.sel = e.k; card.offset = null; layers.set("follow", true); }
  touch();
}
const log = new EventLog($("log"), seekEvent);
const charts = new Charts($("charts"), t => seekTo(t));
const seekRound = r => S.ep?.period && seekTo((r - 1) * S.ep.period + 1);   // just after the plan of the round
const learner = new LearnerPanel($("learner"), { onCell: k => selectCell(k), onRound: seekRound });
const regret = new RegretPanel($("regret"), seekRound);
function selectCell(k) { S.cell = k; writeHash(); touch(); }

// bottom dock: tabs (event log | charts) and collapse
const dock = { pane: "log", open: true };
const tabs = [...document.querySelectorAll(".dock-tabs [role=tab]")];
function showPane(name) {
  dock.pane = name;
  for (const x of tabs) { const on = x.dataset.pane === name; x.classList.toggle("on", on); x.setAttribute("aria-selected", String(on)); $(x.dataset.pane).hidden = !on; }
  if (!dock.open) toggleDock();
  charts.resize(); learner.resize(); regret.resize(); touch();
}
for (const b of tabs) b.addEventListener("click", () => showPane(b.dataset.pane));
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
    ...(m.learner ? [["Learner", learnerText(m.learner)]] : []), ...(m.oracle ? [["Oracle", m.oracle.kind]] : []),
    ...(m.warm_start ? [["Warm start", `${m.warm_start.scenario}, seed ${m.warm_start.seed}, ${m.warm_start.rounds} rounds`]] : []),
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
    li('<span class="sw hollow"></span>', "target, not assigned (size ∝ priority ρ)"),
    li(`<span class="sw" style="border:2px solid ${satTint(0)}"></span>`, "target planned in this round, in the light tint of its satellite"),
    li(`<span class="sw" style="background:${satTint(0)}"></span>`, "target acquired, in the light tint of its satellite"),
    li('<span class="sw tri"></span>', "ground station"),
    li('<span class="sw" style="border-top:2px solid #d9cfc9;height:0"></span>', "track: last round Π (solid), next Π/2 (dashed)"),
    li('<span class="sw" style="border:1px solid #d9cfc9;border-radius:50%!important"></span>', `field of regard (off-nadir ≤ ${m.max_off_nadir_deg ?? "?"}°)`),
    li('<span class="sw" style="border:1px dashed #d9cfc9;border-radius:50%!important"></span>', `station coverage (elevation ≥ ${m.gs_min_elev_deg ?? "?"}°)`),
    li('<span class="sw" style="color:#0ca30c">✔</span>', "acquired / ✖ missed (label shows the reason)"),
  );
}

/** Legend of the cell map, under its choices. */
function cellLegend() {
  const kind = opts.cellmap, box = $("cellmap-legend");
  if (kind === "off") { box.replaceChildren(); return; }
  const [css, low, mid, high] = kind === "error" ? [ERROR_CSS, "≤ −50 too low", "0", "too high ≥ +50"] : [THETA_CSS, "0% cloudy", "50%", "100% clear"];
  box.innerHTML = `<div class="ramp" style="background:${css}"></div><div class="ramp-ticks"><span>${low}</span><span>${mid}</span><span>${high}</span></div>`
    + (kind === "true" ? "" : `<div class="ramp-note"><span class="sw hatch"></span>no outcome in the window of the learner</div>`);
}

// ---------------------------------------------------------------- loading
function setEpisode(ep, t = 0) {
  const keepSel = S.ep && S.sel >= 0 && ep.satIndex.has(S.ep.sats[S.sel]?.name) ? ep.satIndex.get(S.ep.sats[S.sel].name) : -1;
  S.ep = ep; S.t = Math.min(t, ep.duration); S.sel = keepSel; setPlaying(false);
  if (keepSel < 0) layers.set("follow", false);
  timeline.setEpisode(ep); log.setEpisode(ep); charts.setEpisode(ep); learner.setEpisode(ep); regret.setEpisode(ep); fillEpisode(ep);
  layers.setEstimates(ep.source === "live" || ep.learning.hasEstimates);   // live: the rows are still to come
  writeHash(); touch();
}

async function openRun(name) {
  $("msg").hidden = true;
  if (name === LIVE_RUN) return startLive();
  stopLive();
  $("status").textContent = `loading ${name}…`;
  try {
    setEpisode(await loadRun(name), S.t);
    $("status").textContent = "";
  } catch (e) {
    $("msg").hidden = false; $("msg").textContent = String(e.message || e); $("status").textContent = "";
  }
  touch();
}

// ---------------------------------------------------------------- live mode
const editor = new ScenarioEditor($("scenario-dlg"), { get status() { return L.status; }, config: () => L.client.config(), scenarios: () => L.client.scenarios(), learners: () => L.client.learners(), states: () => L.client.states(), scenario: b => L.client.scenario(b), control: m => L.client.control(m) }, msg => { $("lv-info").textContent = msg; });

function startLive() {
  if (L.on) return;
  L.on = true; L.follow = true;
  document.querySelector(".lg-list").setAttribute("aria-live", "off");   // too many events to announce in live
  $("live-bar").hidden = false; $("tl-play").hidden = true; document.querySelector("#tl-speed").closest(".field").hidden = true;
  $("status").textContent = "connecting to the live server…";
  L.client = new LiveClient({
    onEpisode: ep => { setEpisode(ep, 0); L.follow = true; $("status").textContent = ""; updateLiveBar(); },
    onRows: () => { if (L.follow) touch(); else timeline.marksKey = ""; liveEpisodePanel(); touch(); },
    onStatus: st => { L.status = st; updateLiveBar(); },
    onEnd: ep => { fillEpisode(ep); $("lv-info").textContent = `episode finished · log saved in ${L.status?.run_dir ?? "runs/live/"}`; refreshRuns(); },
    onError: msg => { $("status").textContent = msg; },
  });
  L.client.connect();
}

function stopLive() {
  if (!L.on) return;
  L.on = false; if (L.client) L.client.close(); L.client = null; L.status = null;
  document.querySelector(".lg-list").setAttribute("aria-live", "polite");
  $("live-bar").hidden = true; $("tl-play").hidden = false; document.querySelector("#tl-speed").closest(".field").hidden = false;
}

let lastPanel = 0;
function liveEpisodePanel() {                         // keep the side panel counters fresh, at most once per second
  const now = performance.now(); if (now - lastPanel < 1000 || !S.ep) return; lastPanel = now; fillEpisode(S.ep);
}

function updateLiveBar() {
  const st = L.status; if (!st) return;
  $("lv-pause").textContent = st.paused ? "Resume sim" : "Pause sim";
  $("lv-speed").value = String(st.speed);
  $("lv-follow").classList.toggle("on", L.follow);
  $("lv-follow").setAttribute("aria-pressed", String(L.follow));
  if (st.error) $("lv-info").textContent = st.error;
  else if (!st.done) $("lv-info").textContent = `${st.scenario} · seed ${st.seed} · ${st.policy} · ${st.paused ? "paused" : "running"}${L.follow ? "" : " · viewing the past"}`;
}

$("lv-pause").addEventListener("click", () => L.client && L.client.control({ action: L.status && L.status.paused ? "resume" : "pause" }));
$("lv-speed").addEventListener("change", e => L.client && L.client.control({ action: "speed", speed: e.target.value === "max" ? "max" : +e.target.value }));
$("lv-follow").addEventListener("click", () => { L.follow = true; updateLiveBar(); touch(); });
$("lv-scenario").addEventListener("click", () => editor.open());

async function refreshRuns() {
  const cur = $("run").value, live = await liveAvailable();
  let runs = []; try { runs = await listRuns(); } catch { runs = []; }
  const opts2 = (live ? [[LIVE_RUN, "● Live (simulation)"]] : []).concat(runs.map(r => [r.name, r.name]));
  $("run").replaceChildren(...opts2.map(([v, l]) => new Option(l, v)));
  if (opts2.some(o => o[0] === cur)) $("run").value = cur;
  return { live, runs };
}

function readHash() { return Object.fromEntries(new URLSearchParams(location.hash.slice(1))); }
function writeHash() {
  if (!S.ep) return;
  const h = new URLSearchParams({ run: L.on ? "live" : S.ep.name, t: String(Math.round(S.t)) });
  if (S.sel >= 0) h.set("sat", S.ep.sats[S.sel].name);
  if (S.cell >= 0) h.set("cell", String(S.cell));
  if (view.kind === "3d") h.set("view", "3d");
  history.replaceState(null, "", "#" + h.toString());
}

async function boot() {
  fetch("static/coast.json").then(r => (r.ok ? r.json() : null)).then(j => {
    assets.coast = j; $("basemap-note").hidden = !!j; touch();
  }).catch(() => { $("basemap-note").hidden = false; });

  const { live, runs } = await refreshRuns();
  if (!live) setInterval(async () => { if (!L.on && !$("run").querySelector(`option[value="${LIVE_RUN}"]`) && (await liveAvailable())) refreshRuns(); }, 5000);
  if (!runs.length && !live) {
    $("msg").hidden = false;
    $("msg").textContent = "No episode logs in runs/ and no live server. Generate a log with: uv run python scripts/run_episode.py --config configs/scenarios/walker_4sat.yaml — or start the live server: docker compose up -d live";
    return;
  }
  const want = readHash();
  if (want.t) S.t = +want.t || 0;
  const first = want.run === "live" && live ? LIVE_RUN : runs.some(r => r.name === want.run) ? want.run : runs.length ? runs[0].name : LIVE_RUN;
  $("run").value = first;
  await openRun(first);
  if (want.sat && S.ep && S.ep.satIndex.has(want.sat)) { S.sel = S.ep.satIndex.get(want.sat); touch(); }
  if (/^\d+$/.test(want.cell ?? "")) selectCell(+want.cell);
  if (want.view === "3d") setView("3d");
}

// ---------------------------------------------------------------- controls
$("run").addEventListener("change", e => { S.t = 0; openRun(e.target.value); });
$("zoom-in").addEventListener("click", () => { view.zoomAt(1.5, view.W / 2, view.H / 2); touch(); });
$("zoom-out").addEventListener("click", () => { view.zoomAt(1 / 1.5, view.W / 2, view.H / 2); touch(); });
$("zoom-reset").addEventListener("click", () => { layers.set("follow", false); view.reset(); touch(); });
$("export-map").addEventListener("click", () => { if (!S.ep) return; frame(performance.now(), true); exportMap(view, S.ep, S.t); });
document.querySelector("#charts .export-charts").addEventListener("click", () => S.ep && exportCharts(charts, S.ep, S.t));
document.querySelector("#regret .export-regret").addEventListener("click", () => S.ep && exportCharts(regret, S.ep, S.t, "regret"));
$("help-btn").addEventListener("click", () => $("help-dlg").showModal());
addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) && e.target.type !== "range") return;
  if (!S.ep) return;
  const step = e.shiftKey ? (S.ep.period || 600) : (S.ep.meta.state_dt_s || 30);
  if (e.code === "Space") { e.preventDefault(); if (L.on) $("lv-pause").click(); else $("tl-play").click(); }
  else if (e.code === "ArrowRight") { e.preventDefault(); seekTo(S.t + step); }
  else if (e.code === "ArrowLeft") { e.preventDefault(); seekTo(S.t - step); }
  else if ((e.key === "l" || e.key === "L") && L.on) { L.follow = true; updateLiveBar(); touch(); }
  else if (e.key === "f" || e.key === "F") { if (S.sel < 0) S.sel = 0; layers.set("follow", !opts.follow); }
  else if (e.key === "Escape") { layers.set("follow", false); S.sel = -1; S.cell = -1; touch(); }
  else if (e.key === "?") $("help-dlg").showModal();
  else if (e.key === "2") setView("2d");
  else if (e.key === "3") setView("3d");
});

// ---------------------------------------------------------------- render loop
const LAYERS = [background, clearSky, graticule, cells, selectedCell, coverage, tracks, roundMarks, footprints, targets, stations, links, satellites, labels];
let last = performance.now(), lastHash = 0;
function frame(now, once = false) {                     // once: synchronous redraw (PNG export)
  if (once) { dirty = true; }
  const dt = once ? 0 : (now - last) / 1000; if (!once) last = now;
  if (L.on && L.follow && S.ep && L.status) {          // live: the cursor follows the incoming data
    const sp = L.status.speed, target = S.ep.tEnd;
    const next = sp === "max" || L.status.paused ? target : Math.min(target, S.t + dt * sp);
    const t2 = target - next > 600 ? target : next;      // too far behind (e.g. after a pause): jump
    if (t2 !== S.t) { S.t = t2; dirty = true; }
  } else if (S.playing && S.ep) {
    S.t += dt * timeline.speed;
    if (S.t >= S.ep.duration) { S.t = S.ep.duration; S.playing = false; }
    dirty = true;
  }
  if (dirty && S.ep) {
    dirty = false;
    const cache = frameCache(S.ep, S.t);
    const follow = opts.follow && S.sel >= 0;
    if (follow && cache.state[S.sel]) { const zf = view.followZoom ?? 3; if (view.cam.z < zf) view.cam.z = zf; view.centerOn(cache.state[S.sel].lon, cache.state[S.sel].lat); }
    view.pickCells = opts.cellmap !== "off";
    view.draw(LAYERS, { ep: S.ep, t: S.t, opts, sel: S.sel, cell: S.cell, follow, assets, cache });
    timeline.update(S.t, S.playing);
    if (L.on) timeline.drawMarks();
    if (dock.open && dock.pane === "log") log.render(S.t, !S.playing);
    charts.update(S.t, S.sel, dock.open && dock.pane === "charts");
    learner.update(S.t, S.cell, dock.open && dock.pane === "learner");
    regret.update(S.t, dock.open && dock.pane === "regret");
    const hit = view.hits.find(h => h.k === S.sel && h.x >= 0 && h.x <= view.W);
    if (follow && opts.card && hit) card.show(S.ep, S.sel, S.t, cache.state[S.sel], cache.activity[S.sel], hit);
    else card.hide();
    if (now - lastHash > 500) { writeHash(); lastHash = now; }
  }
  if (!once) requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
cellLegend();
boot();

// exposed for debugging in the browser console only
window.eosol = { S, opts, fmtT, frameCache, LAYERS, assets, get view() { return view; } };
