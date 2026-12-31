// Episode store: the rows of one episode log (every schema version), indexed for queries at time t.
// Rows arrive all at once (replay) or step by step (live); both go through append().

import { Learning } from "./learning.js";

export const TABLES = ["targets", "states", "actions", "acquisitions", "downlinks", "outcomes", "windows", "theta", "learner_cells", "choices", "regret", "emergencies", "plans"];

const MONTHS = { JAN: 0, FEB: 1, MAR: 2, APR: 3, MAY: 4, JUN: 5, JUL: 6, AUG: 7, SEP: 8, OCT: 9, NOV: 10, DEC: 11 };

/** Parse a Basilisk epoch such as "2026 JAN 01 00:00:00.000 (UTC)" to epoch milliseconds (or null). */
export function parseEpoch(text) {
  const m = /^(\d{4}) ([A-Z]{3}) (\d{1,2}) (\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)/.exec(text || "");
  if (!m || !(m[2] in MONTHS)) return null;
  const sec = parseFloat(m[6]);
  return Date.UTC(+m[1], MONTHS[m[2]], +m[3], +m[4], +m[5], Math.floor(sec), Math.round((sec % 1) * 1000));
}

/** Index of the last element of sorted array `a` that is <= x (-1 if none). */
export function bisectRight(a, x) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] <= x) lo = mid + 1; else hi = mid; }
  return lo - 1;
}

const wrap180 = x => ((x + 180) % 360 + 360) % 360 - 180;

/** Time series of one satellite (columns, sorted by t). */
class SatTrack {
  constructor(name, index) {
    this.name = name; this.index = index;
    this.t = []; this.lat = []; this.lon = []; this.battery = []; this.storage = []; this.eclipse = [];
  }
  push(r) {
    const n = this.t.length;
    if (n && r.t < this.t[n - 1]) return;           // out of order: ignore (should not happen)
    if (n && r.t === this.t[n - 1]) {                // same instant: keep the latest values
      this.lat[n - 1] = r.lat_deg; this.lon[n - 1] = r.lon_deg; this.battery[n - 1] = r.battery;
      this.storage[n - 1] = r.storage; this.eclipse[n - 1] = !!r.eclipse; return;
    }
    this.t.push(r.t); this.lat.push(r.lat_deg); this.lon.push(r.lon_deg);
    this.battery.push(r.battery); this.storage.push(r.storage); this.eclipse.push(!!r.eclipse);
  }
  /** State at time t: position interpolated, resources from the last sample (they change in steps). */
  at(t) {
    const n = this.t.length; if (!n) return null;
    const i = Math.max(0, bisectRight(this.t, t)), j = Math.min(i + 1, n - 1);
    const u = j === i || t <= this.t[i] ? 0 : Math.min(1, (t - this.t[i]) / (this.t[j] - this.t[i]));
    const dlon = wrap180(this.lon[j] - this.lon[i]);
    return {
      lat: this.lat[i] + (this.lat[j] - this.lat[i]) * u,
      lon: wrap180(this.lon[i] + dlon * u),
      battery: this.battery[i], storage: this.storage[i], eclipse: this.eclipse[i], i,
    };
  }
}

export class Episode {
  /** @param {object} meta  content of meta.json (or of the live `meta` event) */
  constructor(meta, source = "replay", name = "") {
    this.meta = meta; this.source = source; this.name = name;
    this.schema = meta.log_schema_version ?? 0;
    this.epochMs = parseEpoch(meta.epoch_utc ?? meta.scenario?.simulation?.epoch_utc);
    this.period = meta.round_period_s;
    this.tLimit = meta.time_limit_s;
    this.nRounds = meta.scenario?.horizon?.n_rounds ?? null;   // T
    this.sats = (meta.satellites || []).map((s, k) => ({ ...s, index: k }));
    this.satIndex = new Map(this.sats.map(s => [s.name, s.index]));
    this.tracks = this.sats.map(s => new SatTrack(s.name, s.index));
    this.stations = meta.ground_stations || [];
    this.targets = []; this.targetIndex = new Map();
    this.firstAcq = new Map();                        // target_id -> first acquisition time (any satellite)
    this.acquisitions = []; this.actions = []; this.downlinks = []; this.outcomes = [];
    this.windows = new Map();                         // "sat|type|object|t0" -> row (last t1 wins)
    // per-satellite indices (rows arrive in time order, so plain pushes keep them sorted)
    this.actionsBy = this.sats.map(() => []);         // action rows of satellite k
    this.actionTimesBy = this.sats.map(() => []);     // their times (for binary search)
    this.downlinksBy = this.sats.map(() => []);       // downlink rows of satellite k
    this.outcomeOf = new Map();                       // "sat|t_start" -> outcome row of that Image action
    this.stationWindowsBy = this.sats.map(() => []);  // ground-station windows of satellite k
    this.theta = new Map();                           // round t -> true θ_t, one value per class (R5)
    this.learning = new Learning();                   // what the learner knows and chooses (schema v8)
    this.planned = new Map();                         // round t -> Map(target_id -> satellite index)
    this.tEnd = 0;                                    // latest simulated time seen
    this.summary = null;
    this.version = 0;                                 // bumps on every change (for caches)
  }

  append(table, r) {
    switch (table) {
      case "targets":
        if (!this.targetIndex.has(r.target_id)) { this.targetIndex.set(r.target_id, this.targets.length); this.targets.push(r); }
        break;
      case "states": {
        const k = this.satIndex.get(r.sat); if (k === undefined) return;
        this.tracks[k].push(r); if (r.t > this.tEnd) this.tEnd = r.t;
        break;
      }
      case "acquisitions":
        this.acquisitions.push(r);
        if (!this.firstAcq.has(r.target_id) || r.t < this.firstAcq.get(r.target_id)) this.firstAcq.set(r.target_id, r.t);
        break;
      case "actions": {
        this.actions.push(r);
        const k = this.satIndex.get(r.sat); if (k !== undefined) { this.actionsBy[k].push(r); this.actionTimesBy[k].push(r.t); }
        break;
      }
      case "downlinks": {
        this.downlinks.push(r);
        const k = this.satIndex.get(r.sat); if (k !== undefined) this.downlinksBy[k].push(r);
        break;
      }
      case "outcomes": this.outcomes.push(r); this.outcomeOf.set(`${r.sat}|${r.t_start}`, r); break;
      case "windows": {                              // a window extended later keeps its identity
        const key = `${r.sat}|${r.type}|${r.object}|${r.t0}`, prev = this.windows.get(key);
        if (prev) { Object.assign(prev, r); break; }
        this.windows.set(key, r);
        const k = this.satIndex.get(r.sat);
        if (r.type === "ground_station" && k !== undefined) this.stationWindowsBy[k].push(r);
        break;
      }
      case "theta": this.theta.set(r.t, r.theta); break;
      case "choices": {                              // the plan as soon as it is made (rounds of the learner)
        this.learning.add(table, r);
        const [sat, target] = r.task_id.split("|");
        this._plan(r.t, sat, target);
        break;
      }
      case "plans": this._plan(r.t, r.sat, r.target_id); break;   // every plan, once the fate of the task is known
      case "learner_cells": case "regret": case "emergencies": this.learning.add(table, r); break;
      default: return;                                // unknown table (newer schema): ignored
    }
    this.version++;
  }

  _plan(t, sat, target) {
    const k = this.satIndex.get(sat); if (k === undefined) return;
    if (!this.planned.has(t)) this.planned.set(t, new Map());
    this.planned.get(t).set(target, k);
  }

  appendRows(rows) { for (const [table, r] of rows) this.append(table, r); }

  /** Duration shown by the timeline: the configured limit when known, else what has arrived. */
  get duration() { return this.source === "replay" ? Math.max(this.tEnd, 1) : Math.max(this.tLimit || 0, this.tEnd, 1); }

  /** Round index t (1-based, as in the formulation) of simulated time `time`; the simulator stops
   *  up to one tick after TΠ, which still belongs to round T. */
  roundOf(time) { return this.period ? Math.min(Math.floor(time / this.period) + 1, this.nRounds ?? Infinity) : null; }

  /** UTC date of simulated time `time` [s], or null without an epoch. */
  utc(time) { return this.epochMs === null ? null : new Date(this.epochMs + time * 1000); }
}
