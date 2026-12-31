// Satellite of every target in the viewer, on real logs written by tests/test_viewer_data.py.
// Run by pytest, which passes the folder with the logs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import { assignments } from "../../viewer/web/js/data/assign.js";
import { satActivity } from "../../viewer/web/js/data/derive.js";
import { Episode, TABLES } from "../../viewer/web/js/data/store.js";
import { INK, SAT_COLORS, satColor, satTint } from "../../viewer/web/js/theme.js";

const DATA = process.env.EOSOL_VIEWER_DATA;
const read = (...p) => readFileSync(join(DATA, ...p), "utf8");
const rowsOf = (run, table) => read(run, `${table}.jsonl`).split("\n").filter(Boolean).map(x => JSON.parse(x));
const meta = run => JSON.parse(read(run, "meta.json"));

function load(run, source = "replay") {
  const ep = new Episode(meta(run), source, run);
  for (const table of TABLES) for (const r of rowsOf(run, table)) ep.append(table, r);
  return ep;
}
const at = (ep, t) => assignments(ep, t, ep.sats.map((_, k) => satActivity(ep, k, t)));
const state = a => a && [a.k, a.state];

test("one colour per satellite, and a lighter tint of it", () => {
  assert.equal(SAT_COLORS.length, 13);
  assert.equal(new Set(SAT_COLORS).size, 13);
  const light = hex => [1, 3, 5].reduce((s, i) => s + parseInt(hex.slice(i, i + 2), 16), 0);
  for (let k = 0; k < 13; k++) { assert.equal(satColor(k), SAT_COLORS[k]); assert.match(satTint(k), /^#[0-9a-f]{6}$/); assert.ok(light(satTint(k)) > light(satColor(k))); }
  assert.equal(new Set(SAT_COLORS.map((_, k) => satTint(k))).size, 13);
  assert.equal(satColor(13), INK.secondary);
});

test("planned from the start of the round, then acquired", () => {
  for (const run of ["ucb", "ts", "greedy"]) {
    const ep = load(run), choices = rowsOf(run, "choices"), images = rowsOf(run, "acquisitions");
    let checked = 0;
    for (const round of [1, 3, 4]) {
      const t0 = (round - 1) * ep.period, start = at(ep, t0 + 0.001);
      for (const c of choices.filter(c => c.t === round)) {
        const [sat, target] = c.task_id.split("|"), k = ep.satIndex.get(sat);
        const image = images.find(a => a.sat === sat && a.target_id === target && a.t >= t0 && a.t < round * ep.period);
        if (!image) { assert.deepEqual(state(at(ep, round * ep.period - 0.001).get(target)), [k, "planned"]); continue; }
        assert.deepEqual(state(start.get(target)), [k, "planned"]);
        assert.deepEqual(state(at(ep, image.t).get(target)), [k, "acquired"]);
        checked++;
      }
    }
    assert.ok(checked > 0);
  }
});

test("the plan of the emergency channel is shown too", () => {
  const ep = load("ucb"), plans = rowsOf("ucb", "plans").filter(r => r.t === 2);
  assert.equal(rowsOf("ucb", "choices").filter(r => r.t === 2).length, 0);
  assert.ok(plans.length > 0);
  const start = at(ep, ep.period + 0.001);
  for (const r of plans) assert.equal(start.get(r.target_id)?.state, "planned");
});

test("the latest assignment wins, and a lost task goes back when its round ends", () => {
  const ep = new Episode({ satellites: [{ name: "a" }, { name: "b" }], round_period_s: 100 });
  ep.append("plans", { t: 1, sat: "a", target_id: "p" });
  ep.append("acquisitions", { t: 10, sat: "a", target_id: "p" });
  ep.append("choices", { t: 2, task_id: "b|p|150" });
  ep.append("choices", { t: 2, task_id: "b|q|160" });
  assert.deepEqual(state(at(ep, 5).get("p")), [0, "planned"]);
  assert.deepEqual(state(at(ep, 50).get("p")), [0, "acquired"]);
  assert.deepEqual(state(at(ep, 120).get("p")), [1, "planned"]);        // cloudy: planned again, by another one
  assert.deepEqual(state(at(ep, 120).get("q")), [1, "planned"]);
  assert.deepEqual(state(at(ep, 250).get("p")), [0, "acquired"]);       // the second task was lost
  assert.equal(at(ep, 250).get("q"), undefined);
});

test("a policy without a plan: the target being imaged, then acquired", () => {
  const ep = new Episode({ satellites: [{ name: "a" }], round_period_s: 100 });
  ep.append("actions", { t: 10, sat: "a", action: "image_0", target_id: "p" });
  assert.equal(at(ep, 5).size, 0);
  assert.deepEqual(state(at(ep, 12).get("p")), [0, "planned"]);
  ep.append("acquisitions", { t: 20, sat: "a", target_id: "p" });
  ep.append("outcomes", { t_start: 10, t_end: 25, sat: "a", target_id: "p", result: "done" });
  assert.deepEqual(state(at(ep, 22).get("p")), [0, "acquired"]);          // imaged, the action not closed yet
  assert.deepEqual(state(at(ep, 40).get("p")), [0, "acquired"]);
});

test("rows arriving step by step give what the replay gives", () => {
  const run = "ucb", ep = load(run), live = new Episode(meta(run), "live", run);
  // a row arrives when the simulator writes it: plans once the task is done, the rest at its time
  const stamp = (table, r) => table === "choices" ? (r.t - 1) * ep.period : table === "plans" ? r.t_image ?? r.t * ep.period : table === "acquisitions" ? r.t : table === "actions" ? r.t : table === "outcomes" ? r.t_end : null;
  const rows = ["choices", "plans", "acquisitions", "actions", "outcomes"].flatMap(table => rowsOf(run, table).map(r => [table, r]));
  rows.sort((a, b) => stamp(...a) - stamp(...b));
  let n = 0;
  for (const round of [1, 3, 4]) for (const share of [0.01, 0.4, 0.99]) {   // round 2: emergency, known later live
    const t = (round - 1 + share) * ep.period;
    while (n < rows.length && stamp(...rows[n]) <= t) live.append(...rows[n++]);
    const plain = m => [...m].map(([id, a]) => [id, a.k, a.state]).sort();
    assert.deepEqual(plain(at(live, t)), plain(at(ep, t)), `round ${round}, ${share}`);
  }
});
