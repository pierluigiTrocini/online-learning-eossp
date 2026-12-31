// Data of the viewer about the learning, on real logs written by tests/test_viewer_data.py.
// Run by pytest, which passes the folder with the logs and the expected values.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import { cellHistory, cellMap, cellOf, choicesOf, intervalMeaning, learnerText, percent, referenceCommand, regretSeries, shownRound, signed, thetaChanges } from "../../viewer/web/js/data/learning.js";
import { Episode, TABLES } from "../../viewer/web/js/data/store.js";
import { learnerOf, statesFor } from "../../viewer/web/js/ui/policyform.js";

const DATA = process.env.EOSOL_VIEWER_DATA;
const read = (...p) => readFileSync(join(DATA, ...p), "utf8");
const rowsOf = (run, table) => read(run, `${table}.jsonl`).split("\n").filter(Boolean).map(x => JSON.parse(x));
const expected = JSON.parse(read("expected.json"));
const near = (a, b, tol = 1e-5) => assert.ok(Math.abs(a - b) <= tol, `${a} ≠ ${b}`);

/** Episode as in a replay: one table after the other. */
function load(run) {
  const ep = new Episode(JSON.parse(read(run, "meta.json")), "replay", run);
  for (const table of TABLES) for (const r of rowsOf(run, table)) ep.append(table, r);
  return ep;
}
const middle = (ep, round) => (round - 0.5) * ep.period;

test("cells are numbered as in the core", () => {
  for (const [gamma, lat, lon, cell] of expected.cells) assert.equal(cellOf(gamma, lat, lon), cell, `${gamma} ${lat} ${lon}`);
});

test("maps of the learner and of the truth", () => {
  for (const run of ["ucb", "ts"]) {
    const ep = load(run);
    let unseen = 0, seen = 0;
    for (let round = 1; round <= 4; round++) {
      const rows = rowsOf(run, "learner_cells").filter(r => r.t === round), theta = rowsOf(run, "theta").find(r => r.t === round).theta;
      assert.equal(shownRound(ep, middle(ep, round)), round);
      const [est, tru, err] = ["estimated", "true", "error"].map(k => cellMap(ep, round, k));
      assert.equal(est.length, 72);
      rows.forEach(r => {
        const e = est[r.cell_id], d = err[r.cell_id];
        assert.equal(tru[r.cell_id].value, theta[r.cell_id]);
        assert.equal(e.value, r.estimate); assert.equal(e.seen, r.n > 0);
        if (r.n > 0) { seen++; near(d.value, r.estimate - theta[r.cell_id]); assert.equal(e.text, percent(r.estimate)); }
        else { unseen++; assert.equal(d.value, null); assert.equal(e.text, run === "ucb" ? "no data" : `prior ${percent(r.estimate)}`); }
      });
    }
    assert.ok(seen > 0 && unseen > 0);
  }
});

test("a policy without estimates only has the true map", () => {
  const ep = load("greedy");
  assert.equal(ep.learning.hasEstimates, false);
  assert.equal(cellMap(ep, 1, "estimated"), null); assert.equal(cellMap(ep, 1, "error"), null); assert.equal(cellMap(ep, 1, "off"), null);
  assert.equal(cellMap(ep, 1, "true").length, 72);
});

test("an estimate of 0 is not a missing one", () => {
  const ep = { theta: new Map([[1, [0.5, 0.5]]]), learning: { cells: new Map([[1, [{ n: 3, estimate: 0, theta: 0.5 }, { n: 0, estimate: null, theta: 0.5 }]]]) } };
  const [zero, none] = cellMap(ep, 1, "estimated");
  assert.deepEqual([zero.value, zero.seen, zero.text], [0, true, "0%"]);
  assert.deepEqual([none.value, none.seen, none.text], [null, false, "no data"]);
  assert.equal(cellMap(ep, 1, "error")[0].text, "−50");
});

test("history of a cell stops at the round shown", () => {
  for (const run of ["ucb", "ts"]) {
    const ep = load(run), rows = rowsOf(run, "learner_cells"), theta = rowsOf(run, "theta");
    const cell = rows.find(r => r.t === 4 && r.n > 0).cell_id, h = cellHistory(ep, cell, 3);
    assert.deepEqual(h.t, [1, 2, 3]);
    h.t.forEach((t, i) => {
      const r = rows.find(x => x.t === t && x.cell_id === cell);
      assert.deepEqual([h.low[i], h.high[i], h.truth[i]], [r.low, r.high, theta.find(x => x.t === t).theta[cell]]);
      assert.equal(h.estimate[i], r.n > 0 ? r.estimate : null);
    });
    assert.match(intervalMeaning(ep.meta.learner), run === "ucb" ? /not a calibrated/ : /90% credible/);
  }
  assert.equal(learnerText({ kind: "ucb", window: 40, xi: 0.1 }), "UCB, W = 40, ξ = 0.1");
  assert.equal(learnerText({ kind: "thompson", window: null }), "Thompson sampling, W = ∞");
});

test("the two parts of a score", () => {
  for (const run of ["ucb", "ts", "greedy"]) {
    const ep = load(run);
    assert.deepEqual(choicesOf(ep, 2), { imposed: true, rows: [] });       // round of the emergency channel
    let explored = 0, unseen = 0;
    for (const round of [1, 3, 4]) {
      const log = new Map(rowsOf(run, "choices").filter(r => r.t === round).map(r => [r.task_id, r])), { imposed, rows } = choicesOf(ep, round);
      assert.equal(imposed, false); assert.equal(rows.length, log.size); assert.ok(rows.length > 0);
      rows.forEach((r, i) => {
        const x = log.get(r.task);
        assert.equal(`${r.sat}|${r.target}`, r.task.split("|").slice(0, 2).join("|")); assert.equal(r.score, x.score); assert.equal(r.cell, x.cell_id);
        if (i) assert.ok(rows[i - 1].score >= r.score);
        if (run === "greedy") { assert.deepEqual([r.estimated, r.bonus, r.exploration], [null, null, false]); return; }
        near(r.estimated + r.bonus, r.score, 1e-9);
        if (x.estimate === null) { unseen++; assert.equal(r.estimated, 0); assert.ok(r.exploration); }
        else { near(r.estimated, x.weight * x.estimate, 1e-9); near(r.bonus, x.weight * x.bonus, 5e-6); }
        assert.equal(r.exploration, x.exploration); explored += r.exploration;
      });
    }
    if (run === "ucb") assert.ok(explored > 0 && unseen > 0);
  }
});

test("regret, cumulated and by round", () => {
  for (const [run, reference] of [["ucb", false], ["ts", true], ["pi", true]]) {
    const ep = load(run), rows = rowsOf(run, "regret");
    const one = regretSeries(ep, 4, false), sum = regretSeries(ep, 4, true);
    assert.deepEqual(one.t, [1, 2, 3, 4]); assert.deepEqual(one.emergencies, [2]); assert.equal(one.reference, reference);
    assert.deepEqual(one.perRound, rows.map(r => r.per_round_regret));
    near(sum.perRound[3], expected.regret[run].per_round_regret);
    if (reference) { near(sum.trajectory[3], expected.regret[run].trajectory_regret); assert.deepEqual(one.trajectory, rows.map(r => r.trajectory_regret)); }
    else { assert.deepEqual(sum.trajectory, [null, null, null, null]); assert.equal(expected.regret[run].trajectory_regret, null); }
    if (run === "pi") assert.ok([...sum.perRound, ...sum.trajectory].every(x => x === 0));
    assert.deepEqual(regretSeries(ep, 2, true).t, [1, 2]);                  // up to the current round
    assert.deepEqual(one.changes, expected.changes); assert.deepEqual(thetaChanges(ep, 1), []);
  }
  assert.equal(regretSeries(load("ucb"), 0, true).reference, null);           // nothing yet: no warning
});

test("command that computes π*", () => {
  const ep = load("ucb");
  assert.equal(referenceCommand(ep), "uv run python scripts/run_episode.py --config configs/scenarios/minimal_1sat.yaml --seed 0 --rounds 4 --learner ucb_window --reference");
  ep.source = "live";
  assert.match(referenceCommand(ep), /--policy known_theta$/);
  assert.match(referenceCommand(load("greedy")), /--policy greedy --reference$/);
});

test("learner of the form", () => {
  const ucb = { kind: "ucb", label: "ucb_window", window: 40, xi: 0.1 }, ts = { kind: "thompson", label: "ts_window", window: 80 };
  assert.deepEqual(learnerOf(ucb, "40", "0.1"), ucb);                       // untouched: the approved one, with its label
  assert.deepEqual(learnerOf(ucb, " 20 ", "0.5"), { kind: "ucb", label: "ucb_custom", window: 20, xi: 0.5 });
  assert.deepEqual(learnerOf(ts, "", ""), { kind: "thompson", label: "thompson_custom", window: null });
  for (const [w, xi] of [["1.5", "0.1"], ["0", "0.1"], ["-3", "0.1"], ["40", "0"], ["40", ""], ["40", "x"]]) assert.throws(() => learnerOf(ucb, w, xi), /must be/);
  const states = [{ name: "a", kind: "ucb", window: 40, xi: 0.1 }, { name: "b", kind: "ucb", window: 40, xi: 1.5 }, { name: "c", kind: "thompson", window: 80 }];
  assert.deepEqual(statesFor(states, ucb).map(s => s.name), ["a"]); assert.deepEqual(statesFor(states, ts).map(s => s.name), ["c"]);
});

test("numbers as text", () => {
  assert.deepEqual([signed(0.123), signed(-0.2), signed(0.001), signed(-0.001), percent(0.456)], ["+12", "−20", "0", "0", "46%"]);
});

test("while the rows of a round are on the way, live shows the round before", () => {
  const ep = load("ucb"), t = 2 * ep.period + 0.5;
  assert.equal(shownRound(ep, t), 3);
  ep.theta.delete(3);
  assert.equal(shownRound(ep, t), 2);
});
