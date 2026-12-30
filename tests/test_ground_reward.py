"""Step C3 (R4): outcomes, downlink queue and delayed feedback."""

from pathlib import Path

import pytest

from eosol.config import load_config
from eosol.config.models import Outcomes
from eosol.core.outcomes import NOT_EXECUTED, OBSERVED, OutcomeModel
from eosol.core.theta import StationaryTheta, make_theta
from eosol.logging.events import MemorySink
from eosol.seeding import SeedManager
from eosol.sim.episode import run_episode
from eosol.sim.executor import PlannedTask
from eosol.sim.ground import GroundSegment

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


def _ground(theta=1.0, max_delay=2, check=0):
    """Ground segment with one class, and the rows it logs. Images of 8 bits."""
    rows = []
    model = OutcomeModel(Outcomes(noise="constant"), SeedManager(0), StationaryTheta([theta]))
    return GroundSegment(model, {"a": 8.0, "b": 8.0}, rows.append, max_delay, check), rows


def _task(target, t=1, sat="a", image=True, controlled=True):
    return PlannedTask(f"{sat}|{target}|{t}", t, sat, target, 0, 0, 0.0, 10.0, 0.0, 1.0, 1.0, 300.0, controlled, 1.0 if image else None)


def test_images_arrive_in_order_and_not_before_the_downlink():
    g, _ = _ground()
    for x in ("i1", "i2", "i3"):
        g.task_done(_task(x))
    assert g.deliver(1) == [] and g.known == set()
    g.downlinked("a", 12.0, 50.0, 2)  # one image and a half
    assert [f.task_id for f in g.deliver(2)] == ["a|i1|1"] and g.known == {"i1"}
    g.downlinked("a", 12.0, 90.0, 3)
    assert [f.task_id for f in g.deliver(3)] == ["a|i2|1", "a|i3|1"]


def test_quality_check_adds_rounds():
    g, rows = _ground(check=1)
    g.task_done(_task("i"))
    g.downlinked("a", 8.0, 50.0, 1)
    assert g.deliver(1) == [] and len(g.deliver(2)) == 1
    assert rows[0]["t_feedback"] == 3


def test_late_image_is_a_divergence():
    """Beyond δ_max: worth 0, target still available, and its bits do not shift the queue."""
    g, rows = _ground(max_delay=1)
    g.task_done(_task("i"))
    assert g.deliver(1) == []
    f, = g.deliver(2)
    assert f.status == NOT_EXECUTED and f.clear_sky is None and g.known == set() and g.n_late == 1
    g.task_done(_task("k", t=3))
    g.task_done(_task("i", t=3))
    g.downlinked("a", 16.0, 99.0, 3)
    assert [f.task_id for f in g.deliver(3)] == ["a|k|3"]
    g.downlinked("a", 8.0, 99.0, 4)
    g.deliver(4)
    assert rows[-1]["task_id"] == "a|i|3" and rows[-1]["reward"] > 0 and not rows[-1]["duplicate"]


def test_duplicate_success_is_worth_nothing():
    """The first success counts by acquisition, even if another satellite downlinks earlier."""
    g, rows = _ground()
    g.task_done(_task("i", t=1, sat="a"))
    g.task_done(_task("i", t=2, sat="b"))
    g.downlinked("b", 8.0, 1.0, 2)
    g.deliver(2)
    g.downlinked("a", 8.0, 2.0, 3)
    g.deliver(3)
    assert [(r["sat"], r["duplicate"], r["reward"] > 0) for r in rows] == [("b", True, False), ("a", False, True)]
    assert g.n_successes == 1


def test_cloudy_image_keeps_the_target_available():
    g, rows = _ground(theta=0.0)
    g.task_done(_task("i"))
    g.downlinked("a", 8.0, 1.0, 1)
    f, = g.deliver(1)
    assert (f.status, f.clear_sky, f.quality) == (OBSERVED, 0, 0.0) and g.known == set() and rows[0]["reward"] == 0


def test_divergence_and_uncontrolled_rounds():
    g, _ = _ground()
    g.task_done(_task("i", image=False))
    g.task_done(_task("k", controlled=False))
    g.downlinked("a", 8.0, 1.0, 1)
    out = g.deliver(1)
    assert [(f.task_id, f.status) for f in out] == [("a|i|1", NOT_EXECUTED)]
    assert g.known == {"k"}  # a success of the emergency channel serves the target, but is not learned from


def test_planned_targets_are_in_flight_until_their_feedback():
    """From the plan, not from the image: a task still running at tΠ already closes its target."""
    g, _ = _ground(theta=0.0, max_delay=1)
    seen, lost, late, running = tasks = [_task("seen"), _task("lost", image=False), _task("late"), _task("running", controlled=False)]
    g.planned(tasks)
    assert g.in_flight == {"seen", "lost", "late", "running"}
    for x in (seen, lost, late):
        g.task_done(x)
    g.downlinked("a", 8.0, 50.0, 1)
    g.deliver(1)
    assert g.in_flight == {"late", "running"}  # observed and not executed: free again
    g.task_done(running)
    g.deliver(2)
    assert g.in_flight == set() and g.known == set()  # beyond δ_max: free again


@pytest.fixture(scope="module")
def episode():
    cfg = load_config(SCEN / "walker_4sat_full.yaml")
    cfg = cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": 3})})
    sink = MemorySink()
    run_episode(cfg, sink)
    return cfg, sink


def test_every_planned_task_has_one_feedback(episode):
    _, sink = episode
    rows, plans = sink.tables["feedback"], sink.tables["plans"]
    assert sorted(r["task_id"] for r in rows) == sorted(p["task_id"] for p in plans) and len(rows) > 20
    lost = {p["task_id"] for p in plans if p["status"] == "not_executed"}
    assert lost == {r["task_id"] for r in rows if r["status"] == NOT_EXECUTED and r["t_image"] is None}
    assert sink.summary["reward"] == pytest.approx(sum(r["reward"] for r in rows), abs=1e-4) and sink.summary["reward"] > 0


def test_feedback_follows_the_downlink(episode):
    cfg, sink = episode
    period = sink.meta["round_period_s"]
    seen = [r for r in sink.tables["feedback"] if r["status"] == OBSERVED]
    assert seen
    for r in seen:
        assert r["t_image"] < r["t_ground"] <= (r["t_feedback"] - 1) * period + 1.0
        assert 0 <= r["t_feedback"] - r["t"] - 1 <= cfg.ground.max_delay_rounds
    bits = sum(d["bits"] for d in sink.tables["downlinks"])
    assert bits == 8e6 * sum(r["t_ground"] is not None for r in sink.tables["feedback"])


def test_known_successes_leave_the_catalogue(episode):
    _, sink = episode
    served_from = {r["target_id"]: r["t_feedback"] for r in sink.tables["feedback"] if r["status"] == OBSERVED and r["clear_sky"]}
    assert served_from
    assert not [p for p in sink.tables["tasks"] if p["t"] >= served_from.get(p["target_id"], 99)]


def test_targets_in_flight_leave_the_catalogue(episode):
    """No task is offered on a target from the round after its plan to the arrival of the feedback."""
    _, sink = episode
    offered, blocked = {(p["t"], p["target_id"]) for p in sink.tables["tasks"]}, 0
    for r in sink.tables["feedback"]:
        for t in range(r["t"] + 1, r["t_feedback"] or 4):
            assert (t, r["target_id"]) not in offered
            blocked += 1
    assert blocked > 0 and not any(r["duplicate"] for r in sink.tables["feedback"])


def test_same_outcomes_as_the_abstract_level(episode):
    """Same seed, task id and θ: same Z and ξ (A17), on a model built independently."""
    cfg, sink = episode
    seeds = SeedManager(cfg.seed)
    model = OutcomeModel(cfg.outcomes, seeds, make_theta(cfg.outcomes, cfg.nonstationarity, seeds, 72, cfg.horizon.n_rounds))
    phi = {p["task_id"]: p["off_nadir_deg"] for p in sink.tables["tasks"]}
    for r in sink.tables["feedback"]:
        if r["clear_sky"] is not None:
            o = model.realize(r["task_id"], r["cell_id"], phi[r["task_id"]], r["t"])
            assert (r["clear_sky"], r["quality"]) == (o.clear_sky, pytest.approx(o.clear_sky * o.quality, abs=1e-6))
