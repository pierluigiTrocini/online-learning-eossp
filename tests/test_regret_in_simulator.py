"""Step M5.3: the two regrets in the simulator, π* as reference, and what a learner can reach."""

import gc
import types

import numpy as np
import pytest
from closed_loop import TS, UCB, scenario

from eosol.config.models import GreedySpec
from eosol.core.evaluation import comparison_plan, plan_mean_reward
from eosol.core.oracles import GreedyOracle
from eosol.core.outcomes import OutcomeModel, QualityModel
from eosol.core.plan import Plan
from eosol.core.theta import StationaryTheta, VaryingTheta
from eosol.logging.events import MemorySink
from eosol.policies.plans import make_plan_policy
from eosol.seeding import SeedManager
from eosol.sim import episode, regret
from eosol.sim.episode import make_outcomes, run_episode
from eosol.sim.ground import GroundSegment
from eosol.sim.regret import RegretMeter, load_reference


@pytest.fixture
def meters(monkeypatch):
    """Meters of the episodes that run in the test."""
    kept = []

    class Kept(RegretMeter):
        def __init__(self, *args):
            super().__init__(*args)
            kept.append(self)

    monkeypatch.setattr(episode, "RegretMeter", Kept)
    return kept


def _load(folder, cfg):
    return load_reference(folder, cfg, SeedManager(cfg.seed), GreedySpec())


def test_reference_and_learner(meters, tmp_path):
    cfg = scenario()
    before = run_episode(cfg, MemorySink(), policy=UCB, references=tmp_path)
    assert before["regret"]["trajectory_regret"] is None and before["regret"]["per_round_regret"] is not None  # unknown, and the episode goes on
    best = run_episode(cfg, MemorySink(), policy="known_theta", references=tmp_path)
    assert all(r["per_round_regret"] == 0 and r["trajectory_regret"] == 0 for r in meters[1].rows) and len(meters[1].rows) == 4
    assert (best["regret"]["per_round_regret"], best["regret"]["trajectory_regret"]) == (0, 0)
    values = {r["t"]: r["value"] for r in meters[1].rows}
    assert _load(tmp_path, cfg) == values and len(list(tmp_path.iterdir())) == 1

    sink = MemorySink()
    out = run_episode(cfg, sink, policy=UCB, references=tmp_path)["regret"]
    rows = meters[2].rows
    assert [r["controlled"] for r in rows] == [True, False, True, True] and rows[1]["per_round_regret"] == rows[1]["trajectory_regret"] == 0
    # computed again from the log alone: w_p·θ of the planned tasks
    quality, theta = QualityModel(cfg.outcomes), {r["t"]: r["theta"] for r in sink.tables["theta"]}
    tasks = {r["task_id"]: r for r in sink.tables["tasks"]}
    rho, lost = {r["target_id"]: r["priority"] for r in sink.tables["targets"]}, 0.0
    for r in rows:
        value = 0.0
        for p in (p for p in sink.tables["plans"] if p["t"] == r["t"]):
            x = tasks[p["task_id"]]
            mu = float(quality.weight(np.array([rho[x["target_id"]]]), np.array([x["off_nadir_deg"]]))[0]) * theta[r["t"]][x["cell_id"]]
            value += mu
            lost += mu * (p["status"] == "not_executed" and r["controlled"])
        assert r["value"] == pytest.approx(value, abs=1e-4)
        if r["controlled"]:
            assert r["trajectory_regret"] == pytest.approx(values[r["t"]] - value, abs=1e-4)
    mine = [r for r in rows if r["controlled"]]
    assert out["trajectory_regret"] == pytest.approx(sum(r["trajectory_regret"] for r in mine), abs=1e-5)
    assert out["per_round_regret"] == pytest.approx(sum(r["comparison"] - r["value"] for r in mine), abs=1e-5) and out["per_round_regret"] > 0
    assert out["not_executed"]["mean_reward"] == pytest.approx(lost, abs=1e-4)
    assert out["not_executed"]["n"] == sum(p["status"] == "not_executed" and p["t"] != 2 for p in sink.tables["plans"])


def test_another_reference_is_not_used(monkeypatch, tmp_path):
    cfg = scenario(rounds=1, emergency=dict(rounds=[]), nonstationarity=dict())
    run_episode(cfg, MemorySink(), policy="known_theta", references=tmp_path)
    assert list(_load(tmp_path, cfg)) == [1]
    assert _load(tmp_path, cfg.model_copy(update={"seed": 1})) is None
    assert _load(tmp_path, scenario(rounds=2, emergency=dict(rounds=[]), nonstationarity=dict())) is None
    assert load_reference(tmp_path, cfg, SeedManager(cfg.seed, {"clouds": 5}), GreedySpec()) is None
    assert load_reference(tmp_path, cfg, SeedManager(cfg.seed, {"policy": 5}), GreedySpec()) is not None  # π* draws nothing
    monkeypatch.setattr(regret, "source_fingerprint", lambda: "other code")
    assert _load(tmp_path, cfg) is None


def test_value_by_hand():
    tasks = types.SimpleNamespace(target=np.array([0, 1, 2]))
    problem = types.SimpleNamespace(index={"a": 0, "b": 1, "c": 2}, tasks=tasks)
    mu = np.array([0.5, 0.25, 0.125])
    assert plan_mean_reward(mu, problem, Plan((("a", "c"), ("b",))), np.array([False, True, False])) == 0.625  # target 1 was already served
    assert plan_mean_reward(mu, problem, Plan(((),)), np.zeros(3, dtype=bool)) == 0

    class Other:
        def solve(self, scores, problem):
            return "solved"

    mine = Plan((("a",),))
    assert comparison_plan(mu, problem, Other(), mu.copy(), mine) is mine
    assert comparison_plan(mu, problem, Other(), mu + 1, mine) == comparison_plan(mu, problem, Other()) == "solved"


# --- what a learner can reach ------------------------------------------------------------

SECRET = (OutcomeModel, StationaryTheta, VaryingTheta, SeedManager, GroundSegment, RegretMeter)


def leaks(root, theta) -> list[str]:
    """Objects reachable from ``root`` that are, or contain, the true model. Code is not followed: only data."""
    found, seen, todo = [], set(), [root]
    while todo:
        x = todo.pop()
        if id(x) in seen or isinstance(x, (type, types.ModuleType, str, bytes, int, float)):
            continue
        seen.add(id(x))
        if isinstance(x, SECRET):
            found.append(type(x).__name__)
            continue
        if isinstance(x, np.ndarray) and x.shape[-1:] == theta.shape[-1:] and any(np.array_equal(row, t) for row in np.atleast_2d(x) for t in theta):
            found.append("values of θ")
        if isinstance(x, types.FunctionType):  # its data, not the globals of its module
            todo += [x.__defaults__, x.__kwdefaults__, x.__closure__, x.__dict__]
        else:
            todo += gc.get_referents(x)
    return found


@pytest.mark.parametrize("spec", [UCB, TS, "known_theta"], ids=str)
def test_no_true_model_in_reach(monkeypatch, spec):
    cfg, kept = scenario(rounds=3), []
    model = make_outcomes(cfg, SeedManager(cfg.seed))
    theta = np.array([model.theta.theta(t) for t in range(1, 4)])

    class Watched:
        """The policy, checked before every decision and after every feedback."""

        def __init__(self, *args):
            self.inner, self.found = make_plan_policy(*args), []
            kept.append(self)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def plan(self, problem):
            out = self.inner.plan(problem)
            self.found += leaks(self.inner, theta)
            return out

        def update(self, feedback):
            self.inner.update(feedback)
            self.found += leaks([self.inner, feedback], theta)

    monkeypatch.setattr(episode, "make_plan_policy", Watched)
    run_episode(cfg, MemorySink(), policy=spec)
    (w,) = kept
    assert w.inner.last is not None
    if spec == "known_theta":
        assert "OutcomeModel" in w.found  # the only one that reads it, and the search sees it
        return
    assert w.found == []
    for secret in (model, theta[0].copy(), lambda m=model: m, {"x": [SeedManager(0)]}):
        w.inner.learner.leak = secret
        assert leaks(w.inner, theta)


def test_same_oracle_for_the_comparison():
    policy = make_plan_policy(UCB, scenario(), SeedManager(0))
    assert isinstance(policy.oracle, GreedyOracle)
