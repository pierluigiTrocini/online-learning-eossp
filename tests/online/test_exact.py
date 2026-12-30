"""Steps D4-D6: exact oracle, α, upper bound of a round and clairvoyant bound."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from problems import problem, random_problem, tilted
from pydantic import ValidationError

from eosol.core.milp import MilpOracle
from eosol.core.oracles import EnumerationOracle, GreedyOracle, dp_upper_bound, plan_value
from eosol.core.outcomes import OutcomeModel
from eosol.core.plan import InfeasiblePlan, Plan, find_violations, validate_plan
from eosol.core.tasks import make_round_tasks
from eosol.core.theta import StationaryTheta, make_theta
from eosol.online.clairvoyant import clairvoyant
from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.env import OnlineEnv
from eosol.online.instance import Instance, InstanceMeta, Targets
from eosol.online.regret import EXACT_REFERENCE, alpha_regret
from eosol.online.runner import run_experiment, run_seed
from eosol.online.synthetic import generate_instance
from eosol.seeding import SeedManager

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")


def small(n_rounds=8, arrivals=5, **kw) -> OnlineConfig:
    raw = BASE.model_dump()
    raw["instance"].update(n_rounds=n_rounds, arrivals_per_round=arrivals)
    return OnlineConfig.model_validate({**raw, "learners": ["thompson", "priority"], **kw})


# --- D4: exact oracle of a round ---------------------------------------------------------


@pytest.mark.parametrize("energy_factor", [1, 20])  # (13) active: every arc; (13) loose: waiting chain
def test_milp_equals_the_enumeration(energy_factor):
    rng, milp = np.random.default_rng(11), MilpOracle(20)
    for _ in range(80):
        prob = random_problem(rng)
        prob = replace(prob, energy_budget=prob.energy_budget * energy_factor)
        s = rng.uniform(-0.2, 1, len(prob))
        res = milp.solve_full(s, prob)
        validate_plan(prob, res.plan)
        assert res.optimal and res.value == pytest.approx(plan_value(s, prob, EnumerationOracle().solve(s, prob)), abs=1e-6)
        assert plan_value(s, prob, GreedyOracle().solve(s, prob)) <= res.value + 1e-9 <= res.bound + 2e-9
    assert (milp.n_solved, milp.n_unproven) == (80, 0)


def test_milp_on_empty_and_worthless_problems():
    empty = problem([], [], [], [], n_sat=2)
    assert MilpOracle().solve(np.empty(0), empty) == Plan.empty(2)
    prob = problem([0, 0], [0, 1], [0, 200], [0.0, 0.0])
    assert MilpOracle().solve(np.array([0.0, -1.0]), prob) == Plan.empty(1)


def test_a_stopped_solver_still_gives_a_plan_and_a_bound():
    rng = np.random.default_rng(5)
    n = 300
    prob = problem(rng.integers(2, size=n), rng.integers(60, size=n), 5 * np.arange(n), rng.uniform(-45, 45, n), n_sat=2)
    s = rng.uniform(0.1, 1, n)
    res = MilpOracle(time_limit_s=1e-3).solve_full(s, prob)
    validate_plan(prob, res.plan)
    assert not res.optimal and res.bound >= res.value >= plan_value(s, prob, GreedyOracle().solve(s, prob))


def test_alpha_and_alpha_regret():
    res = run_experiment(small(exact={"alpha_rounds": 4, "reference": True}), [0, 1])
    summary = res.summary()["exact"]
    assert summary["alpha"]["n_rounds"] == 8 and 0 < summary["alpha"]["min"] <= summary["alpha"]["mean"] <= 1
    assert summary["alpha"]["n_not_proven"] == summary["reference_not_proven"] == 0
    total = {n: sum(r["mean_reward"] for r in res.rows if r["learner"] == n and r["seed"] == 0) for n in (EXACT_REFERENCE, "priority")}
    assert alpha_regret(res.rows, "priority", 0.5)[0] == pytest.approx(0.5 * total[EXACT_REFERENCE] - total["priority"])
    assert set(summary["alpha_regret"]) == {"known_theta", "thompson", "priority"}


def test_rounds_not_proven_optimal_do_not_enter_alpha():
    res = run_experiment(small(arrivals=24, exact={"alpha_rounds": 2, "time_limit_s": 1e-3}), [0])
    a, samples = res.summary()["exact"]["alpha"], res.per_seed[0]["alpha"]
    assert (a["min"], a["n_rounds"], a["n_not_proven"]) == (None, 0, 2) and 0 < a["lower_bound_not_proven"] <= 1
    assert all(x["greedy"] <= x["bound"] <= x["dp"] for x in samples)


def test_exact_comparisons_do_not_change_the_learners():
    plain, _ = run_seed(small(), 0, Counter())
    compared, _ = run_seed(small(exact={"alpha_rounds": 2, "reference": True}), 0, Counter())
    assert [r for r in compared if r["learner"] != EXACT_REFERENCE] == plain


@pytest.mark.parametrize("exact", [{"reference": True}, {"alpha_rounds": 9}])
def test_exact_section_is_checked(exact):
    with pytest.raises(ValidationError):
        small(exact=exact)


# --- D5: dynamic programming per satellite -----------------------------------------------


def test_dp_is_above_the_optimum():
    rng, milp = np.random.default_rng(12), MilpOracle(20)
    for _ in range(80):
        prob = random_problem(rng)
        s = rng.uniform(-0.2, 1, len(prob))
        value, paths = dp_upper_bound(s, prob)
        assert value >= milp.solve_full(s, prob).value - 1e-6
        assert value == pytest.approx(sum(s[prob.index[x]] for path in paths for x in path))
        broken = {v.constraint for v in find_violations(prob, Plan(tuple(map(tuple, paths))))}
        assert broken <= {"(9)", "(12)", "(13)"}


def test_dp_is_exact_without_coupling():
    """One satellite, distinct targets and ample budgets: the bound is the optimum."""
    rng = np.random.default_rng(13)
    for _ in range(40):
        prob = problem([0] * 10, range(10), 10 * rng.choice(60, 10, replace=False), rng.uniform(-45, 45, 10), memory=100, energy=1e9)
        s = rng.uniform(-0.2, 1, 10)
        assert dp_upper_bound(s, prob)[0] == pytest.approx(plan_value(s, prob, EnumerationOracle().solve(s, prob)), abs=1e-9)


def test_dp_on_an_empty_problem():
    assert dp_upper_bound(np.empty(0), problem([], [], [], [], n_sat=2)) == (0.0, [[], []])


# --- D6: clairvoyant bound ---------------------------------------------------------------


def true_model(cfg: OnlineConfig, seeds: SeedManager) -> OutcomeModel:
    return OutcomeModel(cfg.outcomes, seeds, make_theta(cfg.outcomes, cfg.nonstationarity, seeds, cfg.instance.n_classes, cfg.instance.n_rounds))


@pytest.mark.parametrize("extra", [{}, {"max_delay_rounds": 2, "nonstationarity": {"theta": "piecewise", "n_changes": 2, "energy_final_fraction": 0.5}, "emergency": {"rounds": [3]}}])
def test_no_learner_exceeds_the_clairvoyant(extra):
    res = run_experiment(small(learners=["thompson", "ucb", "priority_quality", "random"], exact={"clairvoyant": True}, **extra), range(4))
    for s in res.per_seed:
        assert s["clairvoyant"]["optimal"]
        for name in {r["learner"] for r in res.rows}:
            gained = sum(r["reward"] for r in res.rows if (r["seed"], r["learner"]) == (s["seed"], name) and r["controlled"])
            assert gained <= s["clairvoyant"]["bound"] + 1e-5
    assert res.summary()["exact"]["clairvoyant_regret"]["known_theta"]["mean"] >= 0


@pytest.mark.parametrize("energy", [1e5, 700.0])  # loose and binding (13)
def test_clairvoyant_plans_run_in_the_environment(energy):
    """Executed round by round, the plans are feasible and collect exactly V*_H."""
    cfg, seeds = small(), SeedManager(3)
    inst, model = generate_instance(cfg.instance, seeds), true_model(cfg, seeds)
    inst = replace(inst, energy_budget=np.full_like(inst.energy_budget, energy))
    best, env, total = clairvoyant(inst, model), OnlineEnv(inst, model), 0.0
    for t, plan in enumerate(best.plans, start=1):
        env.deliver(t)
        env.problem(t)
        r = env.execute(plan)
        assert r.n_duplicates == 0 and r.n_successes == r.n_tasks
        total += r.reward
    assert best.optimal and total == pytest.approx(best.value, abs=1e-6) and total == pytest.approx(best.bound, abs=1e-4) and total > 0


def test_clairvoyant_equals_a_search_over_two_rounds():
    """Transitions between rounds, budgets per round and one success per target, by enumeration."""
    rng = np.random.default_rng(8)
    for k in range(25):
        inst = two_rounds(rng)
        cfg, seeds = small(), SeedManager(k)
        model = OutcomeModel(cfg.outcomes, seeds, StationaryTheta(np.full(1, 0.8)))
        best = 0.0
        ids = [p.task_id.tolist() for p in inst.rounds]
        for a in subsets(ids[0]):
            for b in subsets(ids[1]):
                best = max(best, replay(inst, model, [a, b]))
        res = clairvoyant(inst, model)
        assert res.optimal and res.value == pytest.approx(best, abs=1e-6)


def subsets(ids):
    return [tuple(x for n, x in enumerate(ids) if mask >> n & 1) for mask in range(2 ** len(ids))]


def replay(inst, model, plans) -> float:
    """Reward of the plans, or -1 when one of them is infeasible. Served targets stay visible."""
    env, total = OnlineEnv(inst, model, delay=lambda x: 5, allow_in_flight=True), 0.0
    for t, ids in enumerate(plans, start=1):
        env.deliver(t)
        env.problem(t)
        try:
            total += env.execute(Plan((ids,))).reward
        except InfeasiblePlan:
            return -1.0
    return total


def two_rounds(rng) -> Instance:
    """One satellite, Π = 200 s, five tasks per round close to the boundary of the rounds."""
    ref = problem([0], [0], [0], [0.0])
    names, rounds = [f"t{i}" for i in range(4)], []
    for t in (1, 2):
        start = np.sort(rng.choice(20, 5, replace=False)) * 10 + 200 * (t - 1)
        angle = rng.uniform(-45, 45, 5)
        rounds.append(make_round_tasks(["s0"], names, np.zeros(5, dtype=int), rng.integers(4, size=5), start, np.full(5, 10.0), np.abs(angle), tilted(angle)))
    return Instance(
        InstanceMeta("two", "synthetic", 0, 2, 200.0, 1, 10.0, "local_flat"), ref.satellites, np.full((1, 2), 2.0),
        np.full((1, 2), float(rng.choice([800.0, 1e5]))), Targets(tuple(names), np.zeros(4, dtype=int), rng.uniform(0.1, 1, 4), np.zeros(4), np.full(4, np.inf)), tuple(rounds),
    ).validate()
