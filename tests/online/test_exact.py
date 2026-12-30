"""Steps D4-D6: exact oracle, α, upper bound of a round and clairvoyant bound."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from problems import problem, random_problem
from pydantic import ValidationError

from eosol.core.milp import MilpOracle
from eosol.core.oracles import EnumerationOracle, GreedyOracle, dp_upper_bound, plan_value
from eosol.core.plan import Plan, find_violations, validate_plan
from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.regret import EXACT_REFERENCE, alpha_regret
from eosol.online.runner import run_experiment, run_seed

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
