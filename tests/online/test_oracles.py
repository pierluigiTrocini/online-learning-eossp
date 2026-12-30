"""Step B4 (plan 03, §6): greedy oracle against complete enumeration."""

import numpy as np
import pytest
from problems import problem, random_problem

from eosol.core.oracles import EnumerationOracle, GreedyOracle, plan_value, quick_upper_bound
from eosol.core.plan import Plan, find_violations, plan_consumption, validate_plan

GREEDY, EXACT = GreedyOracle(), EnumerationOracle()


def test_greedy_is_feasible_and_never_above_the_optimum(record_property):
    rng, ratios = np.random.default_rng(1), []
    for _ in range(300):
        prob = random_problem(rng)
        s = rng.uniform(-0.2, 1, len(prob))
        greedy, exact = GREEDY.solve(s, prob), EXACT.solve(s, prob)
        validate_plan(prob, greedy)
        validate_plan(prob, exact)
        g, e = plan_value(s, prob, greedy), plan_value(s, prob, exact)
        assert 0 <= g <= e + 1e-12
        assert all(s[prob.index[x]] > 0 for x in greedy.task_ids)
        ratios.append(g / e if e > 0 else 1.0)
    print(f"greedy / optimum: mean {np.mean(ratios):.3f}, min {np.min(ratios):.3f}")  # information, no threshold


def test_greedy_leaves_no_task_that_would_fit():
    """Maximal plan: after the greedy, no positive task can be appended to any path."""
    rng = np.random.default_rng(2)
    for _ in range(100):
        prob = random_problem(rng)
        s = rng.uniform(0.01, 1, len(prob))
        paths = [list(x) for x in GREEDY.solve(s, prob).paths]
        for n, x in enumerate(prob.tasks.task_id):
            j = prob.tasks.sat[n]
            if x not in paths[j]:
                longer = sorted([*paths[j], x], key=lambda y: prob.tasks.start_s[prob.index[y]])
                assert find_violations(prob, Plan(tuple(tuple(longer) if i == j else tuple(q) for i, q in enumerate(paths))))


def test_input_order_does_not_matter():
    rng = np.random.default_rng(3)
    for _ in range(50):
        prob = random_problem(rng)
        s = rng.integers(1, 4, len(prob)).astype(float)  # many ties
        perm = rng.permutation(len(prob))
        fields = {k: v for k, v in vars(prob).items() if k != "index"}
        shuffled = prob.__class__(**{**fields, "tasks": prob.tasks.take(perm), "cell": prob.cell[perm], "priority": prob.priority[perm]})
        assert GREEDY.solve(s, prob) == GREEDY.solve(s[perm], shuffled)


def test_no_task_and_non_positive_scores():
    empty = problem([], [], [], [], n_sat=2)
    assert GREEDY.solve(np.empty(0), empty) == EXACT.solve(np.empty(0), empty) == Plan.empty(2)
    prob = problem([0, 0], [0, 1], [0, 200], [0.0, 0.0])
    assert GREEDY.solve(np.array([0.0, -1.0]), prob) == Plan.empty(1)


@pytest.mark.parametrize("scores", [np.array([1.0]), np.array([1.0, np.nan])])
def test_bad_scores_are_an_error(scores):
    with pytest.raises(ValueError, match="scores"):
        GREEDY.solve(scores, problem([0, 0], [0, 1], [0, 200], [0.0, 0.0]))


def test_active_energy_budget():
    """Three tasks, the middle one 40° away: with a tight E^C its two slews do not fit."""
    args = dict(sat=[0, 0, 0], target=[0, 1, 2], start=[0, 200, 400], angle_deg=[0.0, 40.0, 0.0])
    scores = np.array([3.0, 1.0, 2.0])
    free = problem(**args)
    assert len(GREEDY.solve(scores, free).task_ids) == 3
    full = plan_consumption(free, 0, [0, 1, 2])[1]
    assert len(GREEDY.solve(scores, problem(**args, energy=full)).task_ids) == 3
    tight = problem(**args, energy=full - 1)
    assert GREEDY.solve(scores, tight).task_ids == ("s0|t0|0", "s0|t2|400")


# --- quick upper bound -------------------------------------------------------------------


def test_quick_bound_is_above_the_optimum():
    rng, tight = np.random.default_rng(21), 0
    for _ in range(80):
        prob = random_problem(rng)
        s = rng.uniform(-0.2, 1, len(prob))
        best, bound = plan_value(s, prob, EXACT.solve(s, prob)), quick_upper_bound(s, prob)
        assert bound >= best - 1e-9
        tight += bound <= best + 1e-9
        g = GREEDY.solve_full(s, prob)
        assert g.plan == GREEDY.solve(s, prob) and g.bound == pytest.approx(max(bound, g.value))
        assert 0 <= g.certified_ratio <= 1 and g.certified_ratio * best <= g.value + 1e-9
    assert 0 < tight < 80


def test_quick_bound_by_hand():
    """Two images of memory; the best two distinct targets are worth 0.9 and 0.5."""
    prob = problem([0] * 4, [0, 0, 1, 2], [0, 200, 400, 600], [0.0] * 4, memory=2.9)
    assert quick_upper_bound(np.array([0.9, 0.8, 0.5, 0.4]), prob) == pytest.approx(1.4)
    assert quick_upper_bound(np.array([-0.9, 0.0, -0.5, 0.4]), prob) == pytest.approx(0.4)


def test_quick_bound_of_worthless_problems():
    empty = problem([], [], [], [], n_sat=2)
    assert quick_upper_bound(np.empty(0), empty) == 0.0 and GREEDY.solve_full(np.empty(0), empty).certified_ratio == 1.0
    prob = problem([0, 0], [0, 1], [0, 200], [0.0, 0.0])
    assert quick_upper_bound(np.array([0.0, -1.0]), prob) == 0.0
