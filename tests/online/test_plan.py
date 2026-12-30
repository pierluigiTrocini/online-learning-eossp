"""Step B3 (plan 03, §5): transitions (A2), problem of the round and validator."""

import numpy as np
import pytest
from problems import SLEW, problem, random_problem, tilted

from eosol.core.plan import END, START, InfeasiblePlan, LastTask, Plan, find_violations, plan_consumption, validate_plan
from eosol.core.transitions import pointing_angle_deg, slew_time_s, transition_time_s


def _plan(prob, *paths):
    return Plan(tuple(tuple(prob.tasks.task_id[n] for n in path) for path in paths))


def _broken(prob, plan):
    return {v.constraint for v in find_violations(prob, plan)}


def test_slew_time():
    knee = SLEW.omega_max_deg_s**2 / SLEW.alpha_max_deg_s2
    assert slew_time_s(0.0, SLEW) == 0
    assert slew_time_s(knee, SLEW) == pytest.approx(2 * SLEW.omega_max_deg_s / SLEW.alpha_max_deg_s2)
    assert slew_time_s(knee * (1 + 1e-9), SLEW) == pytest.approx(float(slew_time_s(knee, SLEW)), abs=1e-6)  # continuous
    assert (np.diff(slew_time_s(np.linspace(0, 180, 2000), SLEW)) > 0).all()
    assert slew_time_s(90.0, SLEW) == pytest.approx(90 / 1.9 + 1.9 / 3.5)
    with_margin = SLEW.model_copy(update={"margin_s": 7.0})
    assert transition_time_s(3.0, with_margin) == 60.0


def test_angle_is_safe_at_the_ends():
    u = tilted(33.3)
    assert pointing_angle_deg(u * (1 + 1e-12), u) == 0 and pointing_angle_deg(-u, u) == 180
    assert pointing_angle_deg(tilted(-20), tilted(25)) == pytest.approx(45)


#: Two satellites; s0 at 100, 200, 300 s, s1 at 100 s on the target of the first task.
BASE = dict(sat=[0, 0, 0, 1], target=[0, 1, 2, 0], start=[100, 200, 300, 100], angle_deg=[0.0, 0.0, 0.0, 0.0])


def test_empty_and_valid_plans():
    prob = problem(**BASE)
    validate_plan(prob, Plan.empty(2))
    validate_plan(prob, _plan(prob, [0, 1, 2], []))


@pytest.mark.parametrize("change, paths, constraint", [
    ({}, ([3], []), "availability"),
    ({}, ([1, 0], []), "(10)"),
    ({"angle_deg": [0.0, 80.0, 0.0, 0.0]}, ([0, 1], []), "(A3)"),
    ({"last": [LastTask(60.0, tilted(0.0)), None]}, ([0], []), "(A5)"),
    ({}, ([0], [3]), "(9)"),
    ({"memory": 2.0}, ([0, 1, 2], []), "(12)"),
    ({"energy": 899.0}, ([0, 1, 2], []), "(13)"),
])
def test_one_violation_per_constraint(change, paths, constraint):
    prob = problem(**{**BASE, **change})
    assert _broken(prob, _plan(prob, *paths)) == {constraint}
    with pytest.raises(InfeasiblePlan, match=constraint.replace("(", r"\(").replace(")", r"\)")):
        validate_plan(prob, _plan(prob, *paths))


def test_unknown_task_wrong_size_and_all_violations_together():
    prob = problem(**{**BASE, "memory": 1.0, "energy": 100.0})
    assert _broken(prob, Plan((("s0|t0|999",), ()))) == {"availability"}
    assert _broken(prob, Plan(((),))) == {"availability"}
    assert _broken(prob, _plan(prob, [0, 1], [3])) == {"(9)", "(12)", "(13)"}


def test_slew_from_the_last_task_costs_time_but_no_energy():
    angle = 40.0
    free, busy = problem(**BASE), problem(**{**BASE, "last": [LastTask(0.0, tilted(angle)), None]})
    assert plan_consumption(free, 0, [0, 1]) == plan_consumption(busy, 0, [0, 1]) == (2.0, 600.0)
    needed = float(transition_time_s(slew_time_s(angle, SLEW), SLEW))
    for end, ok in ((100 - needed, True), (100 - needed + 0.01, False)):
        prob = problem(**{**BASE, "last": [LastTask(end, tilted(angle)), None]})
        assert (find_violations(prob, _plan(prob, [0], [])) == []) is ok


def test_margin_lengthens_transitions_only():
    slew = SLEW.model_copy(update={"margin_s": 45.0})
    prob = problem(**BASE, slew=slew)
    assert _broken(prob, _plan(prob, [0, 1], [])) == {"(A3)"}
    assert plan_consumption(prob, 0, [0, 2]) == (2.0, 600.0)


def test_arcs_agree_with_the_validator():
    """Every pair and every first task: in the graph if and only if the validator accepts it."""
    rng = np.random.default_rng(0)
    for _ in range(30):
        prob = random_problem(rng)
        prob = prob.__class__(**{**{k: v for k, v in vars(prob).items() if k != "index"}, "memory_budget": np.full(2, 99.0), "energy_budget": np.full(2, 1e9)})
        for j in range(2):
            a = prob.arcs(j)
            arcs = set(zip(a.tail.tolist(), a.head.tolist()))
            nodes = np.flatnonzero(prob.tasks.sat == j).tolist()
            assert (START, END) in arcs and {(n, END) for n in nodes} <= arcs and len(arcs) == len(a.tail)
            for n in nodes:
                ok_first = not find_violations(prob, _plan(prob, *([n] if i == j else [] for i in range(2))))
                assert ((START, n) in arcs) == ok_first
                for m in nodes:
                    broken = _broken(prob, _plan(prob, *([n, m] if i == j else [] for i in range(2)))) - {"(A5)", "(9)"}
                    assert ((n, m) in arcs) == (not broken)
