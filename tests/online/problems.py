"""Hand-made and random round problems shared by the tests."""

import numpy as np

from eosol.config.models import ReferenceLearner, Slew, ThompsonLearner, UcbLearner
from eosol.core.plan import LastTask, RoundProblem
from eosol.core.platform import SatelliteParams
from eosol.core.tasks import make_round_tasks
from eosol.online.instance import Instance, InstanceMeta, Targets

#: Learners without a window, by name.
SPECS = dict(
    thompson=ThompsonLearner(label="thompson", window=None), ucb=UcbLearner(label="ucb", window=None, xi=1.5),
    **{x: ReferenceLearner(kind=x) for x in ("priority_quality", "priority", "random")},
)


def specs(*names):
    return [SPECS[x] for x in names or SPECS]


#: ω²/α = 1.0286 deg; ΔS = 50 s.
SLEW = Slew(omega_max_deg_s=1.9, alpha_max_deg_s2=3.5, settle_s=50, margin_s=0)


def tilted(deg):
    """Unit vectors at ``deg`` from the vertical, in one plane."""
    a = np.radians(np.asarray(deg, dtype=float))
    return np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], axis=-1)


def problem(sat, target, start, angle_deg, memory=5.0, energy=1e5, last=None, slew=SLEW, priority=None, n_sat=None, cell=None, weight=None):
    """Problem with d_p = 10 s, M^I = 0.1 and E^I = E^M = 30 W; φ is the absolute angle."""
    n_sat = n_sat or max(sat, default=0) + 1
    names = [f"s{j}" for j in range(n_sat)]
    n = len(sat)
    tasks = make_round_tasks(names, [f"t{i}" for i in range(100)], sat, target, start, np.full(n, 10.0), np.abs(angle_deg), tilted(angle_deg))
    return RoundProblem(
        t=1, n_classes=4, satellites=tuple(SatelliteParams(x, slew, 0.1, 30.0, 30.0) for x in names),
        memory_budget=np.full(n_sat, float(memory)), energy_budget=np.full(n_sat, float(energy)),
        last=tuple(last or [None] * n_sat), tasks=tasks,
        cell=np.zeros(n, dtype=int) if cell is None else np.asarray(cell),
        priority=np.ones(n) if priority is None else np.asarray(priority, dtype=float), weight=weight,
    )


def random_problem(rng, n=11, n_sat=2):
    """Tiny problem in which time, targets, memory and energy all compete."""
    last = [LastTask(float(rng.integers(-60, 40)), tilted(rng.uniform(-45, 45))) if rng.uniform() < 0.5 else None for _ in range(n_sat)]
    seen, rows = set(), []
    while len(rows) < n:
        row = (int(rng.integers(n_sat)), int(rng.integers(6)), int(rng.integers(0, 60)) * 10)
        if row not in seen:
            seen.add(row)
            rows.append(row)
    sat, target, start = zip(*rows)
    return problem(sat, target, start, rng.uniform(-45, 45, n), memory=int(rng.integers(1, 5)), energy=rng.uniform(600, 3500), last=last, n_sat=n_sat)


def short_rounds(rng, n_rounds=2, n_targets=4, n_classes=1) -> Instance:
    """One satellite, Π = 200 s, five tasks per round close to the boundary of the rounds."""
    ref, h = problem([0], [0], [0], [0.0]), n_rounds
    names, rounds = [f"t{i}" for i in range(n_targets)], []
    for t in range(1, h + 1):
        start = np.sort(rng.choice(20, 5, replace=False)) * 10 + 200 * (t - 1)
        angle = rng.uniform(-45, 45, 5)
        rounds.append(make_round_tasks(["s0"], names, np.zeros(5, dtype=int), rng.integers(n_targets, size=5), start, np.full(5, 10.0), np.abs(angle), tilted(angle)))
    return Instance(
        InstanceMeta("short", "synthetic", 0, h, 200.0, n_classes, 10.0, "local_flat"), ref.satellites, np.full((1, h), 2.0),
        np.full((1, h), float(rng.choice([800.0, 1e5]))),
        Targets(tuple(names), np.arange(n_targets) % n_classes, rng.uniform(0.1, 1, n_targets), np.zeros(n_targets), np.full(n_targets, np.inf)), tuple(rounds),
    ).validate()
