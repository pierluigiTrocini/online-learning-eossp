"""Step M1.3: targets lost after a failed attempt."""

import sys
from pathlib import Path

import numpy as np

from eosol.core.platform import SatelliteParams
from eosol.core.tasks import make_round_tasks
from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.in_flight import Attempt, LostTargets, lost_targets
from eosol.online.instance import Instance, InstanceMeta, Targets

ROOT = Path(__file__).parents[2]


def by_hand(rounds_of_target, deadlines, n_rounds=8) -> Instance:
    """Π = 1000 s; target i has one task in each of the given rounds."""
    from problems import SLEW

    ids, rounds = tuple(f"t{i}" for i in range(len(deadlines))), []
    for t in range(1, n_rounds + 1):
        i = [i for i, r in enumerate(rounds_of_target) if t in r]
        rounds.append(make_round_tasks(["s"], ids, [0] * len(i), i, [(t - 1) * 1000 + 100 * x for x in i], [10.0] * len(i), [0.0] * len(i), [[0.0, 0.0, 1.0]] * len(i)))
    size = len(ids)
    tg = Targets(ids, np.zeros(size, dtype=int), np.ones(size), np.zeros(size), np.array(deadlines, dtype=float))
    meta = InstanceMeta("by_hand", "synthetic", 0, n_rounds, 1000.0, 1, 10.0, "local_flat")
    return Instance(meta, (SatelliteParams("s", SLEW, 0.1, 30.0, 30.0),), np.full((1, n_rounds), 5.0), np.full((1, n_rounds), 1e5), tg, tuple(rounds)).validate()


def test_classification_of_the_lost_targets():
    """Every target is tried in round 1 and its outcome arrives at round 4 (δ = 2)."""
    cases = [  # rounds with a task, deadline, expected class
        ((1,), 2500.0, "expired"),
        ((1, 2), 3000.0, "expired visible"),  # b = (r − 1)Π: nothing can start any more
        ((1,), 5000.0, "no_retry"),
        ((1, 3), 5000.0, "no_retry visible"),
        ((1, 4), 5000.0, None),  # available again in round 4
        ((1,), 9000.0, None),  # deadline beyond the horizon
        ((1,), 2500.0, None),  # served, below
    ]
    inst = by_hand([c[0] for c in cases], [c[1] for c in cases])
    out = lost_targets(inst, [Attempt(1, i, i == 6, 4) for i in range(7)])
    assert out == LostTargets(expired=2, expired_visible=1, no_retry=2, no_retry_visible=1)


def test_only_the_last_attempt_counts():
    inst = by_hand([(1, 2, 3)], [4500.0])
    assert lost_targets(inst, [Attempt(1, 0, False, 2), Attempt(3, 0, False, 4)]) == LostTargets(no_retry=1)
    assert lost_targets(inst, [Attempt(1, 0, True, 4), Attempt(2, 0, False, 3)]) == LostTargets()


def test_comparison_of_the_two_rules(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    sys.modules.pop("compare_in_flight", None)
    from compare_in_flight import run_one_seed, summarize

    raw = load_online_config(ROOT / "configs/online/synthetic_full.yaml").model_dump()
    raw["instance"].update(n_rounds=15)
    raw["nonstationarity"]["priority_events"] = []
    cfg = OnlineConfig.model_validate({**raw, "learners": [{"kind": "priority"}]})
    rows = run_one_seed(cfg, 0) + run_one_seed(cfg, 1)
    s = summarize(rows)
    assert list(s) == ["known_theta", "priority"] and len(rows) == 8
    for name, x in s.items():
        assert x["excluded"]["duplicates_per_round"]["mean"] == 0 < x["allowed"]["duplicates_per_round"]["mean"]
        gain = [sum((1 if r["rule"] == "excluded" else -1) * r["reward"] for r in rows if (r["learner"], r["seed"]) == (name, k)) for k in (0, 1)]
        assert x["excluded_minus_allowed"]["reward"] == dict(mean=round(np.mean(gain), 4), stderr=round(np.std(gain, ddof=1) / np.sqrt(2), 4))
