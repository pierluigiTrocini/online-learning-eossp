"""Steps D1-D3: delayed feedback, non-stationarity and emergency in the abstract experiments."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.env import TaskDelay
from eosol.online.runner import run_experiment, run_seed
from eosol.seeding import SeedManager

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")


def small(n_rounds=12, **kw) -> OnlineConfig:
    raw = BASE.model_dump()
    raw["instance"].update(n_rounds=n_rounds, arrivals_per_round=10)
    return OnlineConfig.model_validate({**raw, **kw})


# --- D1: delay ---------------------------------------------------------------------------


def test_delay_is_uniform_and_depends_only_on_the_task():
    d = TaskDelay(SeedManager(0), 3)
    x = [d(f"s|t|{n}") for n in range(4000)]
    assert set(x) == {0, 1, 2, 3} and np.bincount(x) == pytest.approx([1000] * 4, rel=0.12)
    again = TaskDelay(SeedManager(0, {"policy": 4, "clouds": 5}), 3)
    assert x == [again(f"s|t|{n}") for n in range(4000)]


def test_no_delay_gives_the_results_of_the_minimal_version():
    assert run_seed(small(max_delay_rounds=0), 0, Counter())[0] == run_seed(small(), 0, Counter())[0]


def test_delay_creates_duplicates():
    """With outcomes in flight a served target can be chosen again: worth 0, but it uses resources."""
    now, late = (run_experiment(small(max_delay_rounds=d), [0, 1]).rows for d in (0, 3))
    assert sum(r["n_duplicates"] for r in now) == 0 < sum(r["n_duplicates"] for r in late)
