"""Step M7.4: tables of finished experiments."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from problems import specs

from eosol.config.models import MilpSpec
from eosol.online.config import load_online_config
from eosol.online.report import Run, compare, load_run, markdown, paired_table, ranking, summary_table, swaps
from eosol.online.runner import run_experiment, write_results

ROOT = Path(__file__).parents[2]
BASE = load_online_config(ROOT / "configs" / "online" / "synthetic_small.yaml").model_copy(update={"learners": specs("ucb", "thompson", "random")})


def by_hand(regret, oracle=None, seeds=(0, 1), **kw):
    """Run with the given trajectory regrets per learner and seed; the reward is 100 minus the regret."""
    pseudo = {"known_theta": np.zeros(2), **{k: np.array(v, dtype=float) for k, v in regret.items()}}
    totals = dict(reward={k: 100 - v for k, v in pseudo.items()}, pseudo_regret=pseudo, per_round_regret={k: 2 * v for k, v in pseudo.items()})
    return Run(Path("x"), BASE.model_copy(update={**({"oracle": oracle} if oracle else {}), **kw}), seeds, totals, None)


A = by_hand(dict(ucb=[10, 14], thompson=[12, 15], random=[50, 60]), MilpSpec())
B = by_hand(dict(ucb=[11, 15], thompson=[14, 8], random=[50, 60]))


def test_paired_difference_by_hand():
    assert compare(A, "pseudo_regret", "thompson", "ucb") == dict(mean=1.5, stderr=pytest.approx(0.5), better=0, n_seeds=2)
    assert compare(A, "reward", "ucb", "thompson")["better"] == 2  # a larger reward is better
    rows = paired_table([A], "ucb")
    assert {(r["learner"], r["metric"]) for r in rows} == {(n, m) for n in ("thompson", "random") for m in ("reward", "pseudo_regret", "per_round_regret")}
    first = summary_table([A])[1]
    assert (first["learner"], first["oracle"], first["pseudo_regret_mean"], first["reward_mean"], first["pseudo_regret_stderr"]) == ("ucb", "milp", 12, 88, pytest.approx(2))


def test_order_and_swaps():
    assert ranking(A) == ranking(A, "reward") == ["ucb", "thompson", "random"] and ranking(B) == ["thompson", "ucb", "random"]
    swap, = swaps(A, B)
    assert swap["pair"] == ("ucb", "thompson") and (swap["a"]["mean"], swap["b"]["mean"]) == (-1.5, 2.0)
    assert swaps(A, A) == []
    text = markdown([A], [B], [B], "ucb")
    assert "With greedy thompson comes before ucb. ucb minus thompson: -1.5 ± 0.5 with milp, +2.0 ± 5.0 with greedy." in text
    assert "| thompson | 86.5 ± 1.5 | 13.5 ± 1.5 | 27.0 ± 3.0 | +1.5 ± 0.5 (0/2) | +3.0 ± 1.0 (0/2) |" in text


def test_different_experiments_are_not_compared():
    with pytest.raises(ValueError, match="different seeds"):
        swaps(A, by_hand(dict(ucb=[1, 1], thompson=[1, 1], random=[1, 1]), seeds=(0, 2)))
    with pytest.raises(ValueError, match="more than the oracle"):
        swaps(A, by_hand(dict(ucb=[1, 1], thompson=[1, 1], random=[1, 1]), max_delay_rounds=1))


def test_from_the_experiment_to_the_tables(tmp_path):
    inst = BASE.instance.model_copy(update={"n_rounds": 5, "arrivals_per_round": 4})
    results = {}
    for name, kw in (("exact", {"oracle": MilpSpec(time_limit_s=30)}), ("greedy", {})):
        cfg = BASE.model_copy(update={"instance": inst, "name": name, **kw})
        results[name] = run_experiment(cfg, [0, 1])
        write_results(results[name], tmp_path / name)
    run = load_run(tmp_path / "exact")
    s = results["exact"].summary()
    for n in run.learners:
        for m in ("reward", "pseudo_regret", "per_round_regret"):
            assert run.totals[m][n].mean() == pytest.approx(s["learners"][n][m]["mean"], abs=1e-6)
    assert run.optimality == s["optimality"] and load_run(tmp_path / "greedy").optimality is None
    cmd = [sys.executable, str(ROOT / "scripts/summarize_experiments.py"), "--main", str(tmp_path / "exact"), "--greedy", str(tmp_path / "greedy"), "--sensitivity", str(tmp_path / "greedy"), "--base", "ucb", "--out", str(tmp_path / "out")]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "Problems not proven optimal: 0 of 40 plans" in out and (tmp_path / "out/summary.md").read_text().strip() == out.strip()
    assert len(list(csv.DictReader((tmp_path / "out/summary.csv").open()))) == 2 * 4  # the greedy run is not repeated
    lines = (tmp_path / "exact/rounds.csv").read_text().splitlines(keepends=True)
    (tmp_path / "exact/rounds.csv").write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="every round"):
        load_run(tmp_path / "exact")
