"""Step M3.5: tuning of the learners."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eosol.config.models import MilpSpec
from eosol.online.config import load_online_config
from eosol.online.runner import run_experiment
from eosol.online.tuning import choose, final_regrets, grid, tuning_config

ROOT = Path(__file__).parents[2]
BASE = load_online_config(ROOT / "configs" / "online" / "synthetic_small.yaml")  # results on the seeds 0-19


def test_the_grid():
    specs = grid()
    assert len(specs) == 25 and len({x.label for x in specs}) == 25
    assert [x.label for x in grid([20, None], [0.1])] == ["ucb_w20_xi0.1", "ucb_wnone_xi0.1", "ts_w20", "ts_wnone"]


def test_tuning_seeds_are_not_those_of_the_results():
    with pytest.raises(ValueError, match=r"\[18, 19\]"):
        tuning_config(BASE, grid(), range(18, 30))
    cfg = tuning_config(BASE.model_copy(update={"oracle": MilpSpec()}), grid(), range(20, 30))
    assert cfg.oracle.kind == "greedy" and len(cfg.learners) == 25 and cfg.instance == BASE.instance
    with pytest.raises(ValueError, match="at least 8"):
        tuning_config(BASE.model_copy(update={"max_delay_rounds": 3}), grid([6]), range(20, 30))


def _values(table, noise=(-1.0, 1.0)):
    """label -> regret of two seeds."""
    return {k: v + np.array(noise) for k, v in table.items()}


def test_choice_by_hand():
    specs = grid([20, 40, 80], [0.1, 0.2, 0.5])[:9]
    n = lambda w, xi: f"ucb_w{w}_xi{xi}"  # noqa: E731
    a, b = ({x.label: 50.0 for x in specs} for _ in range(2))
    a.update({n(40, 0.2): 10.0, n(20, 0.1): 5.0})
    b.update({n(40, 0.2): 20.0, n(20, 0.1): 30.0})
    c = choose(specs, [_values(a), _values(b)])
    assert (c.best, c.score, c.edges) == (n(40, 0.2), 15.0, ())
    assert c.stderr == pytest.approx(1.0)
    assert c.excess[n(20, 0.1)] == pytest.approx((2.5, 0.0)) and c.excess[c.best] == (0.0, 0.0)  # paired: the noise of the seeds cancels
    assert set(c.neighbours) == {n(20, 0.2), n(80, 0.2), n(40, 0.1), n(40, 0.5)}
    # relative to the best of each environment: (10/5 + 20/20)/2 = 1.5 against (5/5 + 30/20)/2 = 1.25
    assert c.best_equal_weight == n(20, 0.1)


@pytest.mark.parametrize("best, edges", [("ucb_w20_xi0.1", ("window", "xi")), ("ucb_wnone_xi0.2", ("window",)), ("ucb_w40_xi0.5", ("xi",)), ("ucb_w40_xi0.2", ())])
def test_edges_of_the_grid(best, edges):
    specs = grid([20, 40, None], [0.1, 0.2, 0.5])[:9]
    assert choose(specs, [_values({x.label: 1.0 + (x.label != best) for x in specs}, (0, 0))]).edges == edges


def test_one_value_is_not_an_edge_and_negative_regret_has_no_ratio():
    c = choose(grid([None], [0.1, 0.2, 0.5])[:3], [_values({"ucb_wnone_xi0.1": 1.0, "ucb_wnone_xi0.2": -3.0, "ucb_wnone_xi0.5": 2.0})])
    assert (c.best, c.edges, c.best_equal_weight) == ("ucb_wnone_xi0.2", (), None)


def test_command(tmp_path):
    """Tables and choice agree with the experiment run on its own."""
    paths = []
    for name, extra in (("a", ""), ("b", "nonstationarity: {theta: piecewise, n_changes: 1}\n")):
        text = (ROOT / "configs/online/synthetic_small.yaml").read_text().replace("n_rounds: 200", "n_rounds: 12").replace("arrivals_per_round: 24", "arrivals_per_round: 8")
        paths.append(tmp_path / f"{name}.yaml")
        paths[-1].write_text(text.replace("name: synthetic_small", f"name: {name}") + extra)
    cmd = [sys.executable, str(ROOT / "scripts/tune_learners.py"), "--configs", *map(str, paths), "--seeds", "2", "--windows", "4", "none", "--xis", "0.1", "1.5", "--out", str(tmp_path / "out")]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "WARNING" in out  # two values per parameter: always at the edge
    rows = list(csv.DictReader((tmp_path / "out/tuning.csv").open()))
    assert len(rows) == 2 * 6 and len(list(csv.DictReader((tmp_path / "out/seeds.csv").open()))) == 2 * 6 * 2
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    values = [final_regrets(run_experiment(tuning_config(load_online_config(x), grid([4, None], [0.1, 1.5]), [1000, 1001]), [1000, 1001]))["pseudo_regret"] for x in paths]
    ucb = [k for k in values[0] if k.startswith("ucb")]
    best = min(ucb, key=lambda k: sum(v[k].mean() for v in values))
    assert summary["choices"]["ucb"]["pseudo_regret"]["best"] == best and summary["seeds"] == [1000, 1001]
    assert float(rows[0]["pseudo_regret_mean"]) == pytest.approx(values[0]["ucb_w4_xi0.1"].mean(), rel=1e-4)
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode == 2 and "already holds" in again.stderr
    overlap = subprocess.run([*cmd[:-1], str(tmp_path / "other"), "--first-seed", "19"], capture_output=True, text=True)
    assert overlap.returncode == 2 and "[19]" in overlap.stderr and not (tmp_path / "other").exists()
