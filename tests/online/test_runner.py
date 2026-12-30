"""Step B8 (plan 03, §9): regret, runner, tables and figure."""

import csv
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from problems import short_rounds, specs

from eosol.config.models import Emergency, MilpSpec, NonStationarity, ThompsonLearner
from eosol.core.learners import KnownTheta, make_learner
from eosol.core.oracles import EnumerationOracle, GreedyOracle
from eosol.core.outcomes import OutcomeModel
from eosol.core.theta import StationaryTheta, draw_theta
from eosol.online.config import Exact, OnlineConfig, load_online_config
from eosol.online import plots
from eosol.online.plots import plot_regret
from eosol.online.regret import COLUMNS, cumulative, regret_rows, summarize
from eosol.online.runner import run_episode, run_experiment, run_seed, write_results
from eosol.online.synthetic import generate_instance
from eosol.seeding import SeedManager

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml").model_copy(update={"learners": specs()})


def small(**kw) -> OnlineConfig:
    """12 rounds and 10 arrivals per round."""
    return BASE.model_copy(update={"instance": BASE.instance.model_copy(update={"n_rounds": 12, "arrivals_per_round": 10}), **kw})


def test_scores_of_the_reference_have_zero_regret():
    """A learner that copies the scores of π* has regret and pseudo-regret exactly 0 in every round."""
    cfg, seeds = small(), SeedManager(0)
    inst = generate_instance(cfg.instance, seeds)
    model = OutcomeModel(cfg.outcomes, seeds, StationaryTheta(draw_theta(cfg.outcomes, seeds, 8)))

    class Copy(KnownTheta):
        name = "copy"

    ref, copy = (run_episode(inst, model, c(model), GreedyOracle()) for c in (KnownTheta, Copy))
    rows = regret_rows(0, "copy", copy, ref)
    assert len(rows) == 12 and all(r["regret"] == 0.0 and r["pseudo_regret"] == 0.0 for r in rows)
    assert sum(r["reward"] for r in rows) > 0


def test_same_seeds_same_tables(tmp_path):
    for name in ("a", "b"):
        write_results(run_experiment(small(), [0, 1]), tmp_path / name)
    for f in ("rounds.csv", "seeds.json", "config.yaml"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_a_learner_does_not_change_the_others():
    alone, _ = run_seed(small(learners=specs("thompson")), 0, Counter())
    together, _ = run_seed(small(learners=specs("random", "ucb", "thompson", "priority")), 0, Counter())
    assert [r for r in together if r["learner"] == "thompson"] == [r for r in alone if r["learner"] == "thompson"]


def test_uncontrolled_rounds_are_excluded():
    cfg, seeds = small(), SeedManager(0)
    model = OutcomeModel(cfg.outcomes, seeds, StationaryTheta(np.full(8, 0.5)))
    ref = run_episode(generate_instance(cfg.instance, seeds), model, KnownTheta(model), GreedyOracle())
    zero = [replace(r, reward=0.0, mean_reward=0.0, controlled=r.t != 3) for r in ref]
    rows = regret_rows(0, "x", zero, [replace(r, controlled=r.t != 3) for r in ref])
    assert rows[2]["regret"] == rows[2]["pseudo_regret"] == 0.0
    assert rows[1]["pseudo_regret"] == ref[1].mean_reward > 0
    with pytest.raises(ValueError, match="same rounds"):
        regret_rows(0, "x", zero, ref)


def test_cumulative_and_standard_error():
    rows = [dict(seed=s, learner="x", t=t, regret=float(s), pseudo_regret=0.0, per_round_regret=None, reward=1.0, n_visible=1, n_tasks=1, n_successes=1,
                 n_duplicates=0, memory_use=0.2, energy_use=0.1, certified_ratio=None) for s in (1, 3) for t in (1, 2)]
    assert cumulative(rows, "x", "regret").tolist() == [[1.0, 2.0], [3.0, 6.0]]
    assert summarize(rows)["x"]["regret"] == dict(mean=4.0, stderr=2.0)
    assert summarize(rows[:2])["x"]["regret"] == dict(mean=2.0, stderr=None) and summarize(rows)["x"]["per_round_regret"] is None


# --- regret per round --------------------------------------------------------------------

DELAYED = dict(max_delay_rounds=3, emergency=Emergency(rounds=[4, 9], urgent_share=0.6))


@pytest.mark.parametrize("allow_in_flight", [False, True])
def test_the_reference_has_no_regret_per_round(allow_in_flight):
    """Exactly 0 for π*, and 0 for everybody in the rounds of E."""
    res = run_experiment(small(allow_in_flight=allow_in_flight, **DELAYED), [0, 1])
    assert all(r["per_round_regret"] == 0.0 for r in res.rows if r["learner"] == "known_theta" or r["t"] in (4, 9))
    learners = res.summary()["learners"]
    assert learners["known_theta"]["per_round_regret"]["mean"] == 0 < learners["random"]["per_round_regret"]["mean"]


def test_regret_per_round_is_not_negative_with_an_exact_oracle():
    cfg, oracle, values = small(), EnumerationOracle(), {}
    for seed in range(12):
        seeds, inst = SeedManager(seed), short_rounds(np.random.default_rng(seed), n_rounds=8, n_targets=9, n_classes=3)
        model = OutcomeModel(cfg.outcomes, seeds, StationaryTheta(np.array([0.2, 0.5, 0.8])))
        for spec in cfg.learners:
            out = run_episode(inst, model, make_learner(spec, cfg.outcomes, 3, seeds), oracle, delay=lambda x: 2, benchmark=oracle)
            values.setdefault(spec.label, []).extend(r.per_round_regret for r in out)
    assert all(min(x) >= -1e-9 and max(x) > 0 for x in values.values())


def test_regret_per_round_changes_nothing_else():
    """Same plans, rewards and samples of α; the column is empty when it is off."""
    kw = dict(DELAYED, exact=Exact(alpha_rounds=4))  # rounds 3, 5, 8 and 10: none in E
    (on, info_on), (off, info_off) = (run_seed(small(per_round_regret=x, **kw), 0, Counter()) for x in (True, False))
    assert info_on == info_off and len(info_on["alpha"]) == 4
    assert all(r["per_round_regret"] is None for r in off)
    assert [{**r, "per_round_regret": None} for r in on] == off


def test_the_exact_oracle_runs_the_whole_experiment():
    """π* included: optimal plans, no negative regret per round, and exactly 0 for π*."""
    few = BASE.instance.model_copy(update={"n_rounds": 5, "arrivals_per_round": 4})
    cfg = small(learners=specs("ucb", "random"), oracle=MilpSpec(time_limit_s=30), instance=few, max_delay_rounds=1)
    res = run_experiment(cfg, [0])
    assert all(r["certified_ratio"] == 1.0 and r["per_round_regret"] >= -1e-6 for r in res.rows)
    assert all(r["per_round_regret"] == 0.0 for r in res.rows if r["learner"] == "known_theta")
    s = res.summary()
    assert s["reference"]["label"] == "known θ, milp oracle" and not any("greedy" in x or "α" in x for x in s["notes"])


def test_problems_not_proven_optimal_are_counted():
    """Plans of the learners and comparison plans x* separately; emergency rounds are not solved."""
    def run(limit, arrivals):
        inst = BASE.instance.model_copy(update={"n_rounds": 5, "arrivals_per_round": arrivals})
        return run_experiment(small(learners=specs("ucb", "random"), oracle=MilpSpec(time_limit_s=limit), instance=inst, emergency=Emergency(rounds=[2])), [0, 1])

    expected = dict(plans=2 * 4 * 3, plans_not_proven=0, comparisons=2 * 4 * 2, comparisons_not_proven=0)
    assert run(30, 4).summary()["optimality"] == expected
    res = run(1e-3, 24)
    o = res.summary()["optimality"]
    assert (o["plans"], o["comparisons"]) == (expected["plans"], expected["comparisons"])
    assert o["plans_not_proven"] == sum(r["controlled"] and r["certified_ratio"] < 1 for r in res.rows) > 0
    assert 0 < o["comparisons_not_proven"] <= o["comparisons"]
    greedy = run_experiment(small(learners=specs("ucb")), [0])
    assert "optimality" not in greedy.summary() and "oracle" not in greedy.per_seed[0]


def test_a_label_does_not_change_the_results():
    """Two learners of one kind in the same experiment, and random numbers that ignore the label."""
    a, b = ThompsonLearner(label="a", window=8), ThompsonLearner(label="b", window=8)
    rows, _ = run_seed(small(learners=[a, b, ThompsonLearner(label="c", window=None)]), 0, Counter())
    of = lambda x: [{**r, "learner": ""} for r in rows if r["learner"] == x]  # noqa: E731
    assert of("a") == of("b") != of("c")


def test_learners_without_a_window_are_reported():
    change = NonStationarity(theta="piecewise", n_changes=2)
    learners = [*specs("ucb", "random"), ThompsonLearner(label="ts8", window=8)]
    note, = [x for x in run_experiment(small(learners=learners, nonstationarity=change), [0]).summary()["notes"] if "no window" in x]
    assert note.endswith(": ucb.")


def test_certified_ratio():
    """In (0, 1] in the rounds of the learner, empty in those of the emergency channel."""
    res = run_experiment(small(**DELAYED), [0])
    assert all((r["certified_ratio"] is None) == (r["t"] in (4, 9)) for r in res.rows)
    x = [r["certified_ratio"] for r in res.rows if r["learner"] == "ucb" and r["controlled"]]
    assert 0 < min(x) <= max(x) <= 1
    assert res.summary()["learners"]["ucb"]["certified_ratio"] == dict(mean=round(float(np.mean(x)), 6), min=round(min(x), 6))


@pytest.mark.parametrize("seeds, learners", [([0, 1], None), ([4], specs("priority"))])
def test_tiny_experiment_end_to_end(tmp_path, seeds, learners):
    cfg = small(**({"learners": learners} if learners else {}))
    res = run_experiment(cfg, seeds, tmp_path / "instances")
    summary = write_results(res, tmp_path)
    figures = plot_regret(res, tmp_path)
    with (tmp_path / "rounds.csv").open() as f:
        table = list(csv.DictReader(f))
    names = ["known_theta", *(x.label for x in cfg.learners)]
    assert tuple(table[0]) == COLUMNS and len(table) == len(seeds) * 12 * len(names)
    assert list(summary["learners"]) == names and summary["learners"]["known_theta"]["regret"]["mean"] == 0
    assert max(s["max_memory_use"] for s in summary["learners"].values()) <= 1
    assert [f.name for f in figures] == ["regret.png"] + ["regret_learning.png"] * (learners is None)  # specs(): two learn, three do not
    assert all(f.stat().st_size > 10_000 for f in figures)
    assert OnlineConfig.model_validate(__import__("yaml").safe_load((tmp_path / "config.yaml").read_text())) == cfg
    assert set(json.loads((tmp_path / "meta.json").read_text())) == {"git_commit", "git_dirty", "versions", "seeds"}
    assert len(list((tmp_path / "instances").iterdir())) == len(seeds)


@pytest.mark.parametrize("per_round", [True, False])
def test_what_the_figures_show(tmp_path, monkeypatch, per_round):
    """Both regrets on one scale, with the values of the tables; only the first when the other is not computed."""
    figures = []
    monkeypatch.setattr(plots.Figure, "savefig", lambda self, path, **kw: figures.append(self))
    res = run_experiment(small(per_round_regret=per_round, learners=specs("ucb", "random")), [0, 1])
    plot_regret(res, tmp_path)
    columns = ["pseudo_regret", "per_round_regret"][: 1 + per_round]
    for fig, names in zip(figures, (["ucb", "random"], ["ucb"]), strict=True):
        assert len(fig.axes) == len(columns) and len({ax.get_ylim() for ax in fig.axes}) == 1
        for ax, column in zip(fig.axes, columns):
            zero, *curves = ax.get_lines()
            assert set(zero.get_ydata()) == {0} and ax.get_ylim()[0] < 0 < ax.get_ylim()[1]
            assert [c.get_label() for c in curves] == names
            for c in curves:
                assert c.get_ydata() == pytest.approx(cumulative(res.rows, c.get_label(), column).mean(axis=0))


def test_low_competition_is_reported():
    few = small(learners=specs("priority"))
    few = few.model_copy(update={"instance": few.instance.model_copy(update={"arrivals_per_round": 4})})
    assert "below 3" in run_experiment(few, [0]).summary()["competition_ratio"]["warning"]
    assert run_experiment(small(learners=specs("priority")), [0]).summary()["competition_ratio"]["warning"] is None


def test_command_runs_without_bsk_rl(tmp_path):
    """The whole command, from the YAML to the figure, with BSK-RL and Basilisk blocked."""
    root = Path(__file__).parents[2]
    (tmp_path / "tiny.yaml").write_text((root / "configs/online/synthetic_small.yaml").read_text().replace("n_rounds: 200", "n_rounds: 5"))
    code = (
        "import sys, runpy; sys.modules['bsk_rl'] = sys.modules['Basilisk'] = None\n"
        f"sys.argv = ['run_online.py', '--config', {str(tmp_path / 'tiny.yaml')!r}, '--seeds', '2', '--out', {str(tmp_path / 'out')!r}]\n"
        f"runpy.run_path({str(root / 'scripts/run_online.py')!r}, run_name='__main__')"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert "not an upper bound" in out
    assert {f.name for f in (tmp_path / "out").iterdir()} == {"config.yaml", "meta.json", "rounds.csv", "seeds.json", "summary.json", "regret.png", "regret_learning.png", "seeds"}
