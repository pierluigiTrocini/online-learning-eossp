"""Step M2.6: learners and oracle in the configuration."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from eosol.config.models import Outcomes
from eosol.core.learners import UCB, ThompsonSampling, make_learner
from eosol.core.milp import MilpOracle, make_oracle
from eosol.core.oracles import GreedyOracle
from eosol.online.config import DEFAULT_LEARNERS, OnlineConfig, load_online_config
from eosol.seeding import SeedManager

CONFIGS = Path(__file__).parents[2] / "configs" / "online"


def config(**kw) -> OnlineConfig:
    return OnlineConfig.model_validate({**load_online_config(CONFIGS / "synthetic_small.yaml").model_dump(), **kw})


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_file_is_valid_and_survives_a_round_trip(path):
    cfg = load_online_config(path)
    assert cfg.name == path.stem
    assert OnlineConfig.model_validate(yaml.safe_load(yaml.safe_dump(cfg.model_dump(mode="json")))) == cfg


def test_the_files_agree():
    """Same learners as the default, and three environments that differ only in θ."""
    bench = [load_online_config(CONFIGS / f"bench_{x}.yaml") for x in ("stationary", "piecewise", "drift")]
    small = load_online_config(CONFIGS / "synthetic_small.yaml")
    assert small.learners == DEFAULT_LEARNERS and len({x.name for x in bench}) == 3
    for x in bench:
        assert x.model_copy(update={"name": small.name, "max_delay_rounds": 0, "nonstationarity": None}) == small
    assert [x.nonstationarity.theta if x.nonstationarity else None for x in bench] == [None, "piecewise", "drift"]


def test_the_wide_files_agree():
    """Three environments that differ only in θ, with the tuned learners, and the delay and the satellites of the small ones."""
    tuned = [("ucb_window", 40, 0.1), ("ucb_window_xi15", 40, 1.5), ("ts_window", 80, None), ("ucb_no_window", None, 0.2), ("priority_quality", None, None)]
    wide = {x: load_online_config(CONFIGS / f"wide_{x}.yaml") for x in ("stationary", "piecewise", "drift")}
    assert len({x.model_copy(update={"name": "", "nonstationarity": None}).model_dump_json() for x in wide.values()}) == 1
    for kind, x in wide.items():
        bench = load_online_config(CONFIGS / f"bench_{kind}.yaml")
        assert [(s.label, getattr(s, "window", None), getattr(s, "xi", None)) for s in x.learners] == tuned
        assert (x.max_delay_rounds, x.outcomes, x.instance.satellite) == (bench.max_delay_rounds, bench.outcomes, bench.instance.satellite)
        assert (x.nonstationarity is None) == (kind == "stationary") and x.instance.n_classes == 72


@pytest.mark.parametrize("kind", ["stationary", "piecewise", "drift"])
def test_the_main_experiment_differs_only_in_the_oracle(kind):
    main, wide = (load_online_config(CONFIGS / f"{x}_{kind}.yaml") for x in ("main", "wide"))
    assert (main.oracle.kind, main.oracle.time_limit_s, wide.oracle.kind) == ("milp", 60, "greedy")
    assert main.model_copy(update={"name": wide.name, "oracle": wide.oracle}) == wide
    assert (main.first_seed, main.n_seeds, main.instance.n_rounds) == (0, 20, 200)


@pytest.mark.parametrize("learners, message", [
    (["ucb"], "valid dictionary|Unable to extract"),
    ([dict(kind="ucb", label="a", window=40)], "xi"),
    ([dict(kind="ucb", label="a", xi=0.1)], "window"),
    ([dict(kind="thompson", window=40)], "label"),
    ([dict(kind="thompson", label="a", window=40, xi=0.1)], "xi"),
    ([dict(kind="priority", window=40)], "window"),
    ([dict(kind="ucb", label="a", window=0, xi=0.1)], "greater than or equal to 1"),
    ([dict(kind="ucb", label="a b", window=9, xi=0.1)], "pattern"),
    ([dict(kind="known_theta")], "known_theta"),
    ([dict(kind="random", label="known_theta")], "reserved"),
    ([dict(kind="random"), dict(kind="priority", label="random")], "unique"),
    ([], "at least 1"),
])
def test_bad_learners(learners, message):
    with pytest.raises(ValidationError, match=message):
        config(learners=learners)


def test_the_window_must_hold_the_delay():
    learner = dict(kind="ucb", label="a", xi=0.1)
    assert config(max_delay_rounds=3, learners=[dict(learner, window=8)]) and config(max_delay_rounds=3, learners=[dict(learner, window=None)])
    with pytest.raises(ValidationError, match="at least 8"):
        config(max_delay_rounds=3, learners=[dict(learner, window=7)])


def test_old_files_are_refused():
    with pytest.raises(ValidationError, match="schema_version"):
        config(schema_version=1)


@pytest.mark.parametrize("oracle", ["greedy", dict(kind="greedy", time_limit_s=5), dict(kind="milp", time_limit_s=0), dict(kind="dp")])
def test_bad_oracle(oracle):
    with pytest.raises(ValidationError):
        config(oracle=oracle)


def test_what_is_built():
    cfg = config(oracle=dict(kind="milp", time_limit_s=7))
    build = lambda label: make_learner(cfg.learner(label), Outcomes(prior_alpha=2.0), 8, SeedManager(0))  # noqa: E731
    u, ts = build("ucb_window"), build("ts_window")
    assert isinstance(u, UCB) and (u.window, u.xi, u.stats.n_classes) == (40, 0.1, 8)
    assert isinstance(ts, ThompsonSampling) and ts.window == 40 and ts.alpha.tolist() == [2.0] * 8
    assert [build(x.label).name for x in cfg.learners] == [x.kind for x in cfg.learners]
    assert isinstance(make_oracle(cfg.oracle), MilpOracle) and make_oracle(cfg.oracle).time_limit_s == 7
    assert isinstance(make_oracle(config().oracle), GreedyOracle)
    with pytest.raises(ValueError, match="unknown learner"):
        cfg.learner("thompson")
