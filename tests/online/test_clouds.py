"""Step M3.3: correlated clouds."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from problems import specs
from pydantic import ValidationError

from eosol.config.models import Outcomes
from eosol.core.outcomes import OutcomeModel
from eosol.core.theta import StationaryTheta
from eosol.online.config import load_online_config
from eosol.online.runner import run_experiment, run_seed
from eosol.seeding import STREAMS, SeedManager

THETA = [0.2, 0.7]
N_ROUNDS, N_TASKS = 6000, 2


def model(rho, theta=THETA, seed=0):
    return OutcomeModel(Outcomes(cloud_correlation=rho), SeedManager(seed), StationaryTheta(theta))


def clear_skies(m, n_rounds=N_ROUNDS):
    """Z of shape (rounds, classes, tasks)."""
    return np.array([[[m.realize(f"s|c{c}n{n}|{t}", c, 0.0, t).clear_sky for n in range(N_TASKS)] for c in range(2)] for t in range(1, n_rounds + 1)])


@pytest.mark.parametrize("rho", [0.0, 0.1, 0.3])
def test_mean_and_correlation(rho):
    z = clear_skies(model(rho))
    corr = lambda a, b: np.corrcoef(a, b)[0, 1]  # noqa: E731
    err = 4 / np.sqrt(N_ROUNDS)
    assert z.mean(axis=(0, 2)) == pytest.approx(THETA, abs=err / 2)
    for c in range(2):
        assert corr(z[:, c, 0], z[:, c, 1]) == pytest.approx(rho, abs=err)
        assert corr(z[:-1, c, 0], z[1:, c, 1]) == pytest.approx(0, abs=err)  # another round
    assert corr(z[:, 0, 0], z[:, 1, 1]) == pytest.approx(0, abs=err)  # another class


def test_without_correlation_the_shared_weather_is_never_drawn(monkeypatch):
    streams, draw = [], SeedManager.uniform_for
    monkeypatch.setattr(SeedManager, "uniform_for", lambda self, stream, key: streams.append(stream) or draw(self, stream, key))
    clear_skies(model(0.0), 3)
    assert set(streams) == {"clouds", "noise"}
    clear_skies(model(0.1), 3)
    assert streams.count("cloud_field") == 3 * 2  # one per round and class


def test_certain_classes_and_extreme_values():
    z = clear_skies(model(0.5, [0.0, 1.0]), 50)
    assert not z[:, 0].any() and z[:, 1].all()
    for rho in (0.01, 0.5, 0.99):
        for theta in (1e-9, 0.5, 1 - 1e-9):
            m = model(rho, [theta])
            assert all(0 <= m._clear_probability(0, t) <= 1 for t in range(1, 50))


def test_the_weather_does_not_depend_on_the_order():
    a, b = model(0.3), model(0.3)
    ids = [(f"s|{n}|{t}", c, 10.0, t) for n in range(3) for c in range(2) for t in range(1, 20)]
    assert [a.realize(*x) for x in ids] == [b.realize(*x) for x in reversed(ids)][::-1]
    assert a.mean_reward(np.ones(2), np.zeros(2), np.arange(2), 1) == pytest.approx(0.9 * np.array(THETA))  # μ uses θ


def test_streams_of_before_do_not_change():
    assert STREAMS[-1] == "cloud_field"
    assert SeedManager(0).uniform_for("clouds", "s|t|5") == SeedManager(0, {"cloud_field": 1}).uniform_for("clouds", "s|t|5")


def test_an_experiment_with_correlated_clouds():
    cfg = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")
    inst = cfg.instance.model_copy(update={"n_rounds": 12, "arrivals_per_round": 10})
    run = lambda rho, *names: cfg.model_copy(update=dict(instance=inst, learners=specs(*names), outcomes=Outcomes(cloud_correlation=rho)))  # noqa: E731
    one, _ = run_seed(run(0.3, "ucb"), 0, Counter())
    two, _ = run_seed(run(0.3, "random", "ucb"), 0, Counter())
    base, _ = run_seed(run(0.0, "ucb"), 0, Counter())
    of = lambda rows, name: [r for r in rows if r["learner"] == name]  # noqa: E731
    assert of(one, "ucb") == of(two, "ucb") and of(one, "known_theta") == of(two, "known_theta")
    assert [r["reward"] for r in of(one, "ucb")] != [r["reward"] for r in of(base, "ucb")]
    assert all(r["per_round_regret"] == 0 for r in of(one, "known_theta"))
    assert any("ρ = 0.3" in x for x in run_experiment(run(0.3, "priority"), [0]).summary()["notes"])


@pytest.mark.parametrize("rho", [-0.1, 1.0])
def test_bad_correlation(rho):
    with pytest.raises(ValidationError):
        Outcomes(cloud_correlation=rho)
