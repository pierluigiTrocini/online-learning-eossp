"""Steps B6-B7 (plan 03, §8): references and learners that exercise the pipeline."""

from dataclasses import replace

import numpy as np
import pytest
from problems import problem

from eosol.config.models import Outcomes
from eosol.core.learners import UCB, KnownTheta, Priority, PriorityQuality, RandomScores, ThompsonSampling, WindowStatistics
from eosol.core.outcomes import NOT_EXECUTED, OBSERVED, Feedback, OutcomeModel, QualityModel
from eosol.core.theta import StationaryTheta
from eosol.seeding import SeedManager

THETA = np.array([0.9, 0.5, 0.1, 0.3])
MODEL = OutcomeModel(Outcomes(), SeedManager(0), StationaryTheta(THETA))


def _problem(known=True, cell=(0, 1, 2)):
    n, rho, phi = len(cell), np.linspace(0.2, 0.8, len(cell)), np.linspace(0.0, 40.0, len(cell))
    w = QualityModel(Outcomes()).weight(rho, phi) if known else None
    return problem([0] * n, range(n), [200 * i for i in range(n)], phi, priority=rho, cell=cell, weight=w)


@pytest.mark.parametrize("known", [True, False])
def test_reference_scores(known):
    prob = _problem(known)
    w = prob.priority * np.cos(np.radians(prob.tasks.off_nadir_deg)) ** 2 * 0.9
    assert KnownTheta(MODEL).select(prob) == pytest.approx(w * THETA[:3])  # true w_p in both cases
    assert Priority().select(prob) == pytest.approx(prob.priority)
    assert PriorityQuality().select(prob) == pytest.approx(w if known else prob.priority)


def test_random_uses_only_its_generator():
    prob, seeds = _problem(), SeedManager(0)
    a, b = (RandomScores(seeds.generator_for("policy", "random")) for _ in range(2))
    s = a.select(prob)
    assert (s == b.select(prob)).all() and (s > 0).all() and (a.select(prob) != s).all()


def _feedback(cell, z):
    return Feedback("s|t|0", 1, cell, OBSERVED, z, z * 0.8)


def _learners(rng=None):
    return [ThompsonSampling(np.ones(4), np.ones(4), rng or np.random.default_rng(0), window=None), UCB(4, window=None, xi=1.5)]


@pytest.mark.parametrize("which", [0, 1])
def test_statistics_by_hand(which):
    learner = _learners()[which]
    learner.update([_feedback(0, 1), _feedback(0, 0), _feedback(2, 1)])
    learner.update([])
    learner.update([_feedback(0, 1), Feedback("s|t|1", 2, 1, NOT_EXECUTED, None, None)])
    n, s = learner.stats.counts(2)
    assert n.tolist() == [3, 0, 1, 0] and s.tolist() == [2, 0, 1, 0]


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_an_outcome_leaves_the_window_by_round_of_execution(delay):
    """Executed in round 5, W = 4: it counts from its arrival to round 9, whatever the delay."""
    stats, seen = WindowStatistics(4, window=4), []
    for t in range(5, 13):
        if t == 5 + delay + 1:
            stats.update([Feedback("s|t|0", 5, 2, OBSERVED, 1, 0.8)])
        n, s = stats.counts(t)
        assert n[2] == s[2] and n.sum() == n[2]
        seen += [t] if n[2] else []
    assert seen == list(range(5 + delay + 1, 10))


def test_window_statistics():
    """Observations of rounds 1..6, one per round, always in class 0."""
    obs = [Feedback("s|t|0", r, 0, OBSERVED, r % 2, 0.0) for r in range(1, 7)]
    windowed, whole = WindowStatistics(2, window=2), WindowStatistics(2)
    for x in (windowed, whole):
        x.update(obs)
    assert [x.tolist() for x in windowed.counts(7)] == [[2, 0], [1, 0]]  # rounds 5 and 6
    assert [x.tolist() for x in windowed.counts(6)] == [[3, 0], [1, 0]]  # 4, 5 and 6: counts() removed nothing
    assert [x.tolist() for x in whole.counts(500)] == [[6, 0], [3, 0]]
    windowed.update([Feedback("s|t|0", 1, 1, OBSERVED, 1, 0.8)])  # it arrives when it is already too old
    assert windowed.counts(7)[0].tolist() == [2, 0]


@pytest.mark.parametrize("window, xi, t, length", [(None, 1.5, 20, 20), (None, 0.1, 500, 500), (40, 0.1, 20, 20), (40, 0.1, 41, 40), (None, 0.1, 1, 2)])
def test_ucb_index(window, xi, t, length):
    """100 outcomes of round 1, half of them clear; the logarithm stops growing at W."""
    u = UCB(4, window, xi)
    u.update([_feedback(0, 1), _feedback(0, 0)] * 50)
    assert u.index(t) == pytest.approx([0.5 + np.sqrt(xi * np.log(length) / 100), 1, 1, 1])


def test_ucb_index_is_at_most_one_and_forgets():
    u = UCB(4, window=40, xi=0.1)
    u.update([_feedback(0, 1), _feedback(1, 0)])
    assert u.index(41)[0] == 1.0 and u.index(41)[1] == pytest.approx(np.sqrt(0.1 * np.log(40)))
    assert u.index(42).tolist() == [1.0] * 4  # outside the window every class is unknown again


def test_thompson_posterior_and_one_draw_per_class():
    ts = ThompsonSampling(np.full(4, 2.0), np.full(4, 3.0), np.random.default_rng(0), window=40)
    ts.update([_feedback(1, 1)] * 6 + [_feedback(1, 0)] * 2)
    prob = _problem(cell=(1, 1, 1, 0))
    draws = np.array([ts.select(prob) / prob.weight for _ in range(4000)])
    assert np.ptp(draws[:, :3], axis=1).max() < 1e-12
    assert draws[:, 0].mean() == pytest.approx(8 / 13, abs=0.01)  # Beta(2 + 6, 3 + 2)
    assert draws[:, 3].mean() == pytest.approx(2 / 5, abs=0.01)
    late = replace(prob, t=42)  # the outcomes of round 1 are outside the window: back to the prior
    assert np.mean([ts.select(late)[0] / prob.weight[0] for _ in range(4000)]) == pytest.approx(2 / 5, abs=0.01)


@pytest.mark.parametrize("which", [0, 1])
def test_the_best_class_prevails(which):
    """One image per round among four equal tasks, one class each: the clear class is preferred."""
    learner, rng, picks = _learners()[which], np.random.default_rng(1), []
    for t in range(1, 601):
        prob = problem([0] * 4, range(4), [0, 200, 400, 600], [0.0] * 4, cell=range(4), weight=np.ones(4))
        prob = prob.__class__(**{**{k: v for k, v in vars(prob).items() if k != "index"}, "t": t})
        c = int(np.argmax(learner.select(prob)))
        picks.append(c)
        learner.update([_feedback(c, int(rng.uniform() < THETA[c]))])
    assert np.mean(np.array(picks[300:]) == 0) > 0.8


def _after_a_change(learner):
    """One outcome of every class per round, with fixed frequencies: class 0 is clear 9 times out of
    10 and class 3 only 3 times until round 300, then the opposite for 40 rounds."""
    for t in range(1, 341):
        clear = [9, 5, 1, 3] if t <= 300 else [3, 5, 1, 9]
        learner.update([Feedback("s|t|0", t, c, OBSERVED, int(t % 10 < clear[c]), 0.0) for c in range(4)])
    return learner


def test_only_the_windowed_ucb_follows_a_change():
    windowed, whole = (_after_a_change(UCB(4, window=w, xi=0.1)).index(341) for w in (40, None))
    assert np.argmax(windowed) == 3 and np.argmax(whole) == 0
    assert windowed == pytest.approx(np.minimum(1, np.array([0.3, 0.5, 0.1, 0.9]) + np.sqrt(0.1 * np.log(40) / 40)))


def test_only_the_windowed_thompson_sampling_follows_a_change():
    prob, best = problem([0] * 4, range(4), [0, 200, 400, 600], [0.0] * 4, cell=range(4), weight=np.ones(4)), []
    for w in (40, None):
        ts = _after_a_change(ThompsonSampling(np.ones(4), np.ones(4), np.random.default_rng(3), window=w))
        best.append(np.bincount([np.argmax(ts.select(replace(prob, t=341))) for _ in range(500)], minlength=4) / 500)
    assert best[0][3] > 0.95 and best[1][0] > 0.95


def test_same_seed_same_choices():
    def scores():
        ts = ThompsonSampling(np.ones(4), np.ones(4), SeedManager(5).generator_for("policy", "thompson"), window=40)
        return [ts.select(_problem()).tolist() for _ in range(3)]

    assert scores() == scores()


def test_uncertainty_by_hand():
    """Interval of the estimate (M6.2): UCB with its radius, Thompson sampling with the posterior."""
    ucb = UCB(3, window=None, xi=0.5)
    ucb.update([_feedback(0, 1)] * 3 + [_feedback(0, 0)] + [_feedback(1, 0)] * 2)
    x, r = ucb.inspect(8), np.sqrt(0.5 * np.log(8) / np.array([4, 2]))
    assert x.low == pytest.approx([max(0, 0.75 - r[0]), 0, 0]) and x.high == pytest.approx([min(1, 0.75 + r[0]), min(1, r[1]), 1])
    assert np.array_equal(x.high, x.index)
    ts = ThompsonSampling(np.ones(2), np.ones(2), np.random.default_rng(0), window=None)
    ts.update([_feedback(0, 1)] * 4)
    x = ts.inspect(2)  # Beta(5, 1): F(x) = x⁵; the second class keeps the uniform prior
    assert x.low == pytest.approx([0.05**0.2, 0.05]) and x.high == pytest.approx([0.95**0.2, 0.95])
