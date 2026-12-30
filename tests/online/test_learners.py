"""Steps B6-B7 (plan 03, §8): references and learners that exercise the pipeline."""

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
    return [ThompsonSampling(np.ones(4), np.ones(4), rng or np.random.default_rng(0)), UCB(4)]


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


def test_ucb_index():
    u = UCB(4)
    u.update([_feedback(0, 1), _feedback(0, 0)] * 50)
    assert u.index(20) == pytest.approx([0.5 + np.sqrt(1.5 * np.log(20) / 100), 1, 1, 1])
    assert u.index(1)[0] == 0.5


def test_thompson_posterior_and_one_draw_per_class():
    ts = ThompsonSampling(np.full(4, 2.0), np.full(4, 3.0), np.random.default_rng(0))
    ts.update([_feedback(1, 1)] * 6 + [_feedback(1, 0)] * 2)
    prob = _problem(cell=(1, 1, 1, 0))
    draws = np.array([ts.select(prob) / prob.weight for _ in range(4000)])
    assert np.ptp(draws[:, :3], axis=1).max() < 1e-12
    assert draws[:, 0].mean() == pytest.approx(8 / 13, abs=0.01)  # Beta(2 + 6, 3 + 2)
    assert draws[:, 3].mean() == pytest.approx(2 / 5, abs=0.01)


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


def test_same_seed_same_choices():
    def scores():
        ts = ThompsonSampling(np.ones(4), np.ones(4), SeedManager(5).generator_for("policy", "thompson"))
        return [ts.select(_problem()).tolist() for _ in range(3)]

    assert scores() == scores()
