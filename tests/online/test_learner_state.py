"""Step M2.5: inspection and saved state of the windowed learners."""

import json
from pathlib import Path

import numpy as np
import pytest
from problems import problem

from eosol.core.learners import UCB, ThompsonSampling
from eosol.core.oracles import GreedyOracle
from eosol.core.outcomes import OBSERVED, Feedback, OutcomeModel
from eosol.core.theta import StationaryTheta, draw_theta
from eosol.online.config import load_online_config
from eosol.online.env import TaskDelay
from eosol.online.runner import run_episode
from eosol.online.synthetic import generate_instance
from eosol.seeding import SeedManager

CFG = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")


def _make(kind, k=8, window=8, rng=0, **kw):
    if kind == "ucb":
        return UCB(k, window, kw.get("xi", 0.1))
    return ThompsonSampling(np.full(k, kw.get("prior", 1.0)), np.ones(k), np.random.default_rng(rng), window)


def _observe(learner, rows):
    """``rows``: (round, class, Z)."""
    learner.update([Feedback("s|t|0", r, c, OBSERVED, z, 0.0) for r, c, z in rows])
    return learner


class _Hooked:
    """Learner that calls ``hook(learner, t)`` before every decision and goes on with its result."""

    def __init__(self, inner, hook):
        self.inner, self.hook, self.name = inner, hook, inner.name

    def update(self, feedback):
        self.inner.update(feedback)

    def select(self, prob):
        self.inner = self.hook(self.inner, prob.t)
        return self.inner.select(prob)


@pytest.fixture(scope="module")
def episode():
    """Function that runs a learner for 25 rounds, with delays up to 3 rounds."""
    seeds = SeedManager(0)
    inst = generate_instance(CFG.instance.model_copy(update={"n_rounds": 25, "arrivals_per_round": 12}), seeds)
    model = OutcomeModel(CFG.outcomes, seeds, StationaryTheta(draw_theta(CFG.outcomes, seeds, 8)))
    return lambda learner: run_episode(inst, model, learner, GreedyOracle(), delay=TaskDelay(seeds, 3))


@pytest.mark.parametrize("kind", ["ucb", "thompson"])
def test_save_and_reload_in_the_middle_of_an_episode(episode, kind):
    """Through JSON, into a new learner with another generator: the next rounds do not change."""
    def reload(learner, t):
        if t != 13:
            return learner
        new = _make(kind, rng=99)
        new.load_state_dict(json.loads(json.dumps(learner.state_dict(t))), t)
        return new

    plain = episode(_make(kind))
    assert episode(_Hooked(_make(kind), reload)) == plain
    forgets = episode(_Hooked(_make(kind), lambda x, t: _make(kind, rng=99) if t == 13 else x))
    assert forgets[:12] == plain[:12] and forgets[12:] != plain[12:]


@pytest.mark.parametrize("kind", ["ucb", "thompson"])
def test_looking_does_not_change_the_episode(episode, kind):
    def look(learner, t):
        learner.inspect(t), learner.inspect(t + 3), learner.state_dict(t)
        return learner

    assert episode(_Hooked(_make(kind), look)) == episode(_make(kind))


@pytest.mark.parametrize("kind", ["ucb", "thompson"])
def test_ages_move_with_the_round(kind):
    """Saved at round 10 and loaded at round 1: what was 7 rounds old still is, and leaves in time."""
    old = _observe(_make(kind), [(1, 5, 1), (3, 0, 1), (3, 0, 0), (9, 2, 1)])
    state = old.state_dict(10)
    assert state["observations"] == [[7, 0, 2, 1], [1, 2, 1, 1]]  # round 1 is already outside W = 8
    new = _observe(_make(kind), [(1, 4, 1)])  # its own history is replaced
    new.load_state_dict(state, 1)
    for shift in range(9):
        a, b = old.stats.counts(10 + shift), new.stats.counts(1 + shift)
        assert np.array_equal(a, b)
    assert new.stats.counts(1)[0].tolist() == [2, 0, 1, 0, 0, 0, 0, 0] and new.stats.counts(3)[0].tolist() == [0, 0, 1, 0, 0, 0, 0, 0]


def test_the_generator_can_be_left_as_it_is():
    prob = problem([0], [0], [0], [0.0], weight=np.ones(1))
    saved, a, b = (_make("thompson", rng=r) for r in (1, 2, 2))
    a.load_state_dict(saved.state_dict(1), 1, restore_rng=False)
    first = b.select(prob)
    assert a.select(prob) == first
    b.load_state_dict(saved.state_dict(1), 1)
    assert b.select(prob) == saved.select(prob) != first


@pytest.mark.parametrize("kind, other", [
    ("ucb", dict(k=9)), ("ucb", dict(window=9)), ("ucb", dict(window=None)), ("ucb", dict(xi=0.2)),
    ("thompson", dict(k=9)), ("thompson", dict(window=9)), ("thompson", dict(prior=2.0)),
])
def test_a_different_learner_refuses_the_state(kind, other):
    with pytest.raises(ValueError, match="another learner"):
        _make(kind, **other).load_state_dict(_make(kind).state_dict(1), 1)
    with pytest.raises(ValueError, match="another learner"):
        _make("ucb" if kind == "thompson" else "thompson").load_state_dict(_make(kind).state_dict(1), 1)


def test_inspection_of_ucb():
    x = _observe(_make("ucb", k=3), [(1, 0, 0)] * 9 + [(1, 0, 1)] + [(1, 1, 1)]).inspect(5)
    assert (x.n.tolist(), x.s.tolist()) == ([10, 1, 0], [1, 1, 0])
    width = np.sqrt(0.1 * np.log(5) / 10)
    assert x.estimate == pytest.approx([0.1, 1.0, np.nan], nan_ok=True) and x.bonus == pytest.approx([width, 0.0, np.nan], nan_ok=True)
    assert x.index == pytest.approx([0.1 + width, 1.0, 1.0])


def test_inspection_of_thompson_sampling():
    ts = _observe(_make("thompson", k=2), [(1, 0, 1)] * 3)
    before = ts.inspect(2)
    assert before.estimate == pytest.approx([0.8, 0.5]) and np.isnan(before.index).all() and np.isnan(before.bonus).all()
    prob = problem([0, 0], [0, 1], [0, 200], [0.0, 0.0], cell=[0, 1], weight=np.ones(2))
    scores = ts.select(prob)  # round 1
    x = ts.inspect(1)
    assert np.array_equal(x.index, scores) and x.bonus == pytest.approx(scores - x.estimate)
    assert np.isnan(ts.inspect(2).index).all()  # nothing drawn in round 2 yet
