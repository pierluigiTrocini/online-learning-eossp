"""Step M5.1: the learners decide inside the simulator."""

import numpy as np
import pytest
from closed_loop import TS, UCB, scenario
from pydantic import ValidationError

from eosol.core.learners import make_learner
from eosol.core.oracles import GreedyOracle
from eosol.logging.events import MemorySink
from eosol.policies.plans import check_policy, make_plan_policy, parse_policy, policy_label
from eosol.seeding import SeedManager
from eosol.sim import episode
from eosol.sim.episode import make_outcomes, run_episode


def spied(monkeypatch, cfg, policy):
    """Run an episode and return its log, its policy and, per round, problem, scores and plan."""
    kept, seen = [], {}

    def make(*args):
        p = make_plan_policy(*args)
        inner = p.plan

        def plan(problem):
            out = inner(problem)
            seen[problem.t] = (problem, p.last.scores.copy(), out)
            return out

        p.plan = plan
        kept.append(p)
        return p

    monkeypatch.setattr(episode, "make_plan_policy", make)
    sink = MemorySink()
    run_episode(cfg, sink, policy=policy)
    return sink, kept[0], seen


@pytest.mark.parametrize("spec", [UCB, TS], ids=lambda x: x.label)
def test_the_learner_decides_and_learns(monkeypatch, spec):
    cfg = scenario()
    sink, policy, seen = spied(monkeypatch, cfg, spec)
    assert sorted(seen) == [1, 3, 4]  # not asked in the round of E
    for t, (_, _, plan) in seen.items():
        assert {r["task_id"] for r in sink.tables["plans"] if r["t"] == t} == set(plan.task_ids) != set()
    # what it knows at the end is what the ground delivered, without the round of E
    told = [r for r in sink.tables["feedback"] if r["status"] == "observed" and r["controlled"]]
    n, s = policy.learner.stats.counts(5)
    assert len(told) > 0 and n.sum() == len(told) and s.sum() == sum(r["clear_sky"] for r in told)
    assert np.array_equal(n, np.bincount([r["cell_id"] for r in told], minlength=72))
    # a second learner that receives the same feedback at the same rounds gives the same scores
    from eosol.core.outcomes import OBSERVED, Feedback
    again = make_learner(spec, cfg.outcomes, 72, SeedManager(cfg.seed))
    for t in sorted(seen):
        problem, scores, plan = seen[t]
        fresh = [r for r in told if r["t_feedback"] <= t and r["t_feedback"] > max([x for x in seen if x < t], default=0)]
        again.update([Feedback(r["task_id"], r["t"], r["cell_id"], OBSERVED, r["clear_sky"], r["quality"]) for r in fresh])
        assert np.array_equal(again.select(problem), scores) and GreedyOracle().solve(scores, problem) == plan


def test_meta_describes_the_policy():
    metas = {}
    for policy in ("greedy", "known_theta", UCB):
        sink = MemorySink()
        run_episode(scenario(rounds=1, emergency=dict(rounds=[]), nonstationarity=dict()), sink, policy=policy)
        metas[policy_label(policy)] = sink.meta
    assert [m["policy"] for m in metas.values()] == ["greedy", "known_theta", "ucb_window"] and all(m["oracle"] == {"kind": "greedy"} for m in metas.values())
    assert [m["learner"] for m in metas.values()] == [None, {"kind": "known_theta"}, UCB.model_dump()]


def test_parse_policy():
    assert parse_policy("greedy") == "greedy" and parse_policy("known_theta") == "known_theta"
    assert parse_policy(UCB.model_dump()) == UCB and parse_policy({"kind": "priority"}).label == "priority"
    with pytest.raises(ValueError, match="unknown policy"):
        parse_policy("ucb_window")
    with pytest.raises(ValidationError):
        parse_policy({"kind": "ucb", "label": "x"})


def test_what_a_learner_needs():
    cfg = scenario()
    off = cfg.model_copy(update={"features": cfg.features.model_copy(update={"ground_reward": False})})
    check_policy("greedy", off)
    for policy in ("known_theta", UCB):
        check_policy(policy, cfg)
        with pytest.raises(ValueError, match="ground_reward"):
            run_episode(off, MemorySink(), policy=policy)
    with pytest.raises(ValueError, match="at least 8"):
        check_policy(UCB.model_copy(update={"window": 7}), cfg)
    with pytest.raises(ValueError, match="true outcome model"):
        make_plan_policy("known_theta", cfg, SeedManager(0))
    assert make_outcomes(cfg, SeedManager(0)) is not None
