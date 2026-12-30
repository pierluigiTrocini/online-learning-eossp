"""Step B5 (plan 03, §7): outcome model, protocol of the rounds, feedback queue."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from eosol.config.models import Outcomes
from eosol.core.oracles import GreedyOracle
from eosol.core.outcomes import OutcomeModel, QualityModel
from eosol.core.plan import InfeasiblePlan, Plan
from eosol.core.theta import StationaryTheta, draw_theta
from eosol.online.config import load_online_config
from eosol.online.env import OnlineEnv
from eosol.online.instance import Instance, InstanceMeta, Targets, make_round_tasks
from eosol.online.synthetic import generate_instance
from eosol.seeding import SeedManager

CFG = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")
UP = [0.0, 0.0, 1.0]


def _model(theta, seed=0, **kw):
    return OutcomeModel(Outcomes(**kw), SeedManager(seed), StationaryTheta(np.atleast_1d(theta)))


def repeated(n_rounds=5, targets=1, arrival=0.0, deadline=np.inf, empty=()):
    """One satellite that sees every target once per round, 200 s apart, from nadir."""
    from problems import SLEW

    from eosol.core.platform import SatelliteParams

    ids = tuple(f"t{i}" for i in range(targets))
    rounds = []
    for r in range(n_rounds):
        i = [] if r + 1 in empty else [i for i in range(targets) if r * 1000 + 200 * i + 10 <= deadline]
        rounds.append(make_round_tasks(["s"], ids, [0] * len(i), i, [r * 1000 + 200 * x for x in i], [10.0] * len(i), [0.0] * len(i), [UP] * len(i)))
    tg = Targets(ids, np.zeros(targets, dtype=int), np.ones(targets), np.full(targets, arrival), np.full(targets, deadline))
    meta = InstanceMeta("repeated", "synthetic", 0, n_rounds, 1000.0, 1, 10.0, "local_flat")
    return Instance(meta, (SatelliteParams("s", SLEW, 0.1, 30.0, 30.0),), np.full((1, n_rounds), 5.0), np.full((1, n_rounds), 1e5), tg, tuple(rounds)).validate()


def everything(prob):
    return Plan((tuple(prob.tasks.task_id.tolist()),))


# --- outcome model -------------------------------------------------------------------------


def test_outcomes_depend_on_seed_and_task_only():
    ids = [f"s|t{i}|{i}" for i in range(50)]
    a, b = _model(0.5), _model(0.5)
    assert [a.realize(x, 0, 20.0, 1) for x in ids] == [b.realize(x, 0, 20.0, 9) for x in reversed(ids)][::-1]
    assert [a.realize(x, 0, 20.0, 1) for x in ids] != [_model(0.5, seed=1).realize(x, 0, 20.0, 1) for x in ids]


def test_key_is_the_task_id_string():
    """(A17): same key as the simulator, ``uniform_for("clouds", task_id)``."""
    u = SeedManager(0).uniform_for("clouds", "s|t|5")
    assert _model(u + 1e-9).realize("s|t|5", 0, 0.0, 1).clear_sky == 1
    assert _model(u).realize("s|t|5", 0, 0.0, 1).clear_sky == 0


@pytest.mark.parametrize("q_acc, noise", [(0.0, "beta"), (0.45, "beta"), (0.45, "constant"), (0.6, "constant")])
def test_frequencies_and_mean_reward(q_acc, noise):
    """Means of Z, ξ and of the reward of many tasks agree with θ, ν and w_p·θ."""
    m, phi, n = _model(0.3, q_acc=q_acc, noise=noise), 42.0, 20000
    out = [m.realize(f"s|t|{i}", 0, phi, 1) for i in range(n)]
    q = float(QualityModel.degradation(phi))
    assert np.mean([o.clear_sky for o in out]) == pytest.approx(0.3, abs=0.012)
    assert np.mean([o.quality for o in out]) / q == pytest.approx(0.9, abs=0.002)
    r = np.array([o.success * o.quality for o in out]) * 0.7
    mu = m.mean_reward(np.array([0.7]), np.array([phi]), np.array([0]), 1)[0]
    assert r.mean() == pytest.approx(mu, abs=4 * r.std() / np.sqrt(n) + 1e-12)


def test_weight_without_threshold():
    w = QualityModel(Outcomes()).weight(np.array([0.5, 1.0]), np.array([0.0, 45.0]))
    assert w == pytest.approx([0.45, 0.45])


def test_theta_from_the_prior():
    seeds = SeedManager(3)
    a = draw_theta(Outcomes(), seeds, 4)
    assert (draw_theta(Outcomes(), seeds, 8)[:4] == a).all()  # a class does not depend on K
    many = draw_theta(Outcomes(prior_alpha=2, prior_beta=6), seeds, 4000)
    assert many.mean() == pytest.approx(0.25, abs=0.01) and ((many > 0) & (many < 1)).all()
    with pytest.raises(ValueError, match="prior has 3 values"):
        draw_theta(Outcomes(prior_alpha=[1, 1, 1]), seeds, 4)


# --- environment ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta", [0, 2])
def test_feedback_is_never_early(delta):
    env = OnlineEnv(repeated(6), _model(0.0), delay=lambda p: delta, allow_in_flight=True)  # one task per round
    for t in range(1, 7):
        got = env.deliver(t)
        assert [f.round for f in got] == ([t - delta - 1] if t > delta + 1 else [])
        env.execute(everything(env.problem(t)))


def test_duplicate_with_delay():
    """Variant, δ = 2, θ = 1: the target stays available until its success arrives; repeats are worth 0."""
    env, res, feedback = OnlineEnv(repeated(5), _model(1.0), delay=lambda p: 2, allow_in_flight=True), [], []
    for t in range(1, 6):
        feedback += env.deliver(t)
        res.append(env.execute(everything(env.problem(t))))
    assert [r.n_tasks for r in res] == [1, 1, 1, 0, 0]  # the success of round 1 arrives at round 4
    assert res[0].reward > 0 and res[0].mean_reward == pytest.approx(0.9)
    assert [(r.reward, r.mean_reward, r.n_successes, r.n_duplicates) for r in res[1:3]] == [(0.0, 0.0, 0, 1)] * 2
    assert all(r.memory_use == 0.2 and r.energy_use > 0 for r in res[:3])
    assert [(f.round, f.clear_sky) for f in feedback] == [(1, 1), (2, 1)]  # a duplicate informs on θ (§5.5)


@pytest.mark.parametrize("theta, offered", [(0.0, [1, 0, 0, 1, 0, 0, 1]), (1.0, [1, 0, 0, 0, 0, 0, 0])])
@pytest.mark.parametrize("controlled", [True, False])
def test_a_target_in_flight_is_not_available(theta, offered, controlled):
    """δ = 2: a covered target comes back at round s + δ + 1, a served one never does. Same for
    the emergency channel, whose outcomes are not shown to the learner."""
    env, n, told = OnlineEnv(repeated(7), _model(theta), delay=lambda p: 2), [], []
    for t in range(1, 8):
        told += env.deliver(t)
        prob = env.problem(t)
        n.append(len(prob))
        assert env.execute(everything(prob), controlled).n_duplicates == 0
    assert n == offered and bool(told) == controlled


def test_only_the_photographed_targets_are_in_flight():
    env = OnlineEnv(repeated(2, targets=3), _model(0.0), delay=lambda p: 1)
    env.deliver(1)
    env.execute(Plan(((env.problem(1).tasks.task_id[1],),)))
    env.deliver(2)
    assert env.problem(2).tasks.target.tolist() == [0, 2]


def test_served_failed_and_expired_targets():
    for theta, expected in ((1.0, [1, 0, 0, 0]), (0.0, [1, 1, 1, 0])):
        env, n = OnlineEnv(repeated(4, deadline=2500.0), _model(theta)), []
        for t in range(1, 5):
            env.deliver(t)
            prob = env.problem(t)
            n.append(len(prob))
            env.execute(everything(prob))
        assert n == expected


def test_requests_wait_for_the_next_round():
    env, n = OnlineEnv(repeated(4, arrival=1000.5), _model(0.0)), []
    for t in range(1, 5):
        env.deliver(t)
        n.append(len(env.problem(t)))
        env.execute(Plan.empty(1))
    assert n == [0, 0, 1, 1]


def test_last_task_survives_an_empty_round():
    env = OnlineEnv(repeated(4, targets=2, empty=(2,)), _model(0.0))
    ends = []
    for t in range(1, 5):
        env.deliver(t)
        prob = env.problem(t)
        ends.append(prob.last[0].end_s if prob.last[0] else None)
        env.execute(everything(prob))
    assert ends == [None, 210.0, 210.0, 2210.0]


def test_quality_threshold_defines_the_success():
    """(A27): a clear image below q_acc does not serve the target, but its Z is observed."""
    env = OnlineEnv(repeated(3), _model(1.0, noise="constant", q_acc=0.95))
    for t in range(1, 4):
        assert all(f.clear_sky == 1 for f in env.deliver(t))
        assert len(env.problem(t)) == 1
        r = env.execute(everything(env.problem(t)))
        assert (r.reward, r.mean_reward, r.n_successes) == (0.0, 0.0, 0)


def test_uncontrolled_rounds_serve_targets_but_are_not_shown():
    env = OnlineEnv(repeated(2), _model(1.0))
    env.deliver(1)
    assert not env.execute(everything(env.problem(1)), controlled=False).controlled
    assert env.deliver(2) == [] and len(env.problem(2)) == 0


def test_protocol_order_and_infeasible_plans():
    env = OnlineEnv(repeated(2), _model(1.0))
    with pytest.raises(RuntimeError):
        env.problem(1)
    env.deliver(1)
    with pytest.raises(RuntimeError):
        env.deliver(2)  # round 1 has not been executed
    env.problem(1)
    with pytest.raises(InfeasiblePlan):
        env.execute(Plan((("s|t0|1000",),)))
    env.execute(Plan.empty(1))
    with pytest.raises(RuntimeError):
        env.problem(1)


def _reachable(obj, depth=0):
    """Every object reachable from a round problem through attributes and containers."""
    yield obj
    if depth < 6 and not isinstance(obj, (str, bytes, int, float, np.ndarray, type(None))):
        children = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, (tuple, list)) else getattr(obj, "__dict__", {}).values()
        for x in children:
            yield from _reachable(x, depth + 1)


@pytest.mark.parametrize("known", [True, False])
def test_problem_hides_theta_seed_and_future(known):
    inst = generate_instance(CFG.instance.model_copy(update={"n_rounds": 3}), SeedManager(0))
    theta = draw_theta(CFG.outcomes, SeedManager(0), 8)
    env = OnlineEnv(inst, OutcomeModel(Outcomes(quality_known=known), SeedManager(0), StationaryTheta(theta)))
    env.deliver(1)
    prob = env.problem(1)
    for x in _reachable(prob):
        assert not isinstance(x, (Instance, InstanceMeta, Targets, SeedManager, OutcomeModel, QualityModel, StationaryTheta))
        if isinstance(x, np.ndarray) and x.dtype == float and x.size:
            assert not np.isin(theta, x).any()
    assert (prob.weight is not None) == known
    assert (prob.tasks.start_s < inst.meta.period_s).all()


def test_full_episode_is_feasible():
    inst = generate_instance(CFG.instance.model_copy(update={"n_rounds": 30}), SeedManager(0))
    env = OnlineEnv(inst, _model(np.linspace(0.1, 0.9, 8)))
    for t in range(1, 31):
        env.deliver(t)
        prob = env.problem(t)
        r = env.execute(GreedyOracle().solve(prob.weight, prob))
        assert r.n_tasks <= 10 and r.memory_use <= 1 and 0 < r.energy_use < 1


def test_instance_priority_is_read_per_round():
    """ρ comes from ``priority_at(t)``: priority events (R5) will only change that method."""
    class Changing(Instance):
        def priority_at(self, t):
            return self.targets.priority * (0.5 if t == 2 else 1.0)

    base = repeated(2)
    env = OnlineEnv(Changing(**{k: v for k, v in vars(base).items()}), _model(0.0))
    rho = []
    for t in (1, 2):
        env.deliver(t)
        rho.append(env.problem(t).priority[0])
        env.execute(Plan.empty(1))
    assert rho == [1.0, 0.5]
    assert replace(base).targets is base.targets
