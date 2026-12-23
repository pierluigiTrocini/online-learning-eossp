"""Step A2 (plan 01, R1): decision rounds of fixed duration Π."""

from pathlib import Path

import pytest

from eosol.config import load_config
from eosol.logging.events import MemorySink
from eosol.policies.demo import make_policy
from eosol.seeding import SeedManager
from eosol.sim.builder import build_env
from eosol.sim.episode import EpisodeStopped, run_episode
from eosol.sim.recorder import EpisodeRecorder, StepLoop
from eosol.sim.round_env import RoundEnv

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"
T = 4


def _cfg(rounds=T, round_env=True):
    cfg = load_config(SCEN / "minimal_1sat.yaml")
    return cfg.model_copy(update={
        "horizon": cfg.horizon.model_copy(update={"n_rounds": rounds}),
        "features": cfg.features.model_copy(update={"round_env": round_env}),
    })


def _run(cfg, **kw):
    sink = MemorySink()
    run_episode(cfg, sink, **kw)
    return sink


@pytest.fixture(scope="module")
def with_rounds():
    return _run(_cfg())


@pytest.fixture(scope="module")
def without_rounds():
    return _run(_cfg(round_env=False))


def test_round_boundaries(with_rounds):
    """Round t ends within one simulator tick after tΠ: the delay does not accumulate."""
    period, tick = with_rounds.meta["round_period_s"], _cfg().simulation.sim_rate_s
    rows = with_rounds.tables["rounds"]
    assert [r["t"] for r in rows] == list(range(1, T + 1))
    assert rows[0]["t_start"] == 0.0
    for r in rows:
        assert r["complete"]
        assert r["t0"] == pytest.approx((r["t"] - 1) * period, abs=1e-3) and r["t1"] == pytest.approx(r["t"] * period, abs=1e-3)
        assert -1e-3 <= r["t_end"] - r["t"] * period <= tick + 1e-3
    assert all(a["t_end"] == b["t_start"] for a, b in zip(rows, rows[1:]))
    assert with_rounds.summary["sim_time_s"] == rows[-1]["t_end"]


def test_round_rows_match_states(with_rounds):
    """BSK-RL has no agents left at the time limit, so ``states`` has no row at the final instant."""
    states = {(s["sat"], s["t"]): s for s in with_rounds.tables["states"]}
    t_final = with_rounds.summary["sim_time_s"]
    for r in with_rounds.tables["rounds"]:
        for s in r["satellites"]:
            for end in ("start", "end"):
                if r[f"t_{end}"] == t_final:
                    continue
                row = states[(s["sat"], r[f"t_{end}"])]
                assert (s[f"battery_{end}"], s[f"storage_{end}"]) == (row["battery"], row["storage"])
    assert sum(r["n_acquisitions"] for r in with_rounds.tables["rounds"]) == len(with_rounds.tables["acquisitions"])


def test_rounds_do_not_change_the_episode(with_rounds, without_rounds):
    """Same seed, flag on and off: same decisions and same physical events."""
    assert without_rounds.tables["rounds"] == []
    for table in ("targets", "actions", "acquisitions", "outcomes", "windows"):
        assert with_rounds.tables[table] == without_rounds.tables[table], table
    assert with_rounds.summary["downlinked_bits"] == without_rounds.summary["downlinked_bits"]


def test_early_stop_leaves_incomplete_round():
    stop_at = 1.5 * 5615

    def on_step(t):
        if t >= stop_at:
            raise EpisodeStopped

    sink = _run(_cfg(), on_step=on_step)
    assert [r["complete"] for r in sink.tables["rounds"]] == [True, False]
    assert sink.summary["stopped"]


def test_env_interface():
    cfg = _cfg(rounds=2)
    seeds = SeedManager(cfg.seed)
    built = build_env(cfg, seeds)
    rec = EpisodeRecorder(cfg, built, MemorySink())
    built.env.reset(seed=seeds.bsk_seed)
    env = RoundEnv(StepLoop(cfg, built, rec), cfg.horizon.n_rounds)
    policy = make_policy("greedy", seeds.generator("policy"), cfg.satellite.n_ahead_image)
    with pytest.raises(RuntimeError):
        env.step(policy)
    obs, info = env.reset()
    assert obs["t"] == 1 and info["t"] == 0 and set(obs["satellites"]) == {"skysat8"}
    obs, feedback, terminated, truncated, info = env.step(policy)
    assert (obs["t"], feedback, terminated, truncated, info["t"]) == (2, [], False, False, 1)
    *_, terminated, truncated, info = env.step(policy)
    assert (terminated, truncated, info["t"]) == (False, True, 2)
    with pytest.raises(RuntimeError):
        env.step(policy)
    built.env.close()
