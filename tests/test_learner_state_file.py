"""Step M5.2: state of a learner saved at the end of an episode and used by another one."""

import json

import numpy as np
import pytest
from closed_loop import TS, UCB, scenario

from eosol.config.models import ScenarioConfig
from eosol.logging.events import MemorySink
from eosol.policies.plans import make_plan_policy
from eosol.policies.state import load_state
from eosol.seeding import SeedManager
from eosol.sim.episode import run_episode


@pytest.fixture(scope="module", params=[UCB, TS], ids=lambda x: x.label)
def saved(request, tmp_path_factory):
    file, sink = tmp_path_factory.mktemp("state") / "new" / "state.json", MemorySink()
    run_episode(scenario(rounds=3), sink, policy=request.param, save_to=file)
    return request.param, file, sink


def _policy(spec, cfg):
    return make_plan_policy(spec, cfg, SeedManager(cfg.seed))


def test_the_file_holds_what_arrived(saved):
    spec, file, sink = saved
    told = [r for r in sink.tables["feedback"] if r["status"] == "observed" and r["controlled"]]
    cfg = scenario(rounds=3)
    policy = _policy(spec, cfg)
    origin = load_state(file, policy, cfg)
    assert origin == dict(scenario="minimal_1sat", seed=0, rounds=3, label=spec.label, observations=len(told)) and told
    n, s = policy.learner.stats.counts(1)
    assert np.array_equal(n, np.bincount([r["cell_id"] for r in told], minlength=72)) and s.sum() == sum(r["clear_sky"] for r in told)
    assert sink.meta["warm_start"] is None


def test_a_warm_episode_is_marked_and_decides_differently(saved):
    spec, file, _ = saved
    warm, cold = MemorySink(), MemorySink()
    cfg = scenario(rounds=1, seed=1, emergency=dict(rounds=[]), nonstationarity=dict())
    run_episode(cfg, warm, policy=spec, load_from=file)
    run_episode(cfg, cold, policy=spec)
    assert warm.meta["warm_start"]["rounds"] == 3 and warm.meta["warm_start"]["seed"] == 0 and cold.meta["warm_start"] is None
    ids = [{r["task_id"] for r in x.tables["plans"]} for x in (warm, cold)]
    assert ids[0] != ids[1]


def test_wrong_states(saved, tmp_path):
    spec, file, _ = saved
    cfg = scenario()
    with pytest.raises(ValueError, match="another learner"):
        load_state(file, _policy(spec.model_copy(update={"window": 50}), cfg), cfg)
    raw = cfg.model_dump()
    raw["cells"]["gamma_deg"] = 45
    with pytest.raises(ValueError, match="cells of 30 degrees"):
        load_state(file, _policy(spec, cfg), ScenarioConfig.model_validate(raw))
    other = tmp_path / "x.json"
    other.write_text(json.dumps({"version": 0}))
    with pytest.raises(ValueError, match="not a learner state"):
        load_state(other, _policy(spec, cfg), cfg)
    for policy in ("greedy", "known_theta"):
        with pytest.raises(ValueError, match="does not learn"):
            run_episode(cfg, MemorySink(), policy=policy, save_to=tmp_path / "y.json")
