"""Step M3.1: seeds in parallel and resumed experiments."""

import json
from pathlib import Path

import pytest
from problems import specs

from eosol.online import cache as cache_module
from eosol.online import runner
from eosol.online.cache import SeedCache
from eosol.online.config import OnlineConfig, load_online_config
from eosol.online.runner import run_experiment, write_results

BASE = load_online_config(Path(__file__).parents[2] / "configs" / "online" / "synthetic_small.yaml")
TABLES = ("rounds.csv", "seeds.json")


def small(**kw) -> OnlineConfig:
    """10 rounds, everything that varies switched on."""
    raw = dict(
        BASE.model_dump(), learners=specs("ucb", "thompson"), max_delay_rounds=2, emergency={"rounds": [3]},
        nonstationarity={"theta": "piecewise", "n_changes": 2},
    )
    raw["instance"].update(n_rounds=10, arrivals_per_round=8)
    return OnlineConfig.model_validate({**raw, **kw})


def tables(res, folder) -> list[bytes]:
    write_results(res, folder)
    return [(folder / f).read_bytes() for f in TABLES]


def test_the_number_of_processes_does_not_change_the_tables(tmp_path):
    seeds = [3, 0, 2, 1]  # the tables follow this order, not the one of completion
    seen = []
    a = run_experiment(small(), seeds)
    b = run_experiment(small(), seeds, progress=seen.append, processes=3, cache=SeedCache(tmp_path / "c", small()))
    assert tables(a, tmp_path / "a") == tables(b, tmp_path / "b")
    assert sorted(seen) == [0, 1, 2, 3] and [s["seed"] for s in b.per_seed] == seeds
    assert b.summary()["timing"]["processes"] == 3 and a.summary()["learners"] == b.summary()["learners"]


def test_resume_computes_only_what_is_missing(tmp_path, monkeypatch):
    cfg, folder = small(), tmp_path / "seeds"
    run_experiment(cfg, [0, 1], cache=SeedCache(folder, cfg))
    computed, run_seed = [], runner.run_seed
    monkeypatch.setattr(runner, "run_seed", lambda cfg, seed, *a: computed.append(seed) or run_seed(cfg, seed, *a))
    more = cfg.model_copy(update={"n_seeds": 3, "first_seed": 5})  # the number of seeds is not part of the experiment
    resumed = run_experiment(more, [0, 1, 2], cache=SeedCache(folder, more))
    assert computed == [2] and resumed.n_reused == 2
    whole = run_experiment(cfg, [0, 1, 2])
    assert tables(resumed, tmp_path / "a") == tables(whole, tmp_path / "b")
    a, b = resumed.summary(), whole.summary()
    assert a.pop("timing") and b.pop("timing") and a == b
    assert not list(folder.glob("*.tmp"))


def test_a_failed_seed_does_not_lose_the_others(tmp_path, monkeypatch):
    cfg, run_seed = small(), runner.run_seed

    def fails(cfg, seed, *a):
        if seed == 2:
            raise RuntimeError("seed 2")
        return run_seed(cfg, seed, *a)

    monkeypatch.setattr(runner, "run_seed", fails)
    with pytest.raises(RuntimeError, match="seed 2"):
        run_experiment(cfg, [0, 1, 2], cache=SeedCache(tmp_path, cfg))
    monkeypatch.undo()
    assert run_experiment(cfg, [0, 1, 2], cache=SeedCache(tmp_path, cfg)).n_reused == 2


def test_an_error_in_a_worker_reaches_the_caller(tmp_path):
    raw = small().model_dump()
    missing = OnlineConfig.model_validate({**raw, "instance": {"folder": str(tmp_path / "none"), "n_rounds": 10, "n_classes": 8}})
    with pytest.raises(FileNotFoundError):
        run_experiment(missing, [0, 1], processes=2)


def test_another_experiment_is_refused(tmp_path, monkeypatch):
    cfg = small()
    run_experiment(cfg, [0], cache=SeedCache(tmp_path, cfg))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="different config"):
        SeedCache(tmp_path, small(max_delay_rounds=1))
    with monkeypatch.context() as m:
        m.setattr(cache_module, "source_fingerprint", lambda: "other")
        with pytest.raises(ValueError, match="different code"):
            SeedCache(tmp_path, cfg)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    (tmp_path / "key.json").unlink()
    with pytest.raises(ValueError, match="unknown"):
        SeedCache(tmp_path, cfg)


def test_a_changed_stored_instance_is_refused(tmp_path):
    run_experiment(small(), [0], tmp_path / "instances")
    raw = small().model_dump()
    cfg = OnlineConfig.model_validate({**raw, "nonstationarity": None, "instance": {"folder": str(tmp_path / "instances"), "n_rounds": 10, "n_classes": 8}})
    run_experiment(cfg, [0], cache=SeedCache(tmp_path / "seeds", cfg))
    assert SeedCache(tmp_path / "seeds", cfg).load(0) is not None
    f = next((tmp_path / "instances" / "seed000").glob("*.json"))
    f.write_text(json.dumps(json.loads(f.read_text()), indent=7))
    with pytest.raises(ValueError, match="has changed"):
        SeedCache(tmp_path / "seeds", cfg).load(0)
