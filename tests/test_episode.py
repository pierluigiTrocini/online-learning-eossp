"""Steps 3-4: episodes run end to end, the log is deterministic and physically sane."""

from pathlib import Path

import pytest

from eosol.config import load_config
from eosol.logging.episode_log import LogSink, read_log
from eosol.logging.events import MemorySink
from eosol.sim.episode import run_episode

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


def _cfg(name="minimal_1sat", rounds=1, **over):
    cfg = load_config(SCEN / f"{name}.yaml", **over)
    return cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": rounds})})


@pytest.fixture(scope="module")
def greedy_log(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs") / "greedy"
    run_episode(_cfg(), LogSink(out), policy_name="greedy")
    return out


@pytest.mark.parametrize("policy", ["greedy", "random"])
def test_episode_runs(policy):
    sink = MemorySink()
    summary = run_episode(_cfg(), sink, policy_name=policy)
    cfg = _cfg()
    assert summary["n_rounds_simulated"] == pytest.approx(1.0, abs=1e-3)
    assert len(sink.tables["targets"]) == 72 * cfg.cells.targets_per_cell
    assert sink.tables["states"] and sink.tables["actions"]


def test_deterministic_log(tmp_path, greedy_log):
    """Same seed -> identical log files, byte for byte (timing.json excluded)."""
    again = tmp_path / "again"
    run_episode(_cfg(), LogSink(again), policy_name="greedy")
    names = sorted(p.name for p in greedy_log.iterdir() if p.name != "timing.json")
    assert names == sorted(p.name for p in again.iterdir() if p.name != "timing.json")
    for n in names:
        assert (greedy_log / n).read_bytes() == (again / n).read_bytes(), n


def test_policy_seed_does_not_change_environment():
    a, b = MemorySink(), MemorySink()
    run_episode(_cfg(), a, policy_name="random")
    run_episode(_cfg(), b, policy_name="random", seed_overrides={"policy": 12345})
    assert a.tables["targets"] == b.tables["targets"]
    assert a.meta["satellites"] == b.meta["satellites"]
    assert a.tables["states"][0] == b.tables["states"][0]  # same initial state
    assert a.tables["actions"] != b.tables["actions"]


def test_master_seed_changes_targets():
    a, b = MemorySink(), MemorySink()
    run_episode(_cfg(rounds=1), a)
    run_episode(_cfg(rounds=1, seed=1), b)
    assert a.tables["targets"] != b.tables["targets"]


def test_log_readable_and_sane(greedy_log):
    log = read_log(greedy_log)
    cfg = _cfg()
    assert log["meta"]["log_schema_version"] == 0
    assert log["meta"]["versions"]["bsk_rl"] == "1.3.12"
    assert log["acquisitions"], "greedy should image something in one orbit"
    # no acquisition beyond the maximum off-nadir angle (small tolerance for pointing error)
    assert max(a["off_nadir_deg"] for a in log["acquisitions"]) <= cfg.satellite.max_off_nadir_deg + 0.5
    ids = {t["target_id"] for t in log["targets"]}
    assert all(a["target_id"] in ids for a in log["acquisitions"])
    ts = [s["t"] for s in log["states"]]
    assert ts == sorted(ts)
    assert all(0.0 <= s["battery"] <= 1.0 and 0.0 <= s["storage"] <= 1.0 for s in log["states"])


def test_downlinks_only_with_station_in_view(tmp_path):
    """On the 4-satellite scenario, memory only decreases during downlinks to a visible station."""
    out = tmp_path / "w4"
    run_episode(_cfg("walker_4sat", rounds=3), LogSink(out), policy_name="greedy")
    log = read_log(out)
    assert log["downlinks"]
    stations = {g["name"] for g in log["meta"]["ground_stations"]}
    assert all(d["station"] in stations for d in log["downlinks"])
    windows = {}
    for d in log["downlinks"]:
        windows.setdefault(d["sat"], []).append((d["t0"], d["t1"]))
    by_sat = {}
    for s in log["states"]:
        by_sat.setdefault(s["sat"], []).append(s)
    for sat, rows in by_sat.items():
        for prev, cur in zip(rows, rows[1:]):
            if cur["storage"] < prev["storage"] - 1e-9:
                assert any(t0 <= prev["t"] and cur["t"] <= t1 for t0, t1 in windows.get(sat, [])), (sat, prev["t"])
