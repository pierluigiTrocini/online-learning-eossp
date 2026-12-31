"""Step 3 of point 2: live server (SSE). Live = replay; pacing never changes the data."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
from pathlib import Path

import pytest
from closed_loop import TS, UCB, scenario

from eosol.config import load_config
from eosol.live.hub import LiveHub
from eosol.live.server import make_server
from eosol.logging.episode_log import LogSink, read_log
from eosol.logging.events import NOT_STREAMED, EventSink
from eosol.sim.episode import run_episode

SCEN = Path(__file__).parents[1] / "configs" / "scenarios"


def _cfg(rounds: int = 1, seed: int = 0):
    cfg = load_config(SCEN / "minimal_1sat.yaml", seed=seed)
    return cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": rounds})})


class Live:
    """A hub + HTTP server on a free port, run in background threads."""

    def __init__(self, tmp: Path, **hub_kw) -> None:
        self.hub = LiveHub(_cfg(), runs_root=tmp, **hub_kw)
        self.server = make_server(self.hub, "127.0.0.1", 0, learners=[UCB, TS])
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.hub.start()

    def get(self, path: str):
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.loads(r.read())

    def post(self, path: str, body) -> tuple[int, dict]:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def stream(self, until_event: str, max_s: float = 60.0) -> list[tuple[str, dict]]:
        """Read SSE events until (and including) the first ``until_event``."""
        out: list[tuple[str, dict]] = []
        deadline = time.monotonic() + max_s
        with urllib.request.urlopen(self.url + "/stream", timeout=max_s) as r:
            event = None
            for raw in r:
                line = raw.decode().rstrip("\n")
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    out.append((event, json.loads(line[6:])))
                    if event == until_event:
                        return out
                if time.monotonic() > deadline:
                    break
        raise AssertionError(f"no {until_event!r} event within {max_s} s")

    def close(self) -> None:
        self.hub.shutdown()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def live(tmp_path):
    lv = Live(tmp_path, speed=None)
    yield lv
    lv.close()


def _files(run_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(run_dir.iterdir()) if p.name != "timing.json"}


def test_live_equals_replay_and_offline(live, tmp_path):
    """Rows streamed over SSE == the live log on disk == an offline run with the same seed."""
    assert live.hub.wait_episode(1)
    events = live.stream("end")  # snapshot of the finished episode
    kinds = [e for e, _ in events]
    assert kinds[:2] == ["status", "meta"] and kinds[-1] == "end"
    streamed: dict[str, list] = {}
    for e, d in events:
        if e == "rows":
            for table, row in d["rows"]:
                streamed.setdefault(table, []).append(row)
    run_dir = Path(live.hub.status()["run_dir"])
    log = read_log(run_dir)
    for table, rows in streamed.items():
        assert rows == log[table], table
    assert set(streamed) >= {"targets", "states", "actions"}

    offline = tmp_path / "offline"
    run_episode(_cfg(), LogSink(offline), policy="greedy")
    assert _files(run_dir) == _files(offline)


def test_speed_does_not_change_data(tmp_path):
    lv = Live(tmp_path / "a", speed=40_000.0)  # 1 orbit ≈ 0.15 s of pacing
    try:
        assert lv.hub.wait_episode(1)
        paced = Path(lv.hub.status()["run_dir"])
    finally:
        lv.close()
    fast = tmp_path / "fast"
    run_episode(_cfg(), LogSink(fast), policy="greedy")
    assert _files(paced) == _files(fast)


def test_pause_and_resume(tmp_path):
    lv = Live(tmp_path, speed=2_000.0)  # 1 orbit ≈ 3 s
    try:
        time.sleep(0.8)
        lv.post("/control", {"action": "pause"})
        time.sleep(0.4)
        t_paused = lv.get("/status")["t"]
        time.sleep(1.0)
        st = lv.get("/status")
        assert st["paused"] and st["t"] == t_paused and not st["done"]
        lv.post("/control", {"action": "resume"})
        time.sleep(0.8)
        assert lv.get("/status")["t"] > t_paused
    finally:
        lv.close()


def test_restart_with_seed_and_policy(live):
    assert live.hub.wait_episode(1)
    code, st = live.post("/control", {"action": "restart", "seed": 3, "policy": "random"})
    assert code == 200
    assert live.hub.wait_episode(2)
    st = live.get("/status")
    assert (st["episode_id"], st["seed"], st["policy"]) == (2, 3, "random")
    events = live.stream("meta")
    assert events[-1][1]["episode_id"] == 2 and events[-1][1]["meta"]["seed"] == 3


def test_bad_control_and_scenario_leave_episode_untouched(live):
    assert live.hub.wait_episode(1)
    assert live.post("/control", {"action": "fly"})[0] == 400
    assert live.post("/control", {"action": "speed", "speed": -1})[0] == 400
    code, body = live.post("/scenario", {"config": {"name": "x"}})
    assert code == 400 and body["errors"] and any("horizon" in e for e in body["errors"])
    code, body = live.post("/scenario", {"name": "does_not_exist"})
    assert code == 400
    time.sleep(0.5)
    assert live.get("/status")["episode_id"] == 1


def test_valid_scenario_restarts(live):
    assert live.hub.wait_episode(1)
    cfg = _cfg(rounds=1, seed=5).model_dump(mode="json")
    code, body = live.post("/scenario", {"config": cfg})
    assert code == 200 and body["seed"] == 5
    assert live.hub.wait_episode(2)
    assert live.get("/config")["seed"] == 5
    assert "minimal_1sat" in live.get("/scenarios")


def test_snapshot_mid_episode(tmp_path):
    """A client joining mid-episode receives all rows produced so far, then new ones."""
    lv = Live(tmp_path, speed=3_000.0)
    try:
        time.sleep(1.0)
        events = lv.stream("end", max_s=30)
        assert lv.hub.wait_episode(1)
        streamed = [row for e, d in events if e == "rows" for row in d["rows"]]
        log = read_log(Path(lv.hub.status()["run_dir"]))
        n_rows = sum(len(v) for k, v in log.items() if k not in ("meta", "summary", "timing", *NOT_STREAMED))
        assert len(streamed) == n_rows
        assert sum(1 for e, _ in events if e == "rows") > 2  # snapshot + live steps
    finally:
        lv.close()


def test_live_learner(live, tmp_path):
    """A learner given as JSON: same data as offline, and it stays when a restart does not name a policy."""
    assert live.hub.wait_episode(1)
    cfg = scenario(rounds=2)
    body = dict(config=cfg.model_dump(mode="json"), policy=UCB.model_dump())
    assert live.post("/scenario", {**body, "policy": {"kind": "ucb"}})[0] == 400
    assert live.post("/control", {"action": "restart", "policy": UCB.model_dump()})[0] == 400  # the running scenario has no joint plans
    assert live.post("/scenario", body)[0] == 200
    assert live.hub.wait_episode(2)
    st = live.get("/status")
    run_episode(cfg, LogSink(tmp_path / "offline"), policy=UCB)
    assert st["policy"] == "ucb_window" and st["error"] is None and _files(Path(st["run_dir"])) == _files(tmp_path / "offline")
    log, streamed = read_log(st["run_dir"]), {}
    for table, row in (x for e, d in live.stream("end") if e == "rows" for x in d["rows"]):
        streamed.setdefault(table, []).append(row)
    for table in ("learner_cells", "choices", "regret"):
        assert streamed[table] == log[table] != []
    assert live.post("/control", {"action": "restart", "seed": 1})[0] == 200
    assert live.hub.wait_episode(3) and live.get("/status")["policy"] == "ucb_window"
    code, answer = live.post("/scenario", {"name": "minimal_1sat"})  # the learner would stay, but it cannot run there
    assert code == 400 and "joint_plan" in answer["errors"][0]


def test_initial_state(live, tmp_path):
    """The states of runs/states/ are listed and loaded; a wrong one leaves the running episode alone."""
    assert live.hub.wait_episode(1)
    assert live.get("/learners") == [UCB.model_dump(), TS.model_dump()] and live.get("/states") == []
    cfg, folder = scenario(rounds=2), tmp_path / "states"
    run_episode(cfg, EventSink(), policy=UCB, save_to=folder / "ucb.json")
    run_episode(cfg, EventSink(), policy=TS, save_to=folder / "ts.json")
    (folder / "other.json").write_text("{}")
    (folder / "broken.json").write_text("{")
    (tmp_path / "outside.json").write_text((folder / "ucb.json").read_text())
    states = {x["name"]: x for x in live.get("/states")}
    assert list(states) == ["ts.json", "ucb.json"]
    assert states["ucb.json"] == dict(name="ucb.json", kind="ucb", label="ucb_window", window=40, xi=0.1, scenario="minimal_1sat", seed=0, rounds=2, gamma_deg=30)
    assert states["ts.json"]["kind"] == "thompson" and states["ts.json"]["xi"] is None

    body = dict(config=cfg.model_dump(mode="json"), policy=UCB.model_dump())
    for bad in ("ts.json", "missing.json", "other.json", "../outside.json", str(tmp_path / "outside.json"), "", 3, ["ucb.json"], {"a": 1}):
        code, answer = live.post("/scenario", {**body, "load_state": bad})
        assert code == 400 and answer["errors"], bad
    assert live.post("/scenario", {**body, "policy": "known_theta", "load_state": "ucb.json"})[0] == 400
    time.sleep(0.4)
    assert live.get("/status")["episode_id"] == 1

    assert live.post("/scenario", {**body, "load_state": "ucb.json"})[0] == 200
    assert live.hub.wait_episode(2)
    st = live.get("/status")
    meta = read_log(st["run_dir"])["meta"]
    assert (st["load_state"], st["learner"], st["error"]) == ("ucb.json", UCB.model_dump(), None)
    assert (meta["warm_start"]["scenario"], meta["warm_start"]["rounds"]) == ("minimal_1sat", 2)
    assert live.post("/control", {"action": "restart"})[0] == 200  # nothing said about the state: from nothing
    assert live.hub.wait_episode(3) and live.get("/status")["load_state"] is None
    assert read_log(live.get("/status")["run_dir"])["meta"]["warm_start"] is None
