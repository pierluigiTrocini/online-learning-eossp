"""Measurable part of the visual checklist (plan 01, §4.3) on a fresh 3-orbit walker_4sat log."""

import importlib.util
from pathlib import Path

from eosol.config import load_config
from eosol.logging.episode_log import LogSink
from eosol.sim.episode import run_episode

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("check_episode", ROOT / "scripts" / "check_episode.py")
check_episode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_episode)


def test_checklist_passes(tmp_path):
    cfg = load_config(ROOT / "configs" / "scenarios" / "walker_4sat.yaml")
    cfg = cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": 3})})
    run_episode(cfg, LogSink(tmp_path / "w4"), policy_name="greedy")
    results = check_episode.check(tmp_path / "w4")
    failed = [(n, d) for n, ok, d in results if not ok]
    assert not failed, failed
    assert any(n.startswith("3 battery") and "eclipse" in d and "not checkable" not in d for n, _, d in results)
