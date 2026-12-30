"""Step M7.3: variants of the environments."""

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from eosol.online.config import load_online_config
from eosol.online.sensitivity import variants

ROOT = Path(__file__).parents[2]
WIDE = load_online_config(ROOT / "configs" / "online" / "wide_drift.yaml")


def test_one_change_at_a_time():
    out = variants(WIDE)
    assert [x.name for x in out] == [f"wide_drift_{x}" for x in ("base", "rho0.1", "rho0.3", "delay0", "delay6")]
    assert [(x.outcomes.cloud_correlation, x.max_delay_rounds) for x in out] == [(0, 3), (0.1, 3), (0.3, 3), (0, 0), (0, 6)]
    for x in out:
        same = {"name": WIDE.name, "max_delay_rounds": 3, "outcomes": x.outcomes.model_copy(update={"cloud_correlation": 0.0})}
        assert x.model_copy(update=same) == WIDE


def test_a_window_too_short_is_refused():
    assert variants(WIDE, [], [19])  # W = 40 = 2·(19 + 1)
    with pytest.raises(ValidationError, match="at least 42"):
        variants(WIDE, [], [20])


def test_command_and_resume(tmp_path):
    text = (ROOT / "configs/online/synthetic_small.yaml").read_text().replace("n_rounds: 200", "n_rounds: 6")
    (tmp_path / "x.yaml").write_text(text.replace("name: synthetic_small", "name: x"))
    cmd = [sys.executable, str(ROOT / "scripts/run_sensitivity.py"), "--configs", str(tmp_path / "x.yaml"), "--correlations", "0", "0.3", "--delays", "2", "--seeds", "2", "--out", str(tmp_path / "out")]
    first = subprocess.run(cmd, check=True, capture_output=True, text=True).stderr
    assert first.count("0 of 2 seeds already") == 3
    tables = {p.parent.name: p.read_bytes() for p in (tmp_path / "out").glob("*/rounds.csv")}
    assert set(tables) == {"x_base", "x_rho0.3", "x_delay2"} and len(set(tables.values())) == 3
    assert subprocess.run(cmd, check=True, capture_output=True, text=True).stderr.count("2 of 2 seeds already") == 3
    assert tables == {p.parent.name: p.read_bytes() for p in (tmp_path / "out").glob("*/rounds.csv")}
