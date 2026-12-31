"""Point M6: data of the web viewer about the learning. The JavaScript runs in node; without node the test is skipped."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from closed_loop import TS, UCB, scenario

from eosol.core.cells import CellGrid
from eosol.logging.episode_log import LogSink, read_log
from eosol.sim.episode import run_episode

ROOT = Path(__file__).parents[1]
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Logs of four episodes, and what the viewer must show."""
    folder = tmp_path_factory.mktemp("viewer")
    regret = {}
    for name, policy in (("ucb", UCB), ("greedy", "greedy"), ("pi", "known_theta"), ("ts", TS)):  # π* before the last one only
        regret[name] = run_episode(scenario(), LogSink(folder / name), policy=policy, references=folder / "reference")["regret"]
    theta = [r["theta"] for r in read_log(folder / "ucb")["theta"]]
    changes = [t for t in range(2, 5) if theta[t - 1] != theta[t - 2]]
    assert changes
    rng = np.random.default_rng(0)
    points = [(g, float(a), float(b)) for g in (30.0, 45.0) for a, b in zip(rng.uniform(-90, 90, 40), rng.uniform(-180, 180, 40))]
    points += [(30.0, -90.0, -180.0), (30.0, 0.0, 0.0), (30.0, 89.999, 179.999)]
    (folder / "expected.json").write_text(json.dumps(dict(cells=[(g, a, b, int(CellGrid(g).cell_of(a, b))) for g, a, b in points], regret=regret, changes=changes)))
    return folder


@pytest.mark.skipif(NODE is None, reason="node is not installed: the JavaScript of the viewer is not tested")
def test_viewer_data(data):
    scripts = [str(ROOT / "tests/viewer" / f"{name}.test.mjs") for name in ("learning", "assignment")]
    out = subprocess.run([NODE, "--test", *scripts], capture_output=True, text=True, env={**os.environ, "EOSOL_VIEWER_DATA": str(data)}, timeout=120)
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-2000:]
