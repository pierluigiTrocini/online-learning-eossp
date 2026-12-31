"""State of a learner on disk: what it learned in an episode, to start another one from there.

The file also says where the state comes from. An episode that starts from a saved state is
marked ``warm_start`` in its metadata: do not compare it with learners that start from nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eosol.config.models import ScenarioConfig
from eosol.policies.plans import LearnerPolicy

STATE_VERSION = 1


def _learner(policy: LearnerPolicy) -> Any:
    if not hasattr(policy.learner, "state_dict"):
        raise ValueError(f"policy {policy.name!r} has no state to save or load: it does not learn")
    return policy.learner


def save_state(path: str | Path, policy: LearnerPolicy, cfg: ScenarioConfig, t: int) -> None:
    """Write the state of ``policy`` before the decision of round ``t``."""
    state = _learner(policy).state_dict(t)
    content = dict(version=STATE_VERSION, scenario=cfg.name, seed=cfg.seed, t=t, gamma_deg=cfg.cells.gamma_deg, label=policy.name, state=state)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, allow_nan=False), encoding="utf-8")


def read_state(path: str | Path) -> dict[str, Any]:
    """Content of a state file; ValueError when it is not one."""
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        if content["version"] == STATE_VERSION and {"scenario", "seed", "t", "gamma_deg", "label", "state"} <= set(content) and {"learner", "params", "observations"} <= set(content["state"]):
            return content
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        pass
    raise ValueError(f"{Path(path).name} is not a learner state of version {STATE_VERSION}")


def list_states(folder: str | Path) -> list[dict[str, Any]]:
    """What the state files of ``folder`` hold, by name. Other files are left out."""
    out = []
    for path in sorted(Path(folder).glob("*.json")):
        try:
            x = read_state(path)
        except ValueError:
            continue
        params = x["state"]["params"]
        out.append(dict(
            name=path.name, kind=x["state"]["learner"], label=x["label"], window=params.get("window"), xi=params.get("xi"),
            scenario=x["scenario"], seed=x["seed"], rounds=x["t"] - 1, gamma_deg=x["gamma_deg"],
        ))
    return out


def load_state(path: str | Path, policy: LearnerPolicy, cfg: ScenarioConfig) -> dict[str, Any]:
    """Put the state of the file into ``policy``, about to decide round 1. Returns its origin, for the metadata.

    The random generator stays the one of the new episode. A state of another learner, with other
    parameters or other cells, is an error.
    """
    content = read_state(path)
    if content["gamma_deg"] != cfg.cells.gamma_deg:
        raise ValueError(f"the saved state has cells of {content['gamma_deg']:g} degrees, the scenario of {cfg.cells.gamma_deg:g}")
    _learner(policy).load_state_dict(content["state"], 1, restore_rng=False)
    return dict(scenario=content["scenario"], seed=content["seed"], rounds=content["t"] - 1, label=content["label"], observations=sum(x[2] for x in content["state"]["observations"]))
