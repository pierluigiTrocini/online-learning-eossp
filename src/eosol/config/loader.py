"""Load and validate a scenario YAML file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from eosol.config.models import ScenarioConfig


def load_config(path: str | Path, **overrides: Any) -> ScenarioConfig:
    """Read ``path`` and validate it.

    Args:
        path: Scenario YAML file.
        overrides: Top-level keys replaced before validation (e.g. ``seed=3``);
            ``None`` values are ignored.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the scenario must be a YAML mapping")
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return ScenarioConfig.model_validate(raw)
