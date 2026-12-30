"""Variants of an environment: correlated clouds (D7) and longer or shorter delays."""

from __future__ import annotations

from collections.abc import Sequence

from eosol.online.config import OnlineConfig

CORRELATIONS = (0.0, 0.1, 0.3)
DELAYS = (0, 3, 6)


def variants(cfg: OnlineConfig, correlations: Sequence[float] = CORRELATIONS, delays: Sequence[int] = DELAYS) -> list[OnlineConfig]:
    """``cfg`` itself (``<name>_base``), then one change at a time: ρ with the delay of ``cfg``, δ_max with its ρ.

    The values that ``cfg`` already has are not repeated. Every variant is validated again: a
    window too short for the longest delay is an error.
    """
    raw = cfg.model_dump()
    out = [("base", {})]
    out += [(f"rho{x:g}", {"outcomes": {**raw["outcomes"], "cloud_correlation": x}}) for x in correlations if x != cfg.outcomes.cloud_correlation]
    out += [(f"delay{x}", {"max_delay_rounds": x}) for x in delays if x != cfg.max_delay_rounds]
    return [OnlineConfig.model_validate({**raw, **change, "name": f"{cfg.name}_{name}"}) for name, change in out]
