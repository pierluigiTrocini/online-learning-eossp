"""Regret against π* on the same seed: (A18), (A20), (A21), and regret per round.

Trajectory regret (A21): π* follows its own history, so it also pays for the targets that the
learner served earlier. Regret per round: x*, the plan of the oracle for the true μ_p, on the same
problem the learner has in front of it; it measures only the choice of the round.

π* is defined with an exact oracle; here it uses the oracle of the experiment and it is myopic,
so it is NOT an upper bound and the regret may be negative. Rounds of the emergency channel
(t ∈ E) do not count.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np

from eosol.online.env import RoundResult

REFERENCE = "known_theta"
EXACT_REFERENCE = "known_theta_exact"  # π* of (A19), with the exact oracle


def reference_label(oracle: str) -> str:
    """Description of π* with the oracle of the experiment."""
    return f"known θ, {oracle} oracle"


#: Columns of ``rounds.csv``.
COLUMNS = (
    "seed", "learner", "t", "controlled", "reward", "mean_reward", "regret", "pseudo_regret", "per_round_regret",
    "n_visible", "n_tasks", "n_successes", "n_duplicates", "memory_use", "energy_use", "certified_ratio",
)


def regret_rows(seed: int, learner: str, results: Sequence[RoundResult], reference: Sequence[RoundResult]) -> list[dict]:
    """One row per round. ``regret`` and ``pseudo_regret`` are the terms of the round, not cumulated.

    A target already in D*_t has μ_p = 0, for the learner and for π* alike.
    """
    rows = []
    for r, ref in zip(results, reference, strict=True):
        if (r.t, r.controlled) != (ref.t, ref.controlled):
            raise ValueError("learner and reference do not have the same rounds")
        k = float(r.controlled)
        rows.append(dict(seed=seed, learner=learner, **asdict(r), regret=k * (ref.reward - r.reward), pseudo_regret=k * (ref.mean_reward - r.mean_reward)))
    return rows


def cumulative(rows: Sequence[dict], learner: str, column: str) -> np.ndarray:
    """Cumulated ``column`` of a learner, shape (seeds, H)."""
    by_seed: dict[int, list[float]] = {}
    for r in rows:
        if r["learner"] == learner:
            by_seed.setdefault(r["seed"], []).append(r[column])
    return np.cumsum(np.array([by_seed[s] for s in sorted(by_seed)]), axis=1)


def mean_and_stderr(x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Mean over the seeds (first axis) and its standard error; None with a single seed."""
    n = len(x)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else None


def alpha_regret(rows: Sequence[dict], learner: str, alpha: float) -> np.ndarray:
    """α-regret (A24) of each seed: α·Σ μ(π*) − Σ μ(π), with π* on the exact oracle."""
    def total(name: str) -> np.ndarray:
        return cumulative([{**r, "mean_reward": r["mean_reward"] * r["controlled"]} for r in rows if r["learner"] == name], name, "mean_reward")[:, -1]

    return alpha * total(EXACT_REFERENCE) - total(learner)


def summarize(rows: Sequence[dict]) -> dict[str, dict]:
    """Final values per learner: mean over the seeds and standard error."""
    out: dict[str, dict] = {}
    for name in dict.fromkeys(r["learner"] for r in rows):
        mine = [r for r in rows if r["learner"] == name]
        stats = {}
        for column in ("reward", "regret", "pseudo_regret", "per_round_regret"):
            if any(r[column] is None for r in mine):  # regret per round not computed
                stats[column] = None
                continue
            mean, err = mean_and_stderr(cumulative(rows, name, column)[:, -1])
            stats[column] = dict(mean=round(float(mean), 6), stderr=None if err is None else round(float(err), 6))
        per_round = {c: round(float(np.mean([r[c] for r in mine])), 4) for c in ("n_visible", "n_tasks", "n_successes", "n_duplicates")}
        ratios = [r["certified_ratio"] for r in mine if r["certified_ratio"] is not None]
        stats["certified_ratio"] = dict(mean=round(float(np.mean(ratios)), 6), min=round(min(ratios), 6)) if ratios else None
        out[name] = dict(**stats, per_round=per_round, max_memory_use=max(r["memory_use"] for r in mine), max_energy_use=round(max(r["energy_use"] for r in mine), 6))
    return out
