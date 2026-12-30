"""Targets lost because of a failed attempt: what the delay costs, and what excluding V_t adds.

A target photographed in round s has its outcome at the start of round r = s + δ + 1. If the
image failed, the target may have no other chance: this module counts those cases.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from eosol.online.instance import Instance


@dataclass(frozen=True)
class Attempt:
    """One executed task."""

    t: int  # s: round of execution
    target: int
    success: bool  # S (A27)
    arrival: int  # r = s + δ + 1: round at whose start the feedback is available


@dataclass(frozen=True)
class LostTargets:
    """Targets tried at least once, never with success, whose deadline is within the horizon.

    Only the last attempt counts. ``*_visible`` are the cases in which the target had a task while
    that attempt was in flight, in the rounds s+1..r−1: with V_t excluded that chance was
    blocked. The others are lost whatever the rule.
    """

    expired: int = 0  # b_i ≤ (r − 1)Π: the deadline passed while the outcome was in flight
    expired_visible: int = 0
    no_retry: int = 0  # outcome in time, but no task on the target from round r on
    no_retry_visible: int = 0


def lost_targets(inst: Instance, attempts: Iterable[Attempt]) -> LostTargets:
    """Classify the targets lost in an episode, from all its attempts (emergency included)."""
    last: dict[int, Attempt] = {}
    served = set()
    for a in attempts:
        served |= {a.target} if a.success else set()
        if a.target not in last or a.t > last[a.target].t:
            last[a.target] = a
    rounds: dict[int, list[int]] = {}  # rounds in which a target has a task
    for t, p in enumerate(inst.rounds, start=1):
        for i in np.unique(p.target).tolist():
            rounds.setdefault(i, []).append(t)
    n, period = dict.fromkeys(LostTargets.__dataclass_fields__, 0), inst.meta.period_s
    for i, a in last.items():
        deadline = inst.targets.deadline_s[i]
        if i in served or deadline > inst.meta.n_rounds * period:
            continue
        if deadline <= (a.arrival - 1) * period:
            kind = "expired"
        elif not any(t >= a.arrival for t in rounds[i]):
            kind = "no_retry"
        else:
            continue  # it could be tried again, but it was not chosen
        n[kind] += 1
        n[f"{kind}_visible"] += any(a.t < t < a.arrival for t in rounds[i])
    return LostTargets(**n)
