"""Seed manager: independent random streams derived from one master seed.

Rules (CLAUDE.md, A17):
- never use global random state in eosol code;
- each source of randomness has its own named stream;
- per-task outcomes come from :meth:`SeedManager.uniform_for`, which depends only on
  (master seed, stream, key) and not on the order or number of previous calls.
  This gives common random numbers across algorithms run on the same seed (A17).
"""

from __future__ import annotations

import hashlib
from typing import Hashable, Iterable

import numpy as np

#: Named streams of the framework. ``bsk`` seeds BSK-RL's own (global) NumPy state.
STREAMS: tuple[str, ...] = (
    "orbits",
    "targets",
    "clouds",
    "noise",
    "priorities",
    "arrivals",
    "emergency",
    "policy",
    "battery",
    "bsk",
    "instance",
    "theta",
    "delays",
    "cloud_field",
)


def _stable_int(*parts: Hashable, bits: int = 64) -> int:
    """Process-independent hash of ``parts`` (unlike the built-in ``hash``)."""
    text = "\x1f".join(repr(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(text, digest_size=bits // 8).digest(), "little")


class SeedManager:
    """Derive independent generators and per-key uniforms from ``master_seed``.

    Args:
        master_seed: Non-negative integer.
        overrides: Optional per-stream seeds replacing the derived ones, e.g.
            ``{"policy": 7}`` to change only the policy randomness.
    """

    def __init__(self, master_seed: int, overrides: dict[str, int] | None = None) -> None:
        if master_seed < 0:
            raise ValueError("master_seed must be non-negative")
        self.master_seed = int(master_seed)
        self.overrides = dict(overrides or {})
        unknown = set(self.overrides) - set(STREAMS)
        if unknown:
            raise ValueError(f"unknown streams: {sorted(unknown)}")
        self._generators: dict[str, np.random.Generator] = {}

    def _check(self, stream: str) -> None:
        if stream not in STREAMS:
            raise ValueError(f"unknown stream {stream!r}; known: {STREAMS}")

    def stream_seed(self, stream: str) -> int:
        """Integer seed of ``stream`` (derived from the master seed unless overridden)."""
        self._check(stream)
        if stream in self.overrides:
            return int(self.overrides[stream])
        return _stable_int("eosol", self.master_seed, stream) % 2**32

    def generator(self, stream: str) -> np.random.Generator:
        """Sequential generator of ``stream``; the same object is returned on every call."""
        if stream not in self._generators:
            self._generators[stream] = np.random.default_rng(self.stream_seed(stream))
        return self._generators[stream]

    def fresh_generator(self, stream: str) -> np.random.Generator:
        """New generator of ``stream`` at its initial state (independent of past draws)."""
        return np.random.default_rng(self.stream_seed(stream))

    def generator_for(self, stream: str, key: str) -> np.random.Generator:
        """New generator that depends only on (stream seed, key).

        Consumers of the same stream (e.g. two learners on ``policy``) do not affect each other.
        """
        return np.random.default_rng(_stable_int("g", self.stream_seed(stream), key))

    def uniform_for(self, stream: str, key: Hashable | Iterable[Hashable]) -> float:
        """U ~ Uniform[0, 1) that depends only on (stream seed, key) (A17).

        For the outcomes of a task the key is its id string (:func:`eosol.core.tasks.task_id`),
        in the simulator and in the abstract level alike. Use built-in types only: the hash is
        taken on ``repr``, and ``np.int64(5)`` and ``5`` have different ones.
        """
        parts = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        return _stable_int("u", self.stream_seed(stream), *parts) / 2.0**64

    @property
    def bsk_seed(self) -> int:
        """Seed passed to BSK-RL ``reset``. It controls only BSK-RL's internal draws."""
        return self.stream_seed("bsk")
