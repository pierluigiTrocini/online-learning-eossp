"""Completed seeds on disk, so that an interrupted experiment can be resumed.

One JSON file per seed, with full precision: a resumed experiment writes the same tables as one
that was never interrupted. A seed is reused only by the same experiment: same configuration
(number of seeds aside), same source code and same versions of the numerical packages.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from eosol.online.config import OnlineConfig, StoredInstances
from eosol.provenance import package_versions, source_fingerprint

SeedResult = tuple[list[dict], dict, Counter]  # rows, record of the seed, times [s]


def _write(path: Path, content: dict) -> None:
    """Write to a temporary file, then rename: an interruption never leaves half a file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(content, default=lambda x: x.item()), encoding="utf-8")  # NumPy scalars
    tmp.replace(path)


class SeedCache:
    """Folder of the completed seeds of one experiment.

    Args:
        folder: Created if missing.
        cfg: Configuration of the experiment.

    Raises:
        ValueError: The folder belongs to another experiment. Nothing is deleted or overwritten.
    """

    def __init__(self, folder: str | Path, cfg: OnlineConfig) -> None:
        self.folder, self._instances = Path(folder), cfg.instance.folder if isinstance(cfg.instance, StoredInstances) else None
        key = dict(config=cfg.model_dump(mode="json", exclude={"n_seeds", "first_seed"}), code=source_fingerprint(), versions=package_versions("numpy", "scipy"))
        path = self.folder / "key.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if wrong := [k for k, v in key.items() if saved.get(k) != v]:
                raise ValueError(f"{self.folder} holds the seeds of another experiment (different {', '.join(wrong)}): choose another output folder")
        elif any(self.folder.glob("seed*.json")):
            raise ValueError(f"{self.folder} holds seeds of an unknown experiment: choose another output folder")
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            _write(path, key)

    def _path(self, seed: int) -> Path:
        return self.folder / f"seed{seed:03d}.json"

    def _instance_digest(self, seed: int) -> str | None:
        """Content of the stored instance of the seed; None when it is generated from the seed."""
        if self._instances is None:
            return None
        h = hashlib.blake2b(digest_size=16)
        for f in sorted((self._instances / f"seed{seed:03d}").iterdir()):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
        return h.hexdigest()

    def load(self, seed: int) -> SeedResult | None:
        """Result of a completed seed, or None."""
        if not self._path(seed).exists():
            return None
        x = json.loads(self._path(seed).read_text(encoding="utf-8"))
        if x["instance"] != self._instance_digest(seed):
            raise ValueError(f"the stored instance of seed {seed} has changed since {self._path(seed)} was written: choose another output folder")
        return x["rows"], x["info"], Counter(x["timing"])

    def save(self, seed: int, result: SeedResult) -> None:
        rows, info, timing = result
        _write(self._path(seed), dict(instance=self._instance_digest(seed), rows=rows, info=info, timing=timing))
