"""Episode log on disk; the tables of every schema version are in :mod:`eosol.logging.events`.

Layout of one run folder::

    meta.json            resolved config, seeds, package versions, git commit (deterministic)
    timing.json          wall-clock times (excluded from determinism checks)
    summary.json         end-of-episode counters
    <table>.jsonl        one JSON object per line, tables of TABLES

JSON Lines for now; the reader API (:func:`read_log`) stays the same if Parquet is added.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from eosol.logging.events import LOG_SCHEMA_VERSION, TABLES, EventSink


def _dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class LogSink(EventSink):
    """Writes the episode log into ``run_dir`` (replaced if it exists)."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self._files: dict[str, Any] = {}

    def start(self, meta):
        if self.run_dir.exists():
            shutil.rmtree(self.run_dir)
        self.run_dir.mkdir(parents=True)
        meta = {"log_schema_version": LOG_SCHEMA_VERSION, **meta}
        (self.run_dir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")
        for t in TABLES:
            self._files[t] = (self.run_dir / f"{t}.jsonl").open("w", encoding="utf-8")

    def emit(self, table, row):
        if table not in self._files:
            self._files[table] = (self.run_dir / f"{table}.jsonl").open("w", encoding="utf-8")
        self._files[table].write(_dump(row) + "\n")

    def close(self, summary):
        for f in self._files.values():
            f.close()
        timing = summary.pop("timing", {})
        (self.run_dir / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2), encoding="utf-8")
        (self.run_dir / "timing.json").write_text(json.dumps(timing, sort_keys=True, indent=2), encoding="utf-8")


def read_log(run_dir: str | Path) -> dict[str, Any]:
    """Read a run folder: ``{"meta": ..., "summary": ..., "timing": ..., <table>: [rows]}``."""
    run_dir = Path(run_dir)
    out: dict[str, Any] = {}
    for name in ("meta", "summary", "timing"):
        p = run_dir / f"{name}.json"
        out[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    for p in sorted(run_dir.glob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            out[p.stem] = [json.loads(line) for line in f if line.strip()]
    return out
