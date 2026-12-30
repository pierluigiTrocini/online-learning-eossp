"""Where a result comes from: git commit, source code and package versions."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=_PROJECT_ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit() -> str | None:
    return _git("rev-parse", "HEAD") or None


def git_dirty() -> bool | None:
    """True if tracked files differ from the commit; None if git is not available."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return None if status is None else bool(status)


def source_fingerprint() -> str:
    """Hash of the Python files of the package. Unlike the commit, it does not change with the
    documentation, and it sees the changes not committed yet."""
    root, h = Path(__file__).resolve().parent, hashlib.blake2b(digest_size=16)
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def package_versions(*packages: str) -> dict[str, str]:
    """Versions of Python and of ``packages`` (distribution names); nothing is imported."""
    return dict(python=platform.python_version(), **{p.replace("-", "_"): version(p) for p in packages})
