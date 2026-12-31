"""Repeat episodes of the simulator in the abstract level, with the measured delays, and compare the plans.

Example:
    uv run python scripts/compare_levels.py runs/skysat_dev_6sat-s0-ucb_window

The exit code is 1 when the plans differ and no lost task explains it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eosol.bridge.coherence import compare_levels
from eosol.logging.episode_log import read_log


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", help="folders written by run_episode.py with a learner")
    args = p.parse_args()
    results = []
    for folder in args.runs:
        try:
            results.append(compare_levels(read_log(folder)))
        except ValueError as e:
            p.error(f"{folder}: {e}")
        print(json.dumps(results[-1], indent=2))
    sys.exit(not all(r["explained"] for r in results))


if __name__ == "__main__":
    main()
