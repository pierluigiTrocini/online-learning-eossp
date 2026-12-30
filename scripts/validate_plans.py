"""Execute in BSK-RL the plans of an abstract episode (instances of extract_instances.py).

Example:
    uv run python scripts/validate_plans.py --instances outputs/instances/skysat_dev_6sat --learner ucb_window
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eosol.bridge.validate import validate_plans
from eosol.config import load_config
from eosol.logging.episode_log import LogSink
from eosol.online.config import load_online_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", required=True, type=Path, help="folder written by extract_instances.py")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learner", default="known_theta", help="label of a learner of experiment.yaml, or known_theta (π*)")
    p.add_argument("--out", type=Path, default=None, help="also write the log of the simulated episode, for the viewer")
    args = p.parse_args()
    scenario, online = load_config(args.instances / "scenario.yaml", seed=args.seed), load_online_config(args.instances / "experiment.yaml")
    print(json.dumps(validate_plans(scenario, online, args.learner, LogSink(args.out) if args.out else None), indent=2))


if __name__ == "__main__":
    main()
