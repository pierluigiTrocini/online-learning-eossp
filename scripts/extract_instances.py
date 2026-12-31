"""Extract abstract instances from a BSK-RL scenario, one per seed, ready for run_online.py.

The folder gets one instance per seed, ``scenario.yaml`` (resolved) and ``experiment.yaml``.

Example:
    uv run python scripts/extract_instances.py --config configs/scenarios/skysat_dev_6sat.yaml --seeds 5
    uv run python scripts/run_online.py --config outputs/instances/skysat_dev_6sat/experiment.yaml
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from eosol.bridge.extract import extract_instance, online_config, with_steady_flow
from eosol.config import load_config
from eosol.online.instance import competition_ratio


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--seeds", type=int, default=1, help="number of seeds")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=None, help="override horizon.n_rounds")
    p.add_argument("--arrivals-per-round", type=int, default=None, help="replace the arrivals with a steady flow of requests; adds _flowN to the name")
    p.add_argument("--lifetime-rounds", type=float, default=None, help="deadline of the requests of that flow, in rounds after the arrival")
    p.add_argument("--out", type=Path, default=None, help="folder (default: outputs/instances/<name>)")
    args = p.parse_args()
    if (args.arrivals_per_round is None) != (args.lifetime_rounds is None):
        p.error("--arrivals-per-round and --lifetime-rounds go together")

    cfg = load_config(args.config)
    if args.arrivals_per_round is not None:
        cfg = with_steady_flow(cfg, args.arrivals_per_round, args.lifetime_rounds)
    if args.rounds is not None:
        cfg = cfg.model_validate({**cfg.model_dump(), "horizon": {**cfg.horizon.model_dump(), "n_rounds": args.rounds}})
    out, seeds = args.out or Path("outputs/instances") / cfg.name, range(args.first_seed, args.first_seed + args.seeds)
    for seed in seeds:
        c0 = time.perf_counter()
        inst = extract_instance(cfg.model_copy(update={"seed": seed}))
        inst.save(out / f"seed{seed:03d}")
        n = sum(len(r) for r in inst.rounds)
        print(f"seed {seed}: {len(inst.targets)} requests, {n / len(inst.rounds):.0f} tasks per round, "
              f"competition ratio {competition_ratio(inst):.2f}, {time.perf_counter() - c0:.1f} s")
    for name, model in (("scenario", cfg), ("experiment", online_config(cfg, out, seeds))):
        (out / f"{name}.yaml").write_text(yaml.safe_dump(model.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    print(f"instances: {out}")


if __name__ == "__main__":
    main()
