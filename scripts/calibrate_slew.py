"""Calibrate the transition time (A2) on BSK-RL and check timed acquisitions.

    uv run python scripts/calibrate_slew.py --config configs/scenarios/skysat_dev_6sat.yaml configs/scenarios/walker_4sat.yaml

One fit for all the scenarios given, because the platform is the same; one process each.
Prints the values to copy into ``satellite.slew`` of the scenario YAML. It changes no file.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np

from eosol.config import load_config
from eosol.config.models import ScenarioConfig, Slew
from eosol.sim.calibration import fit_slew, measure_acquisitions, measure_transitions


def _config(path: str, sat_orbits: int) -> ScenarioConfig:
    """Scenario shortened to about ``sat_orbits`` orbits in total over its satellites."""
    cfg = load_config(path)
    rounds = max(1, round(sat_orbits / cfg.n_satellites))
    return cfg.model_copy(update={"horizon": cfg.horizon.model_copy(update={"n_rounds": rounds})})


def _transitions(path: str, sat_orbits: int, seed: int) -> np.ndarray:
    return measure_transitions(_config(path, sat_orbits), seed)


def _acquisitions(path: str, sat_orbits: int, seed: int, slew: Slew) -> list[dict]:
    return measure_acquisitions(_config(path, sat_orbits), slew, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sat-orbits", type=int, default=12, help="orbits per scenario, summed over the satellites")
    args = parser.parse_args()

    with ProcessPoolExecutor(max_workers=min(4, len(args.config))) as pool:
        x = np.concatenate(list(pool.map(_transitions, args.config, repeat(args.sat_orbits), repeat(args.seed))))
        fit = fit_slew(x[:, 0], x[:, 1])
        margin, r = fit.margin_s(), fit.residuals_s
        # another seed: the margin is checked on transitions not used for the fit
        found = pool.map(_acquisitions, args.config, repeat(args.sat_orbits), repeat(args.seed + 1), repeat(fit.slew()))
        rows = [a for part in found for a in part]

    print(f"transitions: {len(x)}, angle {x[:, 0].min():.0f}-{x[:, 0].max():.0f} deg, time {x[:, 1].min():.0f}-{x[:, 1].max():.0f} s")
    print(f"fit: omega {fit.omega_max_deg_s:.3f} deg/s, alpha {fit.alpha_max_deg_s2:.3f} deg/s2, settle {fit.settle_s:.1f} s")
    print(f"residuals: std {r.std():.1f} s, max {r.max():.1f} s; margin (95th percentile) {margin:.1f} s")
    for lo in range(0, 181, 20):
        m = (x[:, 0] >= lo) & (x[:, 0] < lo + 20)
        if m.any():
            print(f"  {lo:3d}-{lo + 20:3d} deg: n {m.sum():4d}, measured {x[m, 1].mean():6.1f} s, residual p95 {np.quantile(r[m], 0.95):5.1f} s")

    slack = np.array([a["slack_s"] for a in rows])
    taken = np.array([a["gap_s"] is not None for a in rows])
    gaps = np.array([a["gap_s"] for a in rows if a["gap_s"] is not None])
    bits = {a["bits"] for a in rows if a["bits"] is not None}
    print(f"timed images: {len(rows)}, taken {taken.mean():.1%}")
    if len(gaps):
        print(f"gap real - requested: min {gaps.min()} s, median {np.median(gaps):.0f} s, max {gaps.max()} s; bits per image: {sorted(bits)}")
    for lo in range(-10, 30, 5):
        m = (slack >= lo) & (slack < lo + 5)
        if m.any():
            print(f"  slack {lo:3d}..{lo + 5:3d} s: n {m.sum():4d}, taken {taken[m].mean():.1%}")
    print(f"with the proposed margin ({margin:.0f} s): taken {taken[slack >= margin].mean() if (slack >= margin).any() else float('nan'):.1%}")


if __name__ == "__main__":
    main()
