"""Measurable part of the visual checklist (implementation plan 01, §4.3) on one episode log.

    uv run python scripts/check_episode.py runs/walker_4sat-s0-greedy

Checks:
  1. tracks consistent with inclination and altitude (max |latitude|, orbit radius);
  2. no acquisition beyond the maximum off-nadir angle;
  3. battery falls in eclipse and rises in sunlight (mean rate per phase, satellites with eclipses);
  4. storage grows only with acquisitions and falls only during downlinks to a visible station;
  5. same seed -> same map: covered by tests/test_episode.py::test_deterministic_log (byte-identical logs).
The checklist itself is visual: this script gives the numbers to look at next to the viewer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from eosol.logging.episode_log import read_log

TOL_LAT_DEG = 0.5      # sampled every state_dt: the true maximum may fall between samples
TOL_ALT_KM = 50.0      # gross-error check only: with osculating initial elements, J2 makes the
                       # radius oscillate by tens of km over an episode (measured 7–25 km on walker_4sat)
TOL_OFFNADIR_DEG = 0.5
TOL_T_S = 10.0         # imaging/downlink checks run at the FSW rate


def check(run_dir: str | Path) -> list[tuple[str, bool, str]]:
    log = read_log(run_dir)
    meta, R = log["meta"], log["meta"].get("earth_radius_m", 6378136.6)
    out: list[tuple[str, bool, str]] = []
    by_sat: dict[str, list[dict]] = {}
    for s in log["states"]:
        by_sat.setdefault(s["sat"], []).append(s)

    # 1. tracks vs inclination and altitude
    for sat in meta["satellites"]:
        rows = by_sat.get(sat["name"], [])
        lat = np.array([r["lat_deg"] for r in rows])
        rad = np.array([np.linalg.norm(r["r_ecef_m"]) for r in rows])
        i = sat["i_deg"]
        expect = 180.0 - i if i > 90 else i
        ok_lat = abs(np.abs(lat).max() - expect) <= TOL_LAT_DEG
        alt_err = np.abs(rad - sat["a_m"]).max() / 1000
        h = (rad - R) / 1000
        out.append((f"1 track {sat['name']}", ok_lat and alt_err <= TOL_ALT_KM,
                    f"max |lat| {np.abs(lat).max():.2f}° (expected {expect:.2f}°), altitude {h.min():.1f}–{h.max():.1f} km "
                    f"(a − R = {(sat['a_m'] - R) / 1000:.1f} km)"))

    # 2. off-nadir
    offs = [a["off_nadir_deg"] for a in log["acquisitions"]]
    lim = meta["scenario"]["satellite"]["max_off_nadir_deg"]
    out.append(("2 off-nadir", (max(offs) if offs else 0) <= lim + TOL_OFFNADIR_DEG,
                f"{len(offs)} acquisitions, max off-nadir {max(offs) if offs else 0:.2f}° (limit {lim}°)"))

    # 3. battery in eclipse vs sunlight
    for name, rows in by_sat.items():
        t = np.array([r["t"] for r in rows]); b = np.array([r["battery"] for r in rows]); e = np.array([r["eclipse"] for r in rows])
        if not e.any():
            out.append((f"3 battery {name}", True, "no eclipse in this episode (orbit always sunlit): not checkable"))
            continue
        rate = np.diff(b) / np.diff(t) * 3600 * 100      # % per hour, per interval
        ecl = e[:-1] & e[1:]
        sun = ~e[:-1] & ~e[1:]
        r_e, r_s = rate[ecl].mean(), rate[sun].mean()
        out.append((f"3 battery {name}", r_e < 0 and r_e < r_s,
                    f"mean rate in eclipse {r_e:+.1f} %/h, in sunlight {r_s:+.1f} %/h"))

    # 4. storage changes explained by acquisitions and downlinks
    acq = {}
    for a in log["acquisitions"]:
        acq.setdefault(a["sat"], []).append(a["t"])
    dl = {}
    for d in log["downlinks"]:
        dl.setdefault(d["sat"], []).append((d["t0"], d["t1"]))
    stations = {g["name"] for g in meta["ground_stations"]}
    bad_up = bad_down = 0
    for name, rows in by_sat.items():
        for p, c in zip(rows, rows[1:]):
            if c["storage"] > p["storage"] + 1e-9 and not any(p["t"] - TOL_T_S <= t <= c["t"] + TOL_T_S for t in acq.get(name, [])):
                bad_up += 1
            if c["storage"] < p["storage"] - 1e-9 and not any(t0 - TOL_T_S <= p["t"] and c["t"] <= t1 + TOL_T_S for t0, t1 in dl.get(name, [])):
                bad_down += 1
    bad_station = sum(1 for d in log["downlinks"] if d["station"] not in stations)
    out.append(("4 storage", bad_up == 0 and bad_down == 0 and bad_station == 0,
                f"{len(log['acquisitions'])} acquisitions, {len(log['downlinks'])} downlinks; unexplained increases {bad_up}, "
                f"decreases outside downlinks {bad_down}, downlinks without a known station {bad_station}"))

    out.append(("5 determinism", True, "same seed -> byte-identical log: tests/test_episode.py::test_deterministic_log"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    results = check(ap.parse_args().run_dir)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<18} {detail}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
