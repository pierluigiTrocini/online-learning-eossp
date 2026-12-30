"""Tables of finished experiments: means, differences paired by seed, greedy against exact oracle.

Example:
    uv run python scripts/summarize_experiments.py \\
        --main outputs/main/milp_stationary outputs/main/milp_piecewise outputs/main/milp_drift \\
        --greedy outputs/main/sensitivity/wide_{stationary,piecewise,drift}_base \\
        --sensitivity outputs/main/sensitivity/wide_*
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from eosol.online.report import load_run, markdown, paired_table, summary_table


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", required=True, type=Path, nargs="+", help="folders of the main experiment")
    p.add_argument("--greedy", type=Path, nargs="*", default=[], help="the same experiments with the greedy oracle, in the same order")
    p.add_argument("--sensitivity", type=Path, nargs="*", default=[], help="folders of run_sensitivity.py")
    p.add_argument("--base", default="ucb_window", help="learner the others are compared with")
    p.add_argument("--out", type=Path, default=Path("outputs/main"))
    args = p.parse_args()
    if args.greedy and len(args.greedy) != len(args.main):
        p.error("--greedy needs one folder per folder of --main")
    try:
        main_runs, greedy, sensitivity = ([load_run(x) for x in xs] for xs in (args.main, args.greedy, args.sensitivity))
        text = markdown(main_runs, greedy, sensitivity, args.base)
    except ValueError as e:
        p.error(str(e))
    runs = list({r.folder.resolve(): r for r in (*main_runs, *greedy, *sensitivity)}.values())
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "summary.csv", summary_table(runs))
    _write(args.out / "paired.csv", paired_table(runs, args.base))
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
