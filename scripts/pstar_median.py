#!/usr/bin/env python3
"""Median p* over collection seeds for one budget (the final runs use budget = delta).

    python scripts/pstar_median.py fits/cls/s42 fits/cls/s43 fits/cls/s44 fits/cls/s45 --budget 0.01

If any seed has no feasible p* the budget is reported as infeasible; the rule is not relaxed.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dirs", nargs="+", help="Output directories of fit_judge.py, one per collection seed")
    ap.add_argument("--budget", type=float, required=True)
    a = ap.parse_args()

    values = {}
    for d in a.fit_dirs:
        entry = json.loads((Path(d) / "pstar.json").read_text(encoding="utf-8"))["budgets"].get(f"{a.budget:g}")
        if entry is None:
            raise SystemExit(f"{d}: budget {a.budget:g} not computed; rerun fit_judge.py with --budgets")
        values[d] = entry["pstar"]
    print(json.dumps(values, indent=1))
    if any(v is None for v in values.values()):
        print("infeasible")
        return
    print(repr(float(np.median(list(values.values())))))


if __name__ == "__main__":
    main()
