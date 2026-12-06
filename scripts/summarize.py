#!/usr/bin/env python3
"""Hit rate and error rate of decision logs, and comparison at equal measured error rate.

    python scripts/summarize.py runs/cls/rep1/*.jsonl --skip 2000

An error is a hit whose reused answer was wrong. The first `--skip` requests are excluded
(2000 for Classification and LmArena, 0 for SearchQueries in the final runs).

With --curve, the baseline runs (one per delta) are joined in order of measured error rate and
each other run is compared with the baseline hit rate at the same error rate (linear
interpolation). Below the lowest baseline point the gap to that point is reported, which
understates the gain; above the highest point there is no comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(path, skip):
    rows = [r for r in load(path) if r["i"] >= skip]
    hits = np.array([r["hit"] for r in rows], dtype=bool)
    wrong = hits & np.array([r.get("nn_correct") is not True for r in rows], dtype=bool)
    n, k = len(rows), int(wrong.sum())
    return {
        "run": Path(path).stem,
        "requests": n,
        "hit_rate": 100 * hits.mean(),
        "error_rate": 100 * k / n,
        "error_upper95": 100 * (1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))),
    }


def on_curve(points, error):
    """points: [(error_rate, hit_rate)] of the baseline runs, joined in error-rate order."""
    x, y = zip(*sorted(points))
    if error <= x[0]:
        return y[0], "below curve, gap to lowest point"
    if error > x[-1]:
        return None, "above curve"
    return float(np.interp(error, x, y)), "interpolated"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--curve", help="Name prefix of the baseline runs, e.g. vanilla")
    a = ap.parse_args()

    results = [summarize(p, a.skip) for p in a.logs]
    print(f"{'run':24s} {'n':>7s} {'hit %':>7s} {'err %':>7s} {'ub95 %':>7s}")
    for r in results:
        print(f"{r['run']:24s} {r['requests']:7d} {r['hit_rate']:7.2f} {r['error_rate']:7.3f} {r['error_upper95']:7.3f}")

    if a.curve:
        points = [(r["error_rate"], r["hit_rate"]) for r in results if r["run"].startswith(a.curve)]
        print(f"\nversus {a.curve} curve at the same error rate")
        for r in results:
            if r["run"].startswith(a.curve):
                continue
            ref, how = on_curve(points, r["error_rate"])
            gap = f"{r['hit_rate'] - ref:+.2f} pp" if ref is not None else "-"
            print(f"{r['run']:24s} hit {r['hit_rate']:.2f} vs {ref if ref is None else round(ref, 2)} ({how}) {gap}")


if __name__ == "__main__":
    main()
