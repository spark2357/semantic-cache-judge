#!/usr/bin/env python3
"""Write the request order for repetition k: k = 1 is the file order, k > 1 is
np.random.default_rng(1000 + k).permutation(n)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("test", help="Test split parquet")
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_parquet(a.test)
    if a.rep != 1:
        df = df.iloc[np.random.default_rng(1000 + a.rep).permutation(len(df))].reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"rep={a.rep} rows={len(df)} -> {a.out}")


if __name__ == "__main__":
    main()
