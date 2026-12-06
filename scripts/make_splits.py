#!/usr/bin/env python3
"""Build the collection and test splits used in the experiments from the vCache HF datasets.

    python scripts/make_splits.py cls --out data/cls

cls, sq  shuffle all rows with seed 42; the first 4,000 (train 3K + val 1K) are the collection
         stream, the rest is the test set.
lm       two collection streams (seed 42): 4,000 rows from shuffled unique prompts, and whole
         ID_Set groups until 4,000 rows. Each is run separately from an empty cache and the logs
         are concatenated. The test set is every other row, in the original order.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

DATASETS = {
    "cls": ("vCache/SemBenchmarkClassification", "373719c21898ba0914b1934e88e0486de2420c02",
            ["dataset_name", "id", "prompt", "response_llama_3_8b"]),
    "sq": ("vCache/SemBenchmarkSearchQueries", "5159bff8ccf5d7c57dd82cbb24a76e2e5d24f1c0",
           ["id", "id_set", "prompt"]),
    "lm": ("vCache/SemBenchmarkLmArena", "c6f36229bef6a5f7936e5b9d982bd5766ef2f862",
           ["id", "prompt", "ID_Set", "dataset_name", "response_gpt-4o-mini", "response_gpt-4.1-nano"]),
}
SEED = 42
COLLECT_ROWS = 4000


def fingerprint(df, name):
    """Row-order fingerprint used to check that a split matches the experiments."""
    keys = [f"{a}:{b}" for a, b in zip(df["dataset_name"], df["id"])] if name == "cls" else map(str, df["id"])
    return hashlib.sha1(",".join(keys).encode()).hexdigest()[:12]


def load(name):
    repo, revision, columns = DATASETS[name]
    path = hf_hub_download(repo, "train.parquet", repo_type="dataset", revision=revision)
    df = pd.read_parquet(path, columns=columns)
    if name == "sq":
        # Scored by answer cluster: the "response" is the cluster id, so string comparison checks the cluster.
        df["resp_idset"] = "set" + df["id_set"].astype(str)
    return df


def split_shuffled(df):
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return {"collect": df.iloc[:COLLECT_ROWS], "test": df.iloc[COLLECT_ROWS:].reset_index(drop=True)}


def split_lmarena(df):
    unique = df["prompt"].drop_duplicates().sample(frac=1.0, random_state=SEED).tolist()
    n_train = COLLECT_ROWS * 3 // 4
    train = df[df["prompt"].isin(set(unique[:n_train]))].drop_duplicates("prompt")
    val = df[df["prompt"].isin(set(unique[n_train:COLLECT_ROWS]))].drop_duplicates("prompt")
    random_stream = pd.concat([train, val], ignore_index=True)

    sizes = df["ID_Set"].value_counts()
    chosen, total = set(), 0
    for group in np.random.default_rng(SEED).permutation(df["ID_Set"].unique()):
        chosen.add(group)
        total += int(sizes[group])
        if total >= COLLECT_ROWS:
            break
    block_stream = df[df["ID_Set"].isin(chosen)].reset_index(drop=True)

    used = set(random_stream["id"]) | set(block_stream["id"])
    test = df[~df["id"].isin(used)].reset_index(drop=True)
    return {"collect_random": random_stream, "collect_block": block_stream, "test": test}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = load(a.dataset)
    splits = split_lmarena(df) if a.dataset == "lm" else split_shuffled(df)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name:15s} rows={len(part):7d} fingerprint={fingerprint(part, a.dataset)}")


if __name__ == "__main__":
    main()
