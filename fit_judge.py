#!/usr/bin/env python3
"""Fit the initial reuse judge and select p* from a feature-collection log.

Input: decision logs written by run_eval.py with --collect-features, one per collection run
(each starts from an empty cache). LmArena passes its two collection logs, random then block.

Model: standardized logistic regression on similarity, agreement, candidate count and score gap,
fit on rows with at least 5 candidates. The label is nn_correct (top-1 was correct).

p*: for each added-error budget b, the lowest threshold on 5-fold out-of-fold probabilities
such that the 95% Clopper-Pearson upper bound of (reuses above p* that are wrong) / (all
requests) is <= b. The final run uses b = delta and takes the median p* over collection seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

CONFIDENCE = 0.95
FOLDS = 5
MIN_CANDIDATES = 5
# judge feature name -> decision log key
FEATURES = {"similarity": "s", "agreement": "a_excl", "candidate_count": "candidate_count", "score_gap": "s_gap"}


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def error_upper_bound(errors, total):
    if total == 0 or errors >= total:
        return 1.0
    return float(beta.ppf(CONFIDENCE, errors + 1, total - errors))


def select_pstar(scores, labels, n_requests, budget):
    for t in np.unique(scores):
        reused = scores >= t
        wrong = int(np.count_nonzero(reused & (labels == 0)))
        if error_upper_bound(wrong, n_requests) <= budget:
            return {"pstar": float(t), "reused": int(reused.sum()), "wrong": wrong}
    return {"pstar": None}


def fit_oof(features, labels):
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    oof = np.full(len(labels), np.nan)
    for train_idx, val_idx in folds.split(features, labels):
        scaler = StandardScaler().fit(features[train_idx])
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(scaler.transform(features[train_idx]), labels[train_idx])
        oof[val_idx] = model.predict_proba(scaler.transform(features[val_idx]))[:, 1]
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(max_iter=1000, random_state=0).fit(scaler.transform(features), labels)
    return oof, model, scaler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features", nargs="+",
                        help="Decision logs (JSONL) with s / a_excl / candidate_count / s_gap, concatenated in order")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.0035, 0.005, 0.01, 0.02])
    args = parser.parse_args()

    records = [r for path in args.features for r in load_records(path)]
    rows = [
        r for r in records
        if r.get("nn_correct") is not None and r.get("a_excl") is not None
        and r.get("candidate_count", 0) >= MIN_CANDIDATES
    ]

    x = np.asarray([[r[key] for key in FEATURES.values()] for r in rows], dtype=np.float64)
    y = np.asarray([int(bool(r["nn_correct"])) for r in rows], dtype=np.int64)
    oof, model, scaler = fit_oof(x, y)
    auc = float(roc_auc_score(y, oof))

    judge = {
        "features": list(FEATURES),
        "feature_means": [float(v) for v in scaler.mean_],
        "feature_scales": [float(v) for v in scaler.scale_],
        "coefficients": [float(v) for v in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
        "training_rows": int(len(rows)),
        "oof_auc": auc,
    }
    pstar = {
        "rule": "lowest p* with 95% CP upper bound of added errors / requests <= budget (5-fold OOF)",
        "requests": len(records),
        "budgets": {f"{b:g}": select_pstar(oof, y, len(records), b) for b in args.budgets},
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge.json").write_text(json.dumps(judge, indent=2) + "\n", encoding="utf-8")
    (out / "pstar.json").write_text(json.dumps(pstar, indent=2) + "\n", encoding="utf-8")
    print(f"rows={len(rows)} positive_rate={y.mean():.4f} oof_auc={auc:.4f}")
    for b, entry in pstar["budgets"].items():
        print(f"budget={b} pstar={entry['pstar']}")


if __name__ == "__main__":
    main()
