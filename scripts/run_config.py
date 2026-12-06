#!/usr/bin/env python3
"""Run one configuration on one request order and write its decision log.

    python scripts/run_config.py --config judge --dataset cls --data orders/cls/order1.parquet \
        --delta 0.01 --rep 1 --judge fits/cls/s42/judge.json --pstar 0.9420795206378261 --out runs/cls/rep1

vanilla  vCache (single vector)
b0       MVR-Cache multivector pipeline without splitting
judge    b0 + judge replacing the vCache rule, refit every 5000 requests, error budget 0.9 x delta
collect  b0 with feature logging, input for fit_judge.py
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# LmArena is scored by answer-cluster id; its real answers are cached so agreement can be computed.
EVAL_ARGS = {
    "cls": ["--llm-col", "response_llama_3_8b", "--similarity-evaluator", "string"],
    "sq": ["--llm-col", "resp_idset", "--similarity-evaluator", "string"],
    "lm": ["--similarity-evaluator", "benchmark_id_set", "--cache-response-col", "response_gpt-4o-mini"],
}
VANILLA_EVAL_ARGS = {**EVAL_ARGS, "lm": ["--similarity-evaluator", "benchmark_id_set"]}

PIPELINE_B0 = [
    "--splitter-mode", "rule", "--splitter-max-segments", "0", "--splitter-overlap-tokens", "0",
    "--candidate-selection", "multivector_top_k", "--candidate-k", "10",
    "--mix-fullcos", "--include-full-embedding",
]


def budget_of(delta):
    return float(f"{0.9 * delta:.10g}")


def build_args(config, dataset, data, delta, rep, device, sleep, judge=None, pstar=None):
    common = ["--dataset", data, "--delta", repr(delta), "--sleep", repr(sleep)]
    if config == "vanilla":
        device = "cuda" if device.startswith("cuda") else device
        return "benchmarks.eval_sembenchmark_verified", common + VANILLA_EVAL_ARGS[dataset] + ["--device", device]
    args = common + EVAL_ARGS[dataset] + ["--splitter-device", device] + PIPELINE_B0
    if config == "b0":
        return "benchmarks.eval_sembenchmark_verified_splitter", args
    if config == "collect":
        return "benchmarks.eval_sembenchmark_verified_splitter", args + ["--collect-features", "--judge-top-k", "10"]
    return "benchmarks.eval_sembenchmark_verified_splitter", args + [
        "--judge-model", judge, "--judge-pstar", repr(pstar), "--judge-top-k", "10", "--judge-seed", str(rep),
        "--budget", repr(budget_of(delta)), "--budget-bin-width", "0.02", "--budget-prior", "20.0",
        "--budget-probe", "0.1", "--budget-z", "1.0", "--refit-every", "5000",
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=["vanilla", "b0", "judge", "collect"], required=True)
    ap.add_argument("--dataset", choices=sorted(EVAL_ARGS), required=True)
    ap.add_argument("--data", required=True, help="parquet file of the request order")
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--rep", type=int, default=1, help="repetition k (collection seed for collect); seeds the run")
    ap.add_argument("--judge")
    ap.add_argument("--pstar", type=float)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sleep", type=float, default=0.02)
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()
    if a.config == "judge" and (a.judge is None or a.pstar is None):
        ap.error("--config judge needs --judge and --pstar")
    mvr_cache = os.environ.get("MVR_CACHE")
    if not mvr_cache:
        ap.error("set MVR_CACHE to the MVR-Cache checkout (commit 8cfaa0b)")

    module, args = build_args(a.config, a.dataset, os.path.abspath(a.data), a.delta, a.rep, a.device, a.sleep,
                              a.judge and os.path.abspath(a.judge), a.pstar)
    if a.max_samples:
        args += ["--max-samples", str(a.max_samples)]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = f"collect_s{a.rep}" if a.config == "collect" else f"{a.config}_d{a.delta:g}"
    env = {
        **os.environ,
        "EVAL_SEED": str(a.rep),
        "DECISION_LOG": str(out / f"{name}.jsonl"),
        "ONLINE_BUDGET_STATE": str(out / f"{name}_budget_state.json"),
    }
    cmd = [sys.executable, str(ROOT / "run_eval.py"), module, *args]
    with open(out / f"{name}.log", "w", encoding="utf-8") as log:
        result = subprocess.run(cmd, cwd=Path(mvr_cache) / "mvr-cache", env=env, stdout=log, stderr=subprocess.STDOUT)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
