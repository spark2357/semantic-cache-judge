"""Run an MVR-Cache evaluation module with the judge plugged in and log every decision.

Run from MVR-Cache's mvr-cache/ directory:
    DECISION_LOG=out.jsonl python run_eval.py benchmarks.eval_sembenchmark_verified_splitter \
        <upstream args> [--splitter-mode rule] [--judge-model ... --judge-pstar ... --budget ...]

Judge options are defined in cache_judge/plugin.py; the rest go to the upstream script.
One JSON line per request: similarity s, vCache observations of top-1 (n_obs), decision,
hit, whether top-1 was actually correct (nn_correct) and the judge features if collected.
"""

import json
import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_judge import plugin  # noqa: E402

LOG_FIELDS = [
    ("_consensus_agreement_excl", "a_excl", float),
    ("_consensus_candidate_count", "candidate_count", int),
    ("_consensus_score_gap", "s_gap", float),
    ("_consensus_probability", "p_correct", float),
    ("_refit_label", "refit_label", bool),
    ("_consensus_action", "action", str),
    ("_consensus_reason", "policy_reason", str),
]


def _numpy_safe_json():
    """The upstream scripts dump numpy scalars in their summaries."""
    def default(o):
        if isinstance(o, (np.floating, np.integer, np.ndarray)):
            return o.tolist()
        raise TypeError(f"{type(o).__name__} is not JSON serializable")

    for name in ("dump", "dumps"):
        orig = getattr(json, name)

        def patched(*a, _orig=orig, **kw):
            if kw.get("cls") is None:
                kw.setdefault("default", default)
            return _orig(*a, **kw)

        setattr(json, name, patched)


def install_decision_log(path):
    from benchmarks.common.comparison import answers_have_same_meaning_static as same_answer
    from vcache.inference_engine.strategies.benchmark import BenchmarkInferenceEngine
    from vcache.main import VCache
    from vcache.vcache_policy.strategies.verified import _Action, _Algorithm

    f = open(path, "w", encoding="utf-8")
    state = {"i": 0, "label": "", "vcache": None}

    set_next_response = BenchmarkInferenceEngine.set_next_response
    select_action = _Algorithm.select_action
    infer = VCache.infer_with_cache_info

    def logged_set_next_response(self, response, *a, **kw):
        state["label"] = response
        return set_next_response(self, response, *a, **kw)

    def logged_select_action(self, similarity_score, metadata, *a, **kw):
        n_obs = len(metadata.observations)
        action = select_action(self, similarity_score, metadata, *a, **kw)
        reason = "cold" if n_obs < 6 else "explore" if action == _Action.EXPLORE else "exploit"
        state["vcache"] = {"s": float(similarity_score), "n_obs": n_obs, "action": action.name, "reason": reason}
        return action

    def logged_infer(self, *a, **kw):
        state["vcache"] = None
        out = infer(self, *a, **kw)
        hit, _, _, nn = out
        id_set = kw.get("id_set", -1)
        rec = {"i": state["i"], "hit": bool(hit), "has_nn": nn is not None, "nn_correct": None}
        rec.update(state["vcache"] or {"reason": "no_candidate"})
        if nn is not None:
            if id_set is not None and int(id_set) != -1:
                rec["nn_correct"] = int(nn.id_set) == int(id_set)
            else:
                rec["nn_correct"] = bool(same_answer(state["label"], nn.response))
            raw_score = getattr(nn, "_consensus_raw_score", None)
            if raw_score is not None:
                rec["decision_score"] = rec.get("s")
                rec["s"] = float(raw_score)
            p = getattr(nn, "_consensus_decision_score", None)
            if p is not None:
                rec["decision_score"] = float(p)
            for attr, key, cast in LOG_FIELDS:
                value = getattr(nn, attr, None)
                if value is not None:
                    rec[key] = cast(value)
        f.write(json.dumps(rec) + "\n")
        state["i"] += 1
        return out

    BenchmarkInferenceEngine.set_next_response = logged_set_next_response
    _Algorithm.select_action = logged_select_action
    VCache.infer_with_cache_info = logged_infer
    return f


def main():
    seed = os.environ.get("EVAL_SEED")
    if seed is not None:
        random.seed(int(seed))
        np.random.seed(int(seed))
    _numpy_safe_json()
    plugin.stub_missing_packages()

    module, args = sys.argv[1], sys.argv[2:]
    log = install_decision_log(os.environ["DECISION_LOG"]) if os.environ.get("DECISION_LOG") else None
    state = None
    if module.endswith("eval_sembenchmark_verified_splitter"):
        opts, args = plugin.parse_args(args)
        state = plugin.install(opts, args)
    sys.argv = [module] + args
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        if log is not None:
            log.close()

    policy = state and state["policy"]
    budget = policy.online_budget_state() if policy is not None else None
    if budget is not None and os.environ.get("ONLINE_BUDGET_STATE"):
        with open(os.environ["ONLINE_BUDGET_STATE"], "w", encoding="utf-8") as f:
            json.dump(budget, f, indent=1)


if __name__ == "__main__":
    main()
