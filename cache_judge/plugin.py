"""Plug the judge into MVR-Cache's evaluation script without changing it.

benchmarks/eval_sembenchmark_verified_splitter.py builds its splitter and policy from the names
MaxSimSplitter and VerifiedSplitterDecisionPolicy, so install() swaps those names in their source
modules before the script is run.
"""

import argparse
import importlib.abc
import importlib.util
import json
import math
import sys
import types

# Imported by vcache but never used by the offline benchmarks.
OPTIONAL_PACKAGES = ("vllm", "langchain", "langchain_community")


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, names):
        self.names = set(names)

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.names:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = _Stub(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        pass


def stub_missing_packages():
    missing = [name for name in OPTIONAL_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        sys.meta_path.append(_StubFinder(missing))


def parse_args(argv):
    """Split judge options from the arguments meant for the upstream script."""
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--splitter-mode", choices=["rl", "rule"], default="rl",
                    help="rule: split at punctuation, at most --splitter-max-segments cuts (0 = no split)")
    ap.add_argument("--cache-response-col", help="column stored as the cached answer (scoring unchanged)")
    ap.add_argument("--collect-features", action="store_true", help="log judge features, keep vCache decisions")
    ap.add_argument("--judge-model", help="judge.json from fit_judge.py; replaces the vCache decision")
    ap.add_argument("--judge-pstar", type=float)
    ap.add_argument("--judge-top-k", type=int, default=10)
    ap.add_argument("--judge-seed", type=int, default=0)
    ap.add_argument("--answer-threshold", type=float, default=0.85)
    ap.add_argument("--budget", type=float, help="online error budget, added errors per request")
    ap.add_argument("--budget-bin-width", type=float, default=0.02)
    ap.add_argument("--budget-prior", type=float, default=20.0)
    ap.add_argument("--budget-probe", type=float, default=0.1)
    ap.add_argument("--budget-z", type=float, default=1.0)
    ap.add_argument("--refit-every", type=int, default=5000, help="0 = no refit")
    ap.add_argument("--refit-min-rows", type=int, default=200)
    opts, rest = ap.parse_known_args(argv)
    if opts.judge_model and (opts.judge_pstar is None or opts.budget is None):
        ap.error("--judge-model needs --judge-pstar and --budget")
    if opts.splitter_mode == "rule" and "--splitter-checkpoint" not in rest:
        rest += ["--splitter-checkpoint", "unused"]
    return opts, rest


def install(opts, upstream_args):
    """Swap in the judge policy and splitter. Returns a dict that will hold the policy."""
    import vcache.vcache_core.splitter.MaxSimSplitter as splitter_module
    import vcache.vcache_policy.strategies.verified_splitter as policy_module
    from vcache.inference_engine.strategies.benchmark import BenchmarkInferenceEngine

    from .policy import JudgePolicy
    from .rule_splitter import RulePunctuationSplitter

    state = {"policy": None, "row": 0}
    rl_splitter = splitter_module.MaxSimSplitter

    # The upstream script checks that MaxSimSplitter.__init__ takes max_segments.
    class Splitter(rl_splitter):
        def __new__(cls, checkpoint_path=None, device="cpu", embedding_model=None, max_segments=4,
                    overlap_tokens=0, include_full_embedding=False):
            kw = dict(device=device, embedding_model=embedding_model, max_segments=max_segments,
                      overlap_tokens=overlap_tokens, include_full_embedding=include_full_embedding)
            if opts.splitter_mode == "rule":
                return RulePunctuationSplitter(**kw)
            return rl_splitter(checkpoint_path=checkpoint_path, **kw)

        def __init__(self, checkpoint_path=None, device="cpu", embedding_model=None, max_segments=4,
                     overlap_tokens=0, include_full_embedding=False):
            pass

    judge = None
    if opts.judge_model:
        with open(opts.judge_model, encoding="utf-8") as f:
            judge = json.load(f)
    judge_kwargs = dict(
        judge=judge, pstar=opts.judge_pstar, top_k=opts.judge_top_k, seed=opts.judge_seed,
        collect_features=opts.collect_features, answer_threshold=opts.answer_threshold,
        budget=opts.budget, budget_bin_width=opts.budget_bin_width, budget_prior=opts.budget_prior,
        budget_probe=opts.budget_probe, budget_z=opts.budget_z,
        refit_every=opts.refit_every, refit_min_rows=opts.refit_min_rows,
    )

    class Policy(JudgePolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, **judge_kwargs)
            state["policy"] = self
            state["row"] = 0

    splitter_module.MaxSimSplitter = Splitter
    policy_module.VerifiedSplitterDecisionPolicy = Policy

    if opts.cache_response_col:
        answers = _read_column(upstream_args, opts.cache_response_col)
        set_next_response = BenchmarkInferenceEngine.set_next_response

        def set_cached_answer(self, response, *a, **kw):
            state["row"] += 1
            return set_next_response(self, answers[state["row"] - 1], *a, **kw)

        BenchmarkInferenceEngine.set_next_response = set_cached_answer
    return state


def _read_column(upstream_args, column):
    import pandas as pd

    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--dataset")
    ap.add_argument("--max-samples", type=int)
    args, _ = ap.parse_known_args(upstream_args)
    values = pd.read_parquet(args.dataset, columns=[column])[column].tolist()[: args.max_samples]
    return ["" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v) for v in values]
