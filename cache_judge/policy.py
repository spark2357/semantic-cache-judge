"""Learned reuse judge on top of MVR-Cache's VerifiedSplitterDecisionPolicy.

The upstream policy is subclassed, not modified. The judge needs three things from it:
the retrieved candidates (for the top-k features), the point where vCache decides (to replace
the decision), and the cache update after an LLM call (to learn whether top-1 was correct).
"""

import numpy as np

from vcache.vcache_policy.strategies.verified import _Action
from vcache.vcache_policy.strategies.verified_splitter import VerifiedSplitterDecisionPolicy

from .consensus import (
    JUDGE_FEATURES,
    REFIT_FEATURES,
    OnlineRefitJudge,
    feature_vector,
    predict_correct,
    top1_excluded_agreement,
)

MIN_CANDIDATES = 5
VCACHE_MIN_OBSERVATIONS = 6


class _JudgedAlgorithm:
    """vCache still decides and keeps its observations; the judge then overrides the decision."""

    def __init__(self, algorithm, policy):
        self._algorithm = algorithm
        self._policy = policy

    def select_action(self, similarity_score, metadata):
        n_obs = len(metadata.observations)
        action = self._algorithm.select_action(similarity_score=similarity_score, metadata=metadata)
        if self._policy.judge is not None:
            action = self._policy._judge_decision(similarity_score, metadata, n_obs)
        return action

    def __getattr__(self, name):
        return getattr(self._algorithm, name)


class _ErrorBudget:
    """Online error budget: expected added errors of admitted reuses <= budget x requests so far.

    Judge probabilities above p* fall into bins. A bin's error rate starts at the model's
    prediction (`prior` pseudo-labels) and is updated with labels from requests that went to
    the LLM. Bins open in order of estimated error while arrival rate x error fits the budget.
    A share `probe` of admitted requests still goes to the LLM so that open bins keep getting labels.
    """

    def __init__(self, budget, pstar, bin_width, prior, probe, z, seed):
        self.budget, self.pstar, self.width = budget, pstar, bin_width
        self.prior, self.probe, self.z = prior, probe, z
        self.rng = np.random.default_rng(seed + 7919)
        n_bins = max(1, int(np.ceil((1.0 - pstar) / bin_width - 1e-9)))
        self.lo = pstar + bin_width * np.arange(n_bins)
        self.mid = np.minimum(self.lo + bin_width / 2.0, (self.lo + 1.0) / 2.0)
        self.arrivals = np.zeros(n_bins, dtype=np.int64)
        self.accepted = np.zeros(n_bins, dtype=np.int64)
        self.probed = np.zeros(n_bins, dtype=np.int64)
        self.label_n = np.zeros(n_bins, dtype=np.int64)
        self.label_err = np.zeros(n_bins, dtype=np.int64)
        self.requests = 0
        self.spent = 0.0

    def error_estimate(self):
        n = self.label_n + self.prior
        mean = (self.label_err + self.prior * (1.0 - self.mid)) / np.maximum(n, 1e-12)
        if self.z <= 0.0:
            return mean
        sd = np.sqrt(np.clip(mean * (1.0 - mean), 0.0, None) / (n + 1.0))
        return np.minimum(1.0, mean + self.z * sd)

    def open_bins(self, est):
        rate = self.arrivals / max(1, self.requests)
        is_open = np.zeros(len(est), dtype=bool)
        total = 0.0
        for k in np.argsort(est, kind="stable"):
            is_open[k] = True
            total += rate[k] * est[k]
            if total > self.budget:
                break
        return is_open

    def admit(self, p):
        """Return (admitted, bin, reason)."""
        k = int(min(len(self.lo) - 1, max(0, (p - self.pstar) // self.width)))
        self.arrivals[k] += 1
        est = self.error_estimate()
        if not self.open_bins(est)[k]:
            return False, k, "online_budget_bin_closed"
        # Earlier admissions are re-priced with the current estimates.
        self.spent = float(np.dot(self.accepted, est))
        if self.spent + est[k] > self.budget * self.requests:
            return False, k, "online_budget_blocked"
        if self.probe > 0.0 and self.rng.random() < self.probe:
            self.probed[k] += 1
            return False, k, "online_budget_probe"
        self.spent += float(est[k])
        self.accepted[k] += 1
        return True, k, "accepted"

    def add_label(self, k, correct):
        self.label_n[k] += 1
        self.label_err[k] += int(not correct)

    def state(self):
        est = self.error_estimate()
        self.spent = float(np.dot(self.accepted, est))
        return {
            "budget": self.budget, "pstar": self.pstar, "bin_width": self.width,
            "prior": self.prior, "probe": self.probe, "z": self.z,
            "requests": self.requests, "spent": self.spent, "allowed": self.budget * self.requests,
            "bins": [
                {"lo": float(lo), "arrivals": int(a), "accepted": int(c), "probed": int(q),
                 "label_n": int(n), "label_err": int(e), "est_err": float(x)}
                for lo, a, c, q, n, e, x in zip(
                    self.lo, self.arrivals, self.accepted, self.probed, self.label_n, self.label_err, est)
            ],
            "admitted_final": self.open_bins(est).tolist(),
        }


class JudgePolicy(VerifiedSplitterDecisionPolicy):
    def __init__(
        self,
        *args,
        judge=None,
        pstar=None,
        top_k=10,
        collect_features=False,
        answer_threshold=0.85,
        budget=None,
        budget_bin_width=0.02,
        budget_prior=20.0,
        budget_probe=0.1,
        budget_z=1.0,
        seed=0,
        refit_every=5000,
        refit_min_rows=200,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.bayesian = _JudgedAlgorithm(self.bayesian, self)
        self.judge = judge
        self.pstar = pstar
        self.top_k = top_k
        self.collect_features = collect_features or judge is not None
        self.answer_threshold = answer_threshold
        self._answer_vectors = {}
        self._capture = None
        self.budget = None
        self.refit = None
        self._refit_requests = 0
        if judge is not None:
            if judge["features"] != JUDGE_FEATURES:
                raise ValueError(f"judge features must be {JUDGE_FEATURES}")
            self.budget = _ErrorBudget(budget, pstar, budget_bin_width, budget_prior, budget_probe, budget_z, seed)
            if refit_every:
                self.refit = OnlineRefitJudge(refit_every, refit_min_rows)

    def process_request(self, prompt, system_prompt, id_set):
        if self.budget is not None:
            self.budget.requests += 1
        if self.refit is not None:
            self.refit.on_request(self._refit_requests)
            self._refit_requests += 1
        return super().process_request(prompt, system_prompt, id_set)

    def _VerifiedSplitterDecisionPolicy__update_cache(
        self, response, nn_metadata, similarity_score, embedding_id, prompt, label_id_set
    ):
        if self.judge is not None:
            self._record_label(response, nn_metadata, label_id_set)
        return super()._VerifiedSplitterDecisionPolicy__update_cache(
            response=response, nn_metadata=nn_metadata, similarity_score=similarity_score,
            embedding_id=embedding_id, prompt=prompt, label_id_set=label_id_set,
        )

    def _select_nn_by_maxsim_with_query(self, prompt, query_enc, query_knn_emb_cpu):
        if not self.collect_features:
            return super()._select_nn_by_maxsim_with_query(prompt, query_enc, query_knn_emb_cpu)
        self._watch_retrieval()
        self._capture = {"ids": [], "metas": {}}
        try:
            best, best_s = super()._select_nn_by_maxsim_with_query(prompt, query_enc, query_knn_emb_cpu)
        finally:
            capture, self._capture = self._capture, None
        if best is not None:
            candidates = [capture["metas"][i] for i in capture["ids"] if i in capture["metas"]]
            self._attach_features(best, best_s, self._score(query_enc, candidates))
        return best, best_s

    def _watch_retrieval(self):
        """Record the entries returned by the upstream HNSW search for the current request."""
        cache = self.cache
        if not getattr(cache, "_watched", False):
            get_metadata, get_knn = cache.get_metadata, cache.get_knn_from_embedding

            def watched_get_metadata(*a, **kw):
                meta = get_metadata(*a, **kw)
                if self._capture is not None:
                    self._capture["metas"].setdefault(int(meta.embedding_id), meta)
                return meta

            def watched_get_knn(*a, **kw):
                knn = get_knn(*a, **kw)
                if self._capture is not None:
                    self._capture["ids"] = [int(eid) for _, eid in knn]
                return knn

            cache.get_metadata, cache.get_knn_from_embedding = watched_get_metadata, watched_get_knn
            cache._watched = True

        index = self._mv_index
        if index is not None and not getattr(index, "_watched", False):
            query_parents = index.query_candidate_parents

            def watched_query_parents(*a, **kw):
                parents = query_parents(*a, **kw)
                if self._capture is not None:
                    self._capture["ids"] = [int(p) for p in parents]
                return parents

            index.query_candidate_parents = watched_query_parents
            index._watched = True

    def _score(self, query_enc, candidates):
        """Score every candidate the same way the upstream rerank loop does."""
        query_tensor = None
        if self.use_cached_candidate_segments:
            try:
                query_tensor = self.splitter.split_text_return_maxsim_tensor_from_encoded(query_enc)
            except Exception:
                pass
        scored = []
        for meta in candidates:
            if not getattr(meta, "prompt", ""):
                continue
            cand_tensor = getattr(meta, "cached_maxsim_tensor", None) if query_tensor is not None else None
            try:
                if cand_tensor is not None:
                    s = self._maxsim_from_tensors(query_tensor, cand_tensor)
                else:
                    s = self._maxsim_similarity_from_encoded(query_enc, meta.prompt)
            except Exception:
                continue
            scored.append((meta, float(s)))
        return scored

    def _attach_features(self, best, best_s, scored):
        if self.top_k is not None:
            scored = sorted(scored, key=lambda x: x[1], reverse=True)[: self.top_k]
        count, agreement = top1_excluded_agreement(
            best.response, [m.response for m, _ in scored], self._embed_answers, self.answer_threshold
        )
        scores = sorted((s for _, s in scored), reverse=True)
        best._consensus_raw_score = float(best_s)
        best._consensus_candidate_count = count
        best._consensus_agreement_excl = agreement
        best._consensus_score_gap = scores[0] - scores[1] if len(scores) >= 2 else None

    def _embed_answers(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self._answer_vectors))
        if missing:
            vectors = self.splitter.embedding_model.get_embeddings_tensor(missing, device=self.device)
            self._answer_vectors.update(zip(missing, vectors.detach().float().cpu().numpy()))
        return np.stack([self._answer_vectors[t] for t in texts])

    def _judge_decision(self, s, meta, n_obs):
        # Metadata objects persist across requests; clear the per-request fields.
        meta._ob_pending_bin = meta._refit_x = meta._refit_label = None
        p = None
        count = getattr(meta, "_consensus_candidate_count", 0)
        agreement = getattr(meta, "_consensus_agreement_excl", None)
        if count < MIN_CANDIDATES or agreement is None:
            reason = "candidate_count_lt_5"
        else:
            gap = getattr(meta, "_consensus_score_gap", None)
            p = predict_correct(self.judge, feature_vector(JUDGE_FEATURES, s, agreement, count, gap, n_obs))
            if self.refit is not None:
                meta._refit_x = feature_vector(REFIT_FEATURES, s, agreement, count, gap, n_obs)
                refit_p = self.refit.predict(meta._refit_x)
                if refit_p is not None:
                    p = refit_p
            reason = "baseline_fallback"
            if p >= self.pstar:
                admitted, k, why = self.budget.admit(p)
                if admitted:
                    reason = "policy_learned_cold" if n_obs < VCACHE_MIN_OBSERVATIONS else "policy_learned_explore"
                else:
                    reason = why
                    meta._ob_pending_bin = k

        accept = reason.startswith("policy_")
        meta._consensus_probability = meta._consensus_decision_score = p
        meta._consensus_action = "EXPLOIT" if accept else "EXPLORE"
        meta._consensus_reason = reason
        return _Action.EXPLOIT if accept else _Action.EXPLORE

    def _record_label(self, response, meta, id_set):
        """After an LLM call, check whether top-1 was correct (the same check vCache uses)."""
        refit_x, k = getattr(meta, "_refit_x", None), getattr(meta, "_ob_pending_bin", None)
        if refit_x is None and k is None:
            return
        correct = bool(self.similarity_evaluator.answers_similar(
            a=response, b=meta.response, id_set_a=id_set, id_set_b=meta.id_set))
        if refit_x is not None:
            self.refit.add(refit_x, correct)
            meta._refit_x = None
            meta._refit_label = correct
        if k is not None:
            self.budget.add_label(k, correct)
            meta._ob_pending_bin = None

    def online_budget_state(self):
        if self.budget is None:
            return None
        state = self.budget.state()
        if self.refit is not None:
            state["refit"] = {"block": self.refit.block, "min_rows": self.refit.min_rows,
                              "labels": len(self.refit.y), "log": self.refit.log}
        return state
