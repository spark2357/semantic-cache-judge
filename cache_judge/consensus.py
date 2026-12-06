"""Top-k answer agreement and the logistic reuse judge."""

import math
import re

import numpy as np

SHORT_ANSWER_MAX_CHARS = 80
_PUNCT = re.compile(r"""[.,\"'\[\]]""")

JUDGE_FEATURES = ["similarity", "agreement", "candidate_count", "score_gap"]
REFIT_FEATURES = JUDGE_FEATURES + ["log1p_n_obs"]


def _normalize(answer):
    return _PUNCT.sub("", str(answer)).strip().lower()


def top1_excluded_agreement(best_answer, answers, embed_texts, threshold=0.85):
    """Return (candidate count, share of the other candidates whose answer matches top-1).

    Short answers are compared after normalization, long ones by embedding cosine.
    `answers` includes the top-1 answer itself, which is not counted as a match.
    """
    best = str(best_answer or "")
    answers = [str(a or "") for a in answers]
    if len(answers) < 2:
        return len(answers), None

    long_texts = [a for a in answers if max(len(best), len(a)) > SHORT_ANSWER_MAX_CHARS]
    vectors = {}
    if long_texts:
        texts = list(dict.fromkeys([best, *long_texts]))
        vectors = dict(zip(texts, np.asarray(embed_texts(texts), dtype=np.float32)))

    best_norm = _normalize(best)
    matches = 0
    for a in answers:
        if max(len(best), len(a)) <= SHORT_ANSWER_MAX_CHARS:
            matches += _normalize(a) == best_norm
            continue
        u, v = vectors[best], vectors[a]
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        matches += denom > 1e-12 and float(np.dot(u, v)) / denom >= threshold
    return len(answers), max(0, matches - 1) / (len(answers) - 1)


def feature_vector(names, similarity, agreement, candidate_count, score_gap, n_obs):
    values = {
        "similarity": float(similarity),
        "agreement": float(agreement),
        "candidate_count": float(candidate_count),
        "score_gap": float(score_gap) if score_gap is not None else 0.0,
        "log1p_n_obs": math.log1p(n_obs),
    }
    return [values[name] for name in names]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 700.0)))
    e = math.exp(max(z, -700.0))
    return e / (1.0 + e)


def predict_correct(model, features):
    """Probability that top-1 is correct under a judge saved by fit_judge.py."""
    terms = zip(model["coefficients"], features, model["feature_means"], model["feature_scales"])
    return _sigmoid(model["intercept"] + sum(c * ((x - m) / s) for c, x, m, s in terms))


class OnlineRefitJudge:
    """Refit the judge every `block` requests on labels from requests that called the LLM.

    The model fit at request i (i % block == 0) uses only labels from before i. With fewer
    than `min_rows` labels or a single class, predict() returns None (use the initial judge).
    """

    def __init__(self, block=5000, min_rows=200):
        self.block = block
        self.min_rows = min_rows
        self.x, self.y = [], []
        self.model = None
        self.log = []

    def on_request(self, i):
        if i == 0 or i % self.block:
            return
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        y = np.asarray(self.y, dtype=np.int64)
        if len(y) < self.min_rows or y.min() == y.max():
            self.model = None
            self.log.append({"start": i, "rows": len(y), "used": "fixed"})
            return
        x = np.asarray(self.x, dtype=np.float64)
        scaler = StandardScaler().fit(x)
        lr = LogisticRegression(max_iter=1000, random_state=0).fit(scaler.transform(x), y)
        self.model = (scaler, lr)
        self.log.append({
            "start": i, "rows": len(y), "positive_rate": float(y.mean()), "used": "refit",
            "coefficients": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
        })

    def predict(self, features):
        if self.model is None:
            return None
        scaler, lr = self.model
        x = scaler.transform(np.asarray([features], dtype=np.float64))
        return float(lr.predict_proba(x)[0, 1])

    def add(self, features, correct):
        self.x.append(features)
        self.y.append(int(correct))
