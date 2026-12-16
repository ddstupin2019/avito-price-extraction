"""CPU-only Services conditional logit; aggregate-only five-fold evaluation."""
import os

import ctypes
import json
import sys
from dataclasses import asdict

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from approaches.v4 import focus
from approaches.common import solution
from approaches.v12 import v12
from approaches.v12 import v12_role
from approaches.v11 import v11_metrics
from approaches.v9 import v9


def low_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.SetPriorityClass.restype = ctypes.c_int
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000):
            raise OSError("Could not set below-normal process priority")
    else:
        os.nice(10)


def _alternatives(group):
    result = {}
    for i, candidate in enumerate(group):
        result.setdefault(candidate.text, []).append(i)
    return result


def _objective(weights, matrix, starts, targets, regularization=0.01):
    logits = np.asarray(matrix @ weights).ravel()
    maxima = np.maximum.reduceat(logits, starts)
    sizes = np.diff(np.append(starts, len(logits)))
    shifted = logits - np.repeat(maxima, sizes)
    exps = np.exp(shifted)
    sums = np.add.reduceat(exps, starts)
    loss = np.mean(maxima + np.log(sums) - logits[targets])
    gradient = exps / np.repeat(sums, sizes)
    gradient[targets] -= 1
    gradient /= len(starts)
    return (loss + regularization * np.dot(weights, weights) / 2,
            np.asarray(matrix.T @ gradient).ravel() + regularization * weights)


class Ranker:
    def __init__(self):
        self.numeric = DictVectorizer(dtype=np.float64)
        self.chars = TfidfVectorizer(analyzer=focus._char_ngrams, min_df=1,
                                    max_features=65000, sublinear_tf=True,
                                    dtype=np.float64, lowercase=False)
        self.words = TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False,
                                    max_features=45000, sublinear_tf=True,
                                    dtype=np.float64)

    def _occurrences(self, rows, groups, fit):
        features = v12_role._prepare(rows, groups)
        dictionaries = [dict(item[2], candidate_bias=1.0) for item in features]
        operation = "fit_transform" if fit else "transform"
        return hstack((2 * getattr(self.numeric, operation)(dictionaries),
                       2 * getattr(self.chars, operation)([item[0] for item in features]),
                       2 * getattr(self.words, operation)([item[1] for item in features])), format="csr")

    @staticmethod
    def _matrix(occurrences, groups):
        # A distinct text's feature vector is the mean of its occurrence vectors.
        # Thus repetitions do not change its prior; occurrence mass can later be
        # distributed equally and summed back to the exact-text probability.
        rows, cols, data, starts, alternatives = [], [], [], [], []
        offset = 0
        for group in groups:
            starts.append(len(alternatives))
            alternatives.append(None)  # NONE has the zero feature vector
            for text, indices in _alternatives(group).items():
                index = len(alternatives)
                alternatives.append(text)
                for i in indices:
                    rows.append(index); cols.append(offset + i); data.append(1 / len(indices))
            offset += len(group)
        mapping = csr_matrix((data, (rows, cols)), shape=(len(alternatives), offset))
        return mapping @ occurrences, np.asarray(starts, dtype=int), alternatives

    def fit(self, rows, groups):
        if len(rows) != len(groups) or any(row.get("vertical") != "Services" for row in rows):
            raise ValueError("Training alignment mismatch")
        kept = [(row, group) for row, group in zip(rows, groups)
                if group and isinstance(row.get("target"), str) and row["target"]
                and (row["target"] == "NONE" or row["target"] in _alternatives(group))]
        if not kept or any(row["vertical"] != "Services" for row, _ in kept):
            raise ValueError("No valid Services training dialogues")
        rows, groups = map(list, zip(*kept))
        occurrence = self._occurrences(rows, groups, True)
        matrix, starts, alternatives = self._matrix(occurrence, groups)
        targets = np.asarray([starts[i] if row["target"] == "NONE" else
                              alternatives.index(row["target"], starts[i] + 1,
                                                 starts[i + 1] if i + 1 < len(starts) else len(alternatives))
                              for i, row in enumerate(rows)], dtype=int)
        with threadpool_limits(limits=1):
            result = minimize(_objective, np.zeros(matrix.shape[1]), args=(matrix, starts, targets),
                              jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-9})
        if not result.success or not np.isfinite(result.fun):
            print(json.dumps({"event": "optimizer_failure", "status": int(result.status),
                              "iterations": int(result.nit), "finite": bool(np.isfinite(result.fun))}),
                  file=sys.stderr, flush=True)
            raise RuntimeError("Conditional logit optimizer failed to converge")
        self.weights = result.x
        return self

    def predict(self, rows, groups):
        if len(rows) != len(groups) or any(row["vertical"] != "Services" for row in rows):
            raise ValueError("Held alignment or vertical mismatch")
        if not any(groups):
            return [[] for _ in groups]
        occurrence = self._occurrences(rows, groups, False)
        matrix, starts, alternatives = self._matrix(occurrence, groups)
        logits = np.asarray(matrix @ self.weights).ravel()
        sizes = np.diff(np.append(starts, len(logits)))
        exp = np.exp(logits - np.repeat(np.maximum.reduceat(logits, starts), sizes))
        probabilities = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
        result = []
        for i, group in enumerate(groups):
            by_text = _alternatives(group)
            totals = {alternatives[j]: probabilities[j] for j in range(starts[i] + 1, starts[i] + sizes[i])}
            result.append([float(totals[c.text] / len(by_text[c.text])) for c in group])
        return result


def _paired(reference, current, clusters, subset):
    # Identical cluster bootstrap samples, seeded once; only P/T/C/exact outcomes.
    a = np.array([[x[k] for k in ("P", "T", "C", "exact")] for x in reference], dtype=float)
    b = np.array([[x[k] for k in ("P", "T", "C", "exact")] for x in current], dtype=float)
    mask = np.asarray(subset, dtype=bool)
    a[~mask] = 0; b[~mask] = 0
    ca = np.array([a[c].sum(axis=0) for c in clusters]); cb = np.array([b[c].sum(axis=0) for c in clusters])
    def f1(x):
        return np.divide(2*x[..., 2], x[..., 0]+x[..., 1], out=np.zeros_like(x[..., 2]), where=(x[..., 0]+x[..., 1]) != 0)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        sample = rng.integers(0, len(clusters), len(clusters))
        deltas.append(float(f1(cb[sample].sum(axis=0)) - f1(ca[sample].sum(axis=0))))
    return {"delta_f1": float(f1(b.sum(axis=0))-f1(a.sum(axis=0))),
            "delta_f1_ci95": np.percentile(deltas, [2.5, 97.5]).tolist(),
            "fixes": int(((b[:, 3] > a[:, 3]) & mask).sum()),
            "regressions": int(((b[:, 3] < a[:, 3]) & mask).sum()),
            "bootstrap_samples": 2000, "seed": 42}


def evaluate(rows):
    services, groups, folds, clusters = v12.split(rows)
    layout = {"full_train_order_sha256": v12._digest([v12._digest(row) for row in rows]),
              "service_positions": [i for i, row in enumerate(rows) if row["vertical"] == "Services"],
              "groups_order_sha256": v12._digest([[asdict(c) for c in group] for group in groups]),
              "service_fold_ids": folds, "full_fold_ids": solution.fold_ids(rows), "clusters": clusters}
    multi = [int(len(_alternatives(group)) >= 2) for group in groups]
    predictions = [None] * len(services)
    for fold in range(5):
        print(json.dumps({"event": "fold_started", "fold": fold}), file=sys.stderr, flush=True)
        train, held, train_groups, held_groups = v12.views(services, groups, folds, fold)
        scores = Ranker().fit(train, train_groups).predict(held, held_groups)
        scores = v12._checked(held_groups, scores, choice=True)
        for position, group, probabilities in zip((i for i, f in enumerate(folds) if f == fold), held_groups, scores):
            predictions[position] = v9.predict_text("Services", group, probabilities)
        print(json.dumps({"event": "fold_complete", "fold": fold}), file=sys.stderr, flush=True)
    outcomes = [{"P": int(p != "NONE"), "T": int(r["target"] != "NONE"),
                 "C": int(p != "NONE" and p == r["target"]), "exact": int(p == r["target"])}
                for r, p in zip(services, predictions)]
    if any(p is None for p in predictions):
        raise ValueError("Incomplete held fold coverage")
    def metrics(indices):
        return {"rows": len(indices), **v11_metrics._counts(
            [services[i] for i in indices], [predictions[i] for i in indices])}

    report = {name: metrics([i for i, keep in enumerate(mask) if keep])
              for name, mask in (("all", [1] * len(services)), ("multi_candidate", multi))}
    per_fold = [{"fold": fold,
                 "all": metrics([i for i, f in enumerate(folds) if f == fold]),
                 "multi_candidate": metrics([i for i, f in enumerate(folds) if f == fold and multi[i]])}
                for fold in range(5)]
    # Role caches are read only after ranker scoring and never enter its features.
    try:
        role = v12.scored_outcomes(rows, method="role", cache_only=True)
        if (role["alignment_sha256"] != v12._digest(layout) or role["fold_ids"] != folds
                or role["clusters"] != clusters or role["multi_candidate"] != multi or role["seed"] != 42):
            raise ValueError("Role comparison alignment mismatch")
        for name, mask in (("all", [1] * len(services)), ("multi_candidate", multi)):
            report[name]["vs_role"] = _paired(role["outcomes"], outcomes, clusters, mask)
        comparison = "complete"
    except (ValueError, RuntimeError, OSError, ImportError, KeyError):
        comparison = "unavailable: role cache missing, invalid, or unaligned"
    return {"status": "complete", "method": "conditional_logit", "metrics": report,
            "role_comparison": comparison, "folds": per_fold,
            "fold_sizes": [folds.count(f) for f in range(5)]}


def main(argv=None):
    parser = solution._SafeArgumentParser(description=__doc__, allow_abbrev=False)
    parser.parse_args(argv)
    low_priority()
    with threadpool_limits(limits=1):
        result = evaluate(v12._read_training())
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(json.dumps({"event": "evaluation_failed", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2)
