"""Aggregate-only metrics for the V11 Services OOF prediction views."""
from __future__ import annotations

from approaches.v10 import v10

METHODS = ("v5", "services_only", "general", "adapted")
FOLDS = tuple(range(5))


def _counts(rows, predictions):
    predicted = positive = correct = fp = fn = wrong = 0
    for row, guess in zip(rows, predictions):
        target = row["target"]
        predicted += guess != "NONE"
        positive += target != "NONE"
        correct += guess != "NONE" and target != "NONE" and guess == target
        fp += target == "NONE" and guess != "NONE"
        fn += target != "NONE" and guess == "NONE"
        wrong += target != "NONE" and guess != "NONE" and guess != target
    precision = correct / predicted if predicted else 0.0
    recall = correct / positive if positive else 0.0
    f1 = 2 * correct / (predicted + positive) if predicted + positive else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "P": predicted, "T": positive, "C": correct,
            "FP": fp, "FN": fn, "wrong": wrong}


def _paired(rows, before, after):
    fixes = regressions = changed = 0
    for row, old, new in zip(rows, before, after):
        was_right, now_right = old == row["target"], new == row["target"]
        fixes += not was_right and now_right
        regressions += was_right and not now_right
        changed += old != new
    return {"fixes": fixes, "regressions": regressions, "changed": changed}


def _validate(rows, folds, predictions, clusters):
    if not rows or len(folds) != len(rows):
        raise ValueError("service rows and folds must be nonempty and aligned")
    if any(not isinstance(row, dict) or row.get("vertical") != "Services"
           or not isinstance(row.get("target"), str) or not row["target"] for row in rows):
        raise ValueError("service_rows must contain labeled Services rows")
    if any(type(fold) is not int or fold not in FOLDS for fold in folds):
        raise ValueError("service folds must be integers from 0 through 4")
    if not isinstance(predictions, dict) or set(predictions) != set(METHODS):
        raise ValueError("predictions must contain exactly v5, services_only, general, adapted")
    for name in METHODS:
        values = predictions[name]
        if not isinstance(values, (list, tuple)) or len(values) != len(rows) or any(
                not isinstance(value, str) or not value for value in values):
            raise ValueError(f"{name} predictions must be nonempty strings aligned to rows")
    if (not isinstance(clusters, (list, tuple)) or not clusters
            or any(not isinstance(cluster, (list, tuple)) or not cluster for cluster in clusters)):
        raise ValueError("clusters must be nonempty groups of service-row positions")
    flattened = [i for cluster in clusters for i in cluster]
    if any(type(i) is not int or i < 0 or i >= len(rows) for i in flattened):
        raise ValueError("cluster positions must index service rows")
    if sorted(flattened) != list(range(len(rows))):
        raise ValueError("clusters must partition service rows exactly once")


def _vs(rows, folds, reference, measured, clusters):
    base = _counts(rows, reference)
    result = _counts(rows, measured)
    fold_results = []
    for fold in FOLDS:
        indexes = [i for i, assigned in enumerate(folds) if assigned == fold]
        fold_rows = [rows[i] for i in indexes]
        before = [reference[i] for i in indexes]
        after = [measured[i] for i in indexes]
        old, new = _counts(fold_rows, before), _counts(fold_rows, after)
        delta = new["f1"] - old["f1"]
        fold_results.append({"fold": fold, "reference_f1": old["f1"],
                             "f1": new["f1"], "delta": delta,
                             "macro_delta": delta / 4})
    # v10's paired bootstrap treats its `v5` entry as the reference; remap it
    # so the same fixed-seed grouped resamples compare against fresh general.
    interval = v10._bootstrap(rows, {"v5": list(reference), "measured": list(measured)},
                              clusters)["measured"]
    delta = result["f1"] - base["f1"]
    return {"reference_f1": base["f1"], "f1": result["f1"], "delta": delta,
            "macro_delta": delta / 4, "paired": _paired(rows, reference, measured),
            "delta_ci95": interval, "folds": fold_results}


def summarize(service_rows, service_folds, predictions, clusters) -> dict:
    """Return reproducible Services-only aggregate metrics; never return row text."""
    rows, folds = list(service_rows), list(service_folds)
    _validate(rows, folds, predictions, clusters)
    methods = {}
    for name in METHODS:
        values = list(predictions[name])
        metrics = _counts(rows, values)
        vs_v5 = _vs(rows, folds, predictions["v5"], values, clusters)
        methods[name] = {**metrics, "vs_v5": vs_v5}
        if name in ("services_only", "adapted"):
            methods[name]["vs_general"] = _vs(
                rows, folds, predictions["general"], values, clusters)
    return {"schema": 1, "status": "complete", "scope": "Services only; other verticals frozen",
            "methods": methods,
            "bootstrap": {"samples": v10.BOOTSTRAP_SAMPLES, "seed": v10.BOOTSTRAP_SEED,
                          "clusters": len(clusters), "confidence": 0.95,
                          "method": "paired ID/normalized-payload connected-cluster percentile"}}
