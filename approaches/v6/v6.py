"""V6 grouped nested meta-model comparison and submission-safe validation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

from approaches.common import solution
from approaches.v3 import v3

Row = dict[str, str]
CandidateRows = list[list]
BASE_NAMES = ("logistic", "boost", "focus", "neural")
META_NAMES = ("stack", "rank", "gate", "experts")
PREDICTION_METHODS = (*META_NAMES, "hybrid")
# V5 = (V4 + neural) / 2; V4 = ((logistic + boost) / 2 + focus) / 2.
V5_WEIGHTS = {"logistic": 0.125, "boost": 0.125, "focus": 0.25, "neural": 0.5}
VALIDATION_METHODS = (*PREDICTION_METHODS, *(f"ablate_{name}" for name in BASE_NAMES))


def _modules():
    try:
        from approaches.v6 import v6_base
        from approaches.v6 import v6_meta
    except ImportError as exc:
        raise RuntimeError("V6 base/meta modules are unavailable") from exc
    return v6_base, v6_meta


def _cache(cache_dir: Path | None) -> Path:
    return cache_dir if cache_dir is not None else Path(__file__).resolve().parents[2] / "generated" / "v6" / "base"


def _groups(rows: Sequence[Row]) -> CandidateRows:
    from approaches.v3 import spans
    return [spans.candidates(json.loads(row["payload"]), row["vertical"]) for row in rows]


def _validate_groups(rows: Sequence[Row], groups: Sequence[Sequence], label: str) -> None:
    if len(rows) != len(groups):
        raise ValueError(f"{label}: rows/groups length mismatch")
    for row_index, (row, group) in enumerate(zip(rows, groups)):
        messages = json.loads(row["payload"])
        for candidate in group:
            if (candidate.index < 0 or candidate.index >= len(messages)
                    or messages[candidate.index].get("side") is not False
                    or messages[candidate.index]["text"][candidate.start:candidate.end] != candidate.text):
                raise ValueError(f"{label}: invalid original candidate span at row {row_index}")


def _checked_scores(rows: Sequence[Row], groups: Sequence[Sequence], raw, label: str,
                    *, empty_indices: set[int] | None = None) -> dict[str, list[list[float]]]:
    if not isinstance(raw, dict) or set(raw) != set(BASE_NAMES):
        raise ValueError(f"{label}: base model keys must be {BASE_NAMES}")
    checked = {}
    for name in BASE_NAMES:
        values = raw[name]
        if len(values) != len(rows):
            raise ValueError(f"{label}: {name} row alignment mismatch")
        out = []
        for index, (group, probs) in enumerate(zip(groups, values)):
            if empty_indices is not None and index in empty_indices and not probs:
                out.append([])
                continue
            if len(group) != len(probs):
                raise ValueError(f"{label}: {name} candidate alignment failed at row {index}")
            scores = [float(p) for p in probs]
            if any(not math.isfinite(p) or p < 0 or p > 1 for p in scores):
                raise ValueError(f"{label}: invalid {name} probability")
            out.append(scores)
        checked[name] = out
    return checked


def _blend(scores: dict[str, list[list[float]]], weights: dict[str, float]) -> list[list[float]]:
    total = sum(weight for weight in weights.values() if weight > 0)
    if not total:
        raise ValueError("blend requires a positive weight")
    length = len(scores[BASE_NAMES[0]])
    return [[sum(weights[name] * scores[name][i][j] for name in BASE_NAMES
                 if weights.get(name, 0) > 0) / total
             for j in range(len(scores[BASE_NAMES[0]][i]))]
            for i in range(length)]


def _select(rows: Sequence[Row], groups: CandidateRows,
            probabilities: Sequence[Sequence[float]]) -> list[str]:
    if len(rows) != len(groups) or len(rows) != len(probabilities):
        raise ValueError("V6 prediction rows/groups alignment mismatch")
    for i, (candidates, scores) in enumerate(zip(groups, probabilities)):
        if len(candidates) != len(scores):
            raise ValueError(f"V6 prediction candidate alignment failed at row {i}")
        converted = [float(score) for score in scores]
        if any(not math.isfinite(score) or score < 0 or score > 1 for score in converted):
            raise ValueError("V6 prediction contains an invalid probability")
    return v3._convert(rows, groups, probabilities, v3.THRESHOLDS)


def _groups_arg(groups: Sequence[Sequence], indexes: Sequence[int]):
    return [groups[i] for i in indexes]


def _rows_arg(rows: Sequence[Row], indexes: Sequence[int]):
    return [rows[i] for i in indexes]


def _feature_rows(rows: Sequence[Row], *, keep_targets: bool = False) -> list[Row]:
    """Remove identifiers from all model inputs, and labels from prediction inputs."""
    return [{key: value for key, value in row.items()
             if key != "chat_id" and (keep_targets or key != "target")} for row in rows]


def _predict_meta(meta, method: str, train_rows, train_groups, train_scores,
                  rows, groups, scores) -> list[str]:
    result = meta.predict(method, train_rows, train_groups, train_scores, rows, groups, scores)
    if len(result) != len(rows) or any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"meta model {method} returned invalid predictions")
    return list(result)


def _hybrid(rows: Sequence[Row], gate_predictions: Sequence[str],
            v5_predictions: Sequence[str]) -> list[str]:
    """Exploratory vertical routing: frozen V5 for Services, gate otherwise."""
    if len(rows) != len(gate_predictions) or len(rows) != len(v5_predictions):
        raise ValueError("hybrid prediction alignment mismatch")
    return [v5 if row["vertical"] == "Services" else gate
            for row, gate, v5 in zip(rows, gate_predictions, v5_predictions)]


def predict(train_rows: Sequence[Row], rows: Sequence[Row], method: str, *,
            cache_dir: Path | None = None) -> list[str]:
    """Fit a meta model from train OOF base scores, then predict rows in order."""
    if method not in PREDICTION_METHODS:
        raise ValueError(f"method must be one of {PREDICTION_METHODS}")
    base, meta = _modules()
    train_groups, groups = _groups(train_rows), _groups(rows)
    _validate_groups(train_rows, train_groups, "train")
    _validate_groups(rows, groups, "rows")
    folds = solution.fold_ids(train_rows)
    cache = _cache(cache_dir)
    train_scores = _checked_scores(train_rows, train_groups,
                                   base.oof(train_rows, train_groups, folds, cache_dir=cache), "train OOF")
    feature_rows = _feature_rows(rows)
    scores = _checked_scores(feature_rows, groups,
                             base.fit_predict(_feature_rows(train_rows, keep_targets=True), feature_rows,
                                              train_groups, groups), "inference")
    train_features = _feature_rows(train_rows, keep_targets=True)
    if method == "hybrid":
        gate = _predict_meta(meta, "gate", train_features, train_groups, train_scores,
                             feature_rows, groups, scores)
        v5_predictions = _select(rows, groups, _blend(scores, V5_WEIGHTS))
        return _hybrid(rows, gate, v5_predictions)
    return _predict_meta(meta, method, train_features, train_groups,
                         train_scores, feature_rows, groups, scores)


def evaluate(rows: Sequence[Row], *, cache_dir: Path | None = None) -> dict[str, list[str]]:
    """Produce strictly nested grouped OOF predictions for V5, ablations and meta methods."""
    base, meta = _modules()
    rows = list(rows)
    groups = _groups(rows)
    _validate_groups(rows, groups, "evaluate")
    folds = solution.fold_ids(rows)
    if len(folds) != len(rows) or not rows:
        raise ValueError("evaluate requires non-empty rows and aligned fold assignments")
    cache = _cache(cache_dir)
    ordinary = _checked_scores(rows, groups, base.oof(rows, groups, folds, cache_dir=cache), "OOF")
    pred = {name: [""] * len(rows) for name in (
        "v5", "ablate_logistic", "ablate_boost", "ablate_focus", "ablate_neural", *META_NAMES
    )}
    for name, weights in [("v5", V5_WEIGHTS)] + [
        (f"ablate_{key}", {k: (0.0 if k == key else v) for k, v in V5_WEIGHTS.items()})
        for key in BASE_NAMES
    ]:
        probs = _blend(ordinary, weights)
        pred[name] = _select(rows, groups, probs)

    for outer in sorted(set(folds)):
        print(f"outer_fold={outer + 1}/{len(set(folds))}")
        train_idx = [i for i, fold in enumerate(folds) if fold != outer]
        held_idx = [i for i, fold in enumerate(folds) if fold == outer]
        inner_raw = base.oof(rows, groups, folds, outer=outer, cache_dir=cache)
        inner = _checked_scores(rows, groups, inner_raw, f"inner OOF {outer}",
                                empty_indices=set(held_idx))
        # Train only on the remaining outer-training rows; excluded rows must be placeholders.
        if any(inner[n][i] for n in BASE_NAMES for i in held_idx):
            raise ValueError("inner OOF must leave outer-held rows empty")
        fitted_rows = _feature_rows(_rows_arg(rows, train_idx), keep_targets=True)
        fitted_groups = _groups_arg(groups, train_idx)
        fitted_scores = {key: [inner[key][i] for i in train_idx] for key in BASE_NAMES}
        held_rows = _feature_rows(_rows_arg(rows, held_idx))
        held_groups = _groups_arg(groups, held_idx)
        held_scores = {key: [ordinary[key][i] for i in held_idx] for key in BASE_NAMES}
        for method in META_NAMES:
            values = _predict_meta(meta, method, fitted_rows, fitted_groups, fitted_scores,
                                   held_rows, held_groups, held_scores)
            for index, value in zip(held_idx, values):
                pred[method][index] = value
    if any(not all(values) for values in pred.values()):
        raise ValueError("incomplete grouped OOF predictions")
    pred["hybrid"] = _hybrid(rows, pred["gate"], pred["v5"])
    return pred


def _report(label: str, rows: Sequence[Row], predictions: Sequence[str]) -> dict:
    result = solution.evaluate(rows, predictions)
    scores = result["scores"]
    print(f"{label}: " + " ".join(f"{v}={scores[v]:.6f}" for v in solution.VERTICALS)
          + f" macro={scores['macro']:.6f}")
    for vertical in solution.VERTICALS:
        c = result["counts"][vertical]
        print(f"  {vertical}: FP={c['fp']} FN={c['fn']} wrong_span={c['wrong_span']}")
    return result


def _evaluate_cli(train_path: Path, cache_dir: Path | None = None) -> None:
    rows = solution.read_rows(train_path)
    folds = solution.fold_ids(rows)
    predictions = evaluate(rows, cache_dir=cache_dir)
    results = {}
    for name, values in predictions.items():
        label = "hybrid exploratory (post-validation inspection)" if name == "hybrid" else name
        results[name] = _report(f"{label} pooled", rows, values)
    baseline = results["v5"]["scores"]["macro"]
    for fold in sorted(set(folds)):
        indices = [i for i, assigned in enumerate(folds) if assigned == fold]
        fold_rows = _rows_arg(rows, indices)
        reference = solution.score(fold_rows, [predictions["v5"][i] for i in indices])["macro"]
        for name, values in predictions.items():
            if name == "v5":
                continue
            score = solution.score(fold_rows, [values[i] for i in indices])["macro"]
            print(f"{name} fold {fold + 1} macro={score:.6f} delta_vs_v5={score-reference:+.6f}")
    best = "v5"
    for name in (*META_NAMES, "ablate_logistic", "ablate_boost", "ablate_focus", "ablate_neural"):
        if results[name]["scores"]["macro"] > results[best]["scores"]["macro"]:
            best = name
    print(f"best_training_method={best} pooled_macro={results[best]['scores']['macro']:.6f} v5_macro={baseline:.6f}")


def _validate(train_path: Path, val_path: Path, method: str, cache_dir: Path | None = None) -> None:
    base, meta = _modules()
    train_rows, val_rows = solution.read_rows(train_path), solution.read_rows(val_path)
    train_groups, val_groups = _groups(train_rows), _groups(val_rows)
    _validate_groups(train_rows, train_groups, "train")
    _validate_groups(val_rows, val_groups, "validation")
    train_scores = _checked_scores(train_rows, train_groups,
        base.oof(train_rows, train_groups, solution.fold_ids(train_rows), cache_dir=_cache(cache_dir)), "train OOF")
    train_features = _feature_rows(train_rows, keep_targets=True)
    val_features = _feature_rows(val_rows)
    val_scores = _checked_scores(val_features, val_groups,
        base.fit_predict(train_features, val_features, train_groups, val_groups), "validation")
    predictions = {"v5": _select(val_rows, val_groups, _blend(val_scores, V5_WEIGHTS))}
    if method == "hybrid":
        gate = _predict_meta(meta, "gate", train_features, train_groups, train_scores,
                             val_features, val_groups, val_scores)
        v5_predictions = predictions["v5"]
        predictions["gate"] = gate
        predictions["hybrid"] = _hybrid(val_rows, gate, v5_predictions)
    elif method in META_NAMES:
        predictions[method] = _predict_meta(meta, method, train_features, train_groups, train_scores,
                                            val_features, val_groups, val_scores)
    else:
        excluded = method.removeprefix("ablate_")
        if excluded not in BASE_NAMES:
            raise ValueError(f"unknown validation method: {method}")
        ablated = {name: (0.0 if name == excluded else weight)
                   for name, weight in V5_WEIGHTS.items()}
        predictions[method] = _select(val_rows, val_groups, _blend(val_scores, ablated))
    for name, values in predictions.items():
        _report(f"{name} full val", val_rows, values)
    ids = {row["chat_id"] for row in train_rows}
    payloads = {solution._normalized_payload(row) for row in train_rows}
    clean = [i for i, row in enumerate(val_rows) if row["chat_id"] not in ids
             and solution._normalized_payload(row) not in payloads]
    print(f"val_overlap_excluded={len(val_rows)-len(clean)} clean_rows={len(clean)}")
    for name, values in predictions.items():
        _report(f"{name} val excluding ID/normalized-payload overlap", _rows_arg(val_rows, clean),
                [values[i] for i in clean])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[2]
    evaluate_parser = commands.add_parser("evaluate", help="nested grouped comparison using train.csv only")
    evaluate_parser.add_argument("--train", type=Path, default=root / "train.csv")
    validate_parser = commands.add_parser("validate", help="train on train.csv and assess val.csv")
    validate_parser.add_argument("--train", type=Path, default=root / "train.csv")
    validate_parser.add_argument("--val", type=Path, default=root / "val.csv")
    validate_parser.add_argument("--method", choices=VALIDATION_METHODS, required=True)
    for command in (evaluate_parser, validate_parser):
        command.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    if args.train.name != "train.csv":
        parser.error("--train must name train.csv")
    if args.command == "evaluate":
        _evaluate_cli(args.train, args.cache_dir)
    else:
        if args.val.name != "val.csv":
            parser.error("--val must name val.csv")
        _validate(args.train, args.val, args.method, args.cache_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {type(exc).__name__}; operation failed", file=sys.stderr)
        raise SystemExit(2)
