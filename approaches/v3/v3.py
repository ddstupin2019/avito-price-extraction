"""V3 CLI for expanded candidate extraction and probability models.

Run with the project interpreter: ``.venv/Scripts/python -m approaches.v3.v3 {evaluate,validate,predict}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from approaches.v1 import prices
from approaches.v2 import selector
from approaches.common import solution


Row = dict[str, str]
CandidateRows = list[list[prices.Candidate]]
MODELS = ("logistic", "boost", "blend")
BEST_MODEL = "blend"
THRESHOLDS: dict[str, float] = {
    "Goods": 0.45,
    "Realty": 0.45,
    "Transport": 0.50,
    "Services": 0.25,
}
FIXED_THRESHOLD = 0.40
THRESHOLD_GRID = tuple(round(value / 100, 2) for value in range(20, 71, 5))


def _spans():
    try:
        from approaches.v3 import spans
    except ImportError as exc:
        raise RuntimeError("The task runtime module 'spans' is unavailable") from exc
    return spans


def _boost():
    try:
        from approaches.v3 import boost
    except ImportError as exc:
        raise RuntimeError("The task runtime module 'boost' is unavailable") from exc
    return boost


def _prepare(rows: Sequence[Row], spans_module: Any) -> CandidateRows:
    return [spans_module.candidates(json.loads(row["payload"]), row["vertical"])
            for row in rows]


def _logistic_prepare(rows: Sequence[Row], candidates: CandidateRows) -> selector.Prepared:
    prepared = []
    for row, row_candidates in zip(rows, candidates):
        messages = json.loads(row["payload"])
        features = [selector._features(messages, row["vertical"], row_candidates, candidate)
                    for candidate in row_candidates]
        prepared.append((row_candidates, features))
    return prepared


def _probabilities(model: selector.Model,
                   prepared: selector.Prepared) -> list[list[float]]:
    """Apply selector's fitted vectorizer/classifier without its fixed-threshold chooser."""
    vectorizer, classifier = model
    count = sum(len(candidates) for candidates, _ in prepared)
    if not count:
        return [[] for _ in prepared]
    if isinstance(classifier, (int, float)):
        flat = [float(classifier)] * count
    else:
        assert vectorizer is not None
        matrix = vectorizer.transform(features for _, feature_rows in prepared
                                      for features in feature_rows)
        positive = list(classifier.classes_).index(1)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            flat = [float(value) for value in classifier.predict_proba(matrix)[:, positive]]
    result: list[list[float]] = []
    offset = 0
    for candidates, _ in prepared:
        result.append(flat[offset:offset + len(candidates)])
        offset += len(candidates)
    return result


def _choose(candidates: list[prices.Candidate], probabilities: Sequence[float],
            threshold: float) -> str:
    eligible = [(float(probability), candidate) for candidate, probability
                in zip(candidates, probabilities) if probability > threshold]
    if not eligible:
        return "NONE"
    return max(eligible, key=lambda pair: (
        pair[0], pair[1].value, pair[1].confidence, pair[1].index, pair[1].start
    ))[1].text


def _convert(rows: Sequence[Row], candidates: CandidateRows,
             probabilities: Sequence[Sequence[float]],
             thresholds: dict[str, float] | float) -> list[str]:
    predictions = []
    for row, row_candidates, row_probabilities in zip(rows, candidates, probabilities):
        threshold = thresholds if isinstance(thresholds, float) else thresholds[row["vertical"]]
        predictions.append(_choose(row_candidates, row_probabilities, threshold))
    return predictions


def _selected_predictions(rows: Sequence[Row], candidates: CandidateRows,
                          probabilities: dict[str, list[list[float]]]) -> list[str]:
    if BEST_MODEL not in MODELS:
        raise ValueError("BEST_MODEL must be one of logistic, boost, or blend")
    return _convert(rows, candidates, probabilities[BEST_MODEL], THRESHOLDS)


def _fit_fold(train_rows: Sequence[Row], rows: Sequence[Row],
              train_candidates: CandidateRows, candidates: CandidateRows,
              include_boost: bool) -> dict[str, list[list[float]]]:
    train_prepared = _logistic_prepare(train_rows, train_candidates)
    model = selector._fit(train_rows, train_prepared)
    result = {"logistic": _probabilities(model, _logistic_prepare(rows, candidates))}
    if include_boost:
        boost_probabilities = _boost().fit_predict(
            train_rows, rows, train_candidates, candidates)
        if (len(boost_probabilities) != len(rows)
                or any(len(values) != len(row_candidates)
                       for values, row_candidates in zip(boost_probabilities, candidates))):
            raise ValueError("boost.fit_predict must return one probability per candidate")
        result["boost"] = [[float(value) for value in values]
                           for values in boost_probabilities]
    if include_boost:
        result["blend"] = [[(a + b) / 2 for a, b in zip(left, right)]
                            for left, right in zip(result["logistic"], result["boost"])]
    return result


def _empty_probabilities(rows: Sequence[Row], candidates: CandidateRows) -> dict[str, list[list[float]]]:
    return {name: [[] for _ in rows] for name in MODELS}


def _oof(rows: Sequence[Row], folds: Sequence[int], candidates: CandidateRows,
         include_boost: bool = True) -> dict[str, list[list[float]]]:
    if len(rows) != len(folds) or len(rows) != len(candidates):
        raise ValueError("Rows, folds, and candidate collections must have equal lengths")
    result = _empty_probabilities(rows, candidates)
    for fold in sorted(set(folds)):
        train_idx = [i for i, value in enumerate(folds) if value != fold]
        held_idx = [i for i, value in enumerate(folds) if value == fold]
        predicted = _fit_fold([rows[i] for i in train_idx], [rows[i] for i in held_idx],
                              [candidates[i] for i in train_idx],
                              [candidates[i] for i in held_idx], include_boost)
        for name, row_probs in predicted.items():
            for index, probability in zip(held_idx, row_probs):
                result[name][index] = probability
    return result


def _best_threshold(rows: Sequence[Row], probabilities: Sequence[Sequence[float]],
                    candidates: CandidateRows, vertical: str) -> float:
    indexes = [i for i, row in enumerate(rows) if row["vertical"] == vertical]
    if not indexes:
        return 0.40
    subset_rows = [rows[i] for i in indexes]
    options = []
    for threshold in THRESHOLD_GRID:
        predictions = [_choose(candidates[i], probabilities[i], threshold) for i in indexes]
        score = solution.score(subset_rows, predictions)[vertical]
        options.append((score, -abs(threshold - 0.40), -threshold, threshold))
    return max(options)[-1]


def _thresholds(rows: Sequence[Row], candidates: CandidateRows,
                probabilities: Sequence[Sequence[float]]) -> dict[str, float]:
    return {vertical: _best_threshold(rows, probabilities, candidates, vertical)
            for vertical in solution.VERTICALS}


def _report(label: str, rows: Sequence[Row], predictions: Sequence[str]) -> dict[str, Any]:
    result = solution.evaluate(rows, predictions)
    scores = result["scores"]
    print(f"{label}: " + " ".join(f"{v}={scores[v]:.4f}" for v in solution.VERTICALS)
          + f" macro={scores['macro']:.4f}")
    return result


def _format_thresholds(thresholds: dict[str, float]) -> str:
    return " ".join(f"{v}={thresholds[v]:.2f}" for v in solution.VERTICALS)


def _evaluate(train_path: Path) -> None:
    rows = solution.read_rows(train_path)
    folds = solution.fold_ids(rows)
    candidates = _prepare(rows, _spans())
    oof = _oof(rows, folds, candidates)
    all_thresholds: dict[str, dict[str, float]] = {}
    predictions_by_model: dict[str, list[str]] = {}
    for model in MODELS:
        probabilities = oof[model]
        fixed = _convert(rows, candidates, probabilities, FIXED_THRESHOLD)
        _report(f"{model} fixed 0.40", rows, fixed)
        per_vertical = _thresholds(rows, candidates, probabilities)
        all_thresholds[model] = per_vertical
        _report(f"{model} production-threshold OOF", rows,
                _convert(rows, candidates, probabilities, per_vertical))
        # Approximate development only: threshold for held-out fold comes from other-fold OOF.
        crossfit = ["NONE"] * len(rows)
        for fold in sorted(set(folds)):
            other = [i for i, assignment in enumerate(folds) if assignment != fold]
            subset_rows = [rows[i] for i in other]
            subset_candidates = [candidates[i] for i in other]
            subset_probs = [probabilities[i] for i in other]
            thresholds = _thresholds(subset_rows, subset_candidates, subset_probs)
            for i in range(len(rows)):
                if folds[i] == fold:
                    crossfit[i] = _choose(candidates[i], probabilities[i],
                                          thresholds[rows[i]["vertical"]])
            _report(f"{model} cross-fit fold {fold + 1}",
                    [rows[i] for i in range(len(rows)) if folds[i] == fold],
                    [crossfit[i] for i in range(len(rows)) if folds[i] == fold])
            print(f"  thresholds from other-fold OOF: {_format_thresholds(thresholds)}")
        _report(f"{model} cross-fit approximate development", rows, crossfit)
        predictions_by_model[model] = _convert(rows, candidates, probabilities, per_vertical)
        print(f"  production thresholds: {_format_thresholds(per_vertical)}")

    for fold in range(solution.FOLD_COUNT):
        indexes = [i for i, assignment in enumerate(folds) if assignment == fold]
        for model in MODELS:
            subset = [rows[i] for i in indexes]
            pred = [predictions_by_model[model][i] for i in indexes]
            scores = solution.score(subset, pred)
            print(f"{model} production-threshold fold {fold + 1} macro={scores['macro']:.4f}")
            print(f"  production thresholds: {_format_thresholds(all_thresholds[model])}")
    # Error diagnostics for the strongest model under its OOF-optimized production thresholds.
    result = solution.evaluate(rows, predictions_by_model[BEST_MODEL])
    print(f"selected OOF model={BEST_MODEL} error counts:")
    for vertical in solution.VERTICALS:
        counts = result["counts"][vertical]
        print(f"  {vertical}: FP={counts['fp']} FN={counts['fn']} wrong_span={counts['wrong_span']}")
    print("NOTE: cross-fit thresholds are approximate development, not nested CV.")


def _validate(train_path: Path, val_path: Path) -> None:
    train_rows = solution.read_rows(train_path)
    val_rows = solution.read_rows(val_path)
    spans_module = _spans()
    train_candidates = _prepare(train_rows, spans_module)
    val_candidates = _prepare(val_rows, spans_module)
    probabilities = _fit_fold(train_rows, val_rows, train_candidates, val_candidates, True)
    _report(f"v3 {BEST_MODEL} frozen thresholds", val_rows,
            _selected_predictions(val_rows, val_candidates, probabilities))
    _report("v2 comparator", val_rows, selector.predict(train_rows, val_rows))


def _predict(train_path: Path, test_path: Path, output: Path) -> None:
    selector._validate_output(output, train_path, test_path)
    train_rows = solution.read_rows(train_path)
    test_rows = solution.read_rows(test_path)
    spans_module = _spans()
    train_candidates = _prepare(train_rows, spans_module)
    test_candidates = _prepare(test_rows, spans_module)
    probabilities = _fit_fold(train_rows, test_rows, train_candidates, test_candidates, True)
    predictions = _selected_predictions(test_rows, test_candidates, probabilities)
    selector._validate_output(output, train_path, test_path)
    solution.write_answer(output, test_rows, predictions)
    print(f"Wrote {len(predictions)} predictions using {BEST_MODEL}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[2]
    evaluate = commands.add_parser("evaluate", help="OOF comparisons using train.csv only")
    evaluate.add_argument("--train", type=Path, default=root / "train.csv")
    validate = commands.add_parser("validate", help="fit train.csv and assess val.csv")
    validate.add_argument("--train", type=Path, default=root / "train.csv")
    validate.add_argument("--val", type=Path, default=root / "val.csv")
    predict = commands.add_parser("predict", help="fit train.csv and write test predictions")
    predict.add_argument("--train", type=Path, default=root / "train.csv")
    predict.add_argument("--test", type=Path, default=root / "test.csv")
    predict.add_argument("--output", type=Path, default=root / "answer.csv")
    args = parser.parse_args(argv)
    if args.train.name != "train.csv":
        parser.error("--train must name train.csv")
    if args.command == "evaluate":
        _evaluate(args.train)
    elif args.command == "validate":
        if args.val.name != "val.csv":
            parser.error("--val must name val.csv")
        _validate(args.train, args.val)
    else:
        if args.test.name != "test.csv":
            parser.error("--test must name test.csv")
        _predict(args.train, args.test, args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {type(exc).__name__}; check inputs and local dependencies", file=sys.stderr)
        raise SystemExit(2)
