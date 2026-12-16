"""V4 CLI: fixed half-V3, half-focus candidate probabilities.

Run with the project interpreter: ``.venv/Scripts/python -m approaches.v4.v4 {evaluate,validate,predict}``.
All thresholds and candidate selection remain the frozen V3 production rules.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Sequence

from approaches.v4 import focus
from approaches.v2 import selector
from approaches.common import solution
from approaches.v3 import spans
from approaches.v3 import v3


Row = dict[str, str]
CandidateRows = list[list]


def _prepare(rows: Sequence[Row]) -> CandidateRows:
    return [spans.candidates(json.loads(row["payload"]), row["vertical"])
            for row in rows]


def _check_alignment(rows: Sequence[Row], candidates: Sequence[Sequence],
                     probabilities: Sequence[Sequence[float]], label: str) -> None:
    if len(rows) != len(candidates) or len(rows) != len(probabilities):
        raise ValueError(f"{label} must return one candidate/probability group per row")
    for index, (candidate_group, probability_group) in enumerate(zip(candidates, probabilities)):
        if len(candidate_group) != len(probability_group):
            raise ValueError(f"{label} candidate alignment failed at row {index}")
        if any(not math.isfinite(float(value)) for value in probability_group):
            raise ValueError(f"{label} returned a non-finite probability")


def _fit_fold(train_rows: Sequence[Row], rows: Sequence[Row],
              train_candidates: CandidateRows, candidates: CandidateRows
              ) -> tuple[dict[str, list[list[float]]], list[list[float]]]:
    if len(train_rows) != len(train_candidates) or len(rows) != len(candidates):
        raise ValueError("Rows and candidate groups must have equal lengths")
    v3_probabilities = v3._fit_fold(train_rows, rows, train_candidates, candidates, True)
    focus_probabilities = focus.fit_predict(train_rows, rows, train_candidates, candidates)
    _check_alignment(rows, candidates, focus_probabilities, "focus.fit_predict")
    if "blend" not in v3_probabilities:
        raise ValueError("v3._fit_fold did not return its production blend")
    _check_alignment(rows, candidates, v3_probabilities["blend"], "v3._fit_fold")
    combined = [[(float(base) + float(extra)) / 2.0
                 for base, extra in zip(base_group, focus_group)]
                for base_group, focus_group in zip(v3_probabilities["blend"], focus_probabilities)]
    _check_alignment(rows, candidates, combined, "V4 blend")
    return v3_probabilities, combined


def predict(train_rows: Sequence[Row], rows: Sequence[Row]) -> list[str]:
    """Fit on supplied training rows and return predictions in input order."""
    train_candidates = _prepare(train_rows)
    candidates = _prepare(rows)
    _, probabilities = _fit_fold(train_rows, rows, train_candidates, candidates)
    return v3._selected_predictions(rows, candidates, {"blend": probabilities})


def _score(label: str, rows: Sequence[Row], predictions: Sequence[str]) -> None:
    result = solution.score(rows, predictions)
    print(f"{label}: " + " ".join(f"{vertical}={result[vertical]:.6f}"
                               for vertical in solution.VERTICALS)
          + f" macro={result['macro']:.6f}")


def _evaluate(train_path: Path) -> None:
    started = time.perf_counter()
    rows = solution.read_rows(train_path)
    folds = solution.fold_ids(rows)
    candidates = _prepare(rows)
    v3_oof = {name: [[] for _ in rows] for name in v3.MODELS}
    v4_oof: list[list[float] | None] = [None] * len(rows)
    for fold in sorted(set(folds)):
        train_idx = [i for i, assigned in enumerate(folds) if assigned != fold]
        held_idx = [i for i, assigned in enumerate(folds) if assigned == fold]
        predicted, combined = _fit_fold(
            [rows[i] for i in train_idx], [rows[i] for i in held_idx],
            [candidates[i] for i in train_idx], [candidates[i] for i in held_idx])
        for name in v3.MODELS:
            if name not in predicted:
                raise ValueError(f"V3 OOF model missing: {name}")
            _check_alignment([rows[i] for i in held_idx], [candidates[i] for i in held_idx],
                             predicted[name], f"V3 {name}")
            for index, group in zip(held_idx, predicted[name]):
                v3_oof[name][index] = group
        for index, group in zip(held_idx, combined):
            v4_oof[index] = group

    expected_names = (*v3.MODELS, "v4")
    predictions: dict[str, list[str]] = {}
    for name in expected_names:
        probs = v4_oof if name == "v4" else v3_oof[name]
        if any(group is None for group in probs):
            raise ValueError(f"Incomplete OOF probabilities for {name}")
        normalized = [group for group in probs if group is not None]
        _check_alignment(rows, candidates, normalized, f"OOF {name}")
        predictions[name] = v3._selected_predictions(rows, candidates, {"blend": normalized})

    for name in expected_names:
        _score(f"{name} pooled", rows, predictions[name])
        for fold in sorted(set(folds)):
            indexes = [i for i, assigned in enumerate(folds) if assigned == fold]
            _score(f"{name} fold {fold + 1}", [rows[i] for i in indexes],
                   [predictions[name][i] for i in indexes])
    print(f"runtime_seconds={time.perf_counter() - started:.3f}")


def _validate(train_path: Path, val_path: Path) -> None:
    started = time.perf_counter()
    train_rows = solution.read_rows(train_path)
    val_rows = solution.read_rows(val_path)
    train_candidates = _prepare(train_rows)
    val_candidates = _prepare(val_rows)
    v3_probabilities, v4_probabilities = _fit_fold(
        train_rows, val_rows, train_candidates, val_candidates)
    v3_predictions = v3._selected_predictions(val_rows, val_candidates, v3_probabilities)
    v4_predictions = v3._selected_predictions(
        val_rows, val_candidates, {"blend": v4_probabilities})
    _score("v3 full val", val_rows, v3_predictions)
    _score("v4 full val", val_rows, v4_predictions)

    train_ids = {row["chat_id"] for row in train_rows}
    train_payloads = {solution._normalized_payload(row) for row in train_rows}
    clean_indices = [i for i, row in enumerate(val_rows)
                     if row["chat_id"] not in train_ids
                     and solution._normalized_payload(row) not in train_payloads]
    clean_rows = [val_rows[i] for i in clean_indices]
    print(f"val_overlap_excluded={len(val_rows) - len(clean_rows)} clean_rows={len(clean_rows)}")
    _score("v3 val excluding normalized-payload/ID overlaps", clean_rows,
           [v3_predictions[i] for i in clean_indices])
    _score("v4 val excluding normalized-payload/ID overlaps", clean_rows,
           [v4_predictions[i] for i in clean_indices])
    print(f"runtime_seconds={time.perf_counter() - started:.3f}")


def _predict(train_path: Path, test_path: Path, output: Path) -> None:
    selector._validate_output(output, train_path, test_path)
    train_rows = solution.read_rows(train_path)
    rows = solution.read_rows(test_path)
    train_candidates = _prepare(train_rows)
    candidates = _prepare(rows)
    _, probabilities = _fit_fold(train_rows, rows, train_candidates, candidates)
    predictions = v3._selected_predictions(rows, candidates, {"blend": probabilities})
    selector._validate_output(output, train_path, test_path)
    solution.write_answer(output, rows, predictions)
    print(f"Wrote {len(predictions)} predictions using v4")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[2]
    evaluate = commands.add_parser("evaluate", help="grouped OOF comparison using train.csv only")
    evaluate.add_argument("--train", type=Path, default=root / "train.csv")
    validate = commands.add_parser("validate", help="fit train.csv and assess val.csv")
    validate.add_argument("--train", type=Path, default=root / "train.csv")
    validate.add_argument("--val", type=Path, default=root / "val.csv")
    predict_parser = commands.add_parser("predict", help="fit train.csv and write test predictions")
    predict_parser.add_argument("--train", type=Path, default=root / "train.csv")
    predict_parser.add_argument("--test", type=Path, default=root / "test.csv")
    predict_parser.add_argument("--output", type=Path, default=root / "answer.csv")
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
