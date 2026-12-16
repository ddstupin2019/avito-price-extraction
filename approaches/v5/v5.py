"""V5 CLI: a fixed blend of the V4 comparator and neural probabilities.

Run with the project interpreter: ``.venv/Scripts/python -m approaches.v5.v5 {evaluate,validate,predict}``.
Candidate extraction and selection use the frozen V3 production rules.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Sequence

from approaches.v2 import selector
from approaches.common import solution
from approaches.v3 import v3
from approaches.v4 import v4


Row = dict[str, str]
CandidateRows = list[list]

# Keep this source-level constant easy to freeze/change after neural evaluation.
NEURAL_WEIGHT = 0.5


def _validate_weight(weight: float = NEURAL_WEIGHT) -> None:
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("NEURAL_WEIGHT must be finite and between 0 and 1")


def _check_alignment(rows: Sequence[Row], candidates: Sequence[Sequence],
                     probabilities: Sequence[Sequence[float]], label: str
                     ) -> list[list[float]]:
    if len(rows) != len(candidates) or len(rows) != len(probabilities):
        raise ValueError(f"{label} must return one candidate/probability group per row")
    result: list[list[float]] = []
    for index, (candidate_group, probability_group) in enumerate(zip(candidates, probabilities)):
        if len(candidate_group) != len(probability_group):
            raise ValueError(f"{label} candidate alignment failed at row {index}")
        converted = [float(value) for value in probability_group]
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in converted):
            raise ValueError(f"{label} probabilities must be finite and in [0, 1]")
        result.append(converted)
    return result


def _neural_fit_predict(train_rows: Sequence[Row], rows: Sequence[Row],
                        train_candidates: CandidateRows, candidates: CandidateRows
                        ) -> list[list[float]]:
    try:
        from approaches.v5 import neural
    except ImportError as exc:
        raise RuntimeError("The task runtime module 'neural' is unavailable") from exc
    return neural.fit_predict(train_rows, rows, train_candidates, candidates)


def _fit_fold(train_rows: Sequence[Row], rows: Sequence[Row],
              train_candidates: CandidateRows, candidates: CandidateRows
              ) -> tuple[list[list[float]], list[list[float]]]:
    """Return (V4 comparator, V5 blend), fitting both on identical candidate groups."""
    _validate_weight()
    if len(train_rows) != len(train_candidates) or len(rows) != len(candidates):
        raise ValueError("Rows and candidate groups must have equal lengths")

    # Pass the same prepared groups to both systems; V4 remains the comparator.
    _, v4_raw = v4._fit_fold(train_rows, rows, train_candidates, candidates)
    neural_raw = _neural_fit_predict(train_rows, rows, train_candidates, candidates)
    v4_probabilities = _check_alignment(rows, candidates, v4_raw, "v4._fit_fold")
    neural_probabilities = _check_alignment(rows, candidates, neural_raw, "neural.fit_predict")
    weight = NEURAL_WEIGHT
    combined = [[(1.0 - weight) * base + weight * neural
                 for base, neural in zip(base_group, neural_group)]
                for base_group, neural_group in zip(v4_probabilities, neural_probabilities)]
    return v4_probabilities, _check_alignment(rows, candidates, combined, "V5 blend")


def _prepare(rows: Sequence[Row]) -> CandidateRows:
    """Prepare candidate groups with V4's shared extractor."""
    return v4._prepare(rows)


def _predictions(rows: Sequence[Row], candidates: CandidateRows,
                 probabilities: Sequence[Sequence[float]]) -> list[str]:
    return v3._convert(rows, candidates, probabilities, v3.THRESHOLDS)


def predict(train_rows: Sequence[Row], rows: Sequence[Row]) -> list[str]:
    """Fit on supplied training rows and return predictions in input order."""
    train_candidates = _prepare(train_rows)
    candidates = _prepare(rows)
    _, probabilities = _fit_fold(train_rows, rows, train_candidates, candidates)
    return _predictions(rows, candidates, probabilities)


def _score(label: str, rows: Sequence[Row], predictions: Sequence[str]) -> dict[str, float]:
    result = solution.score(rows, predictions)
    print(f"{label}: " + " ".join(f"{vertical}={result[vertical]:.6f}"
                                for vertical in solution.VERTICALS)
          + f" macro={result['macro']:.6f}")
    return result


def evaluate(rows: Sequence[Row]) -> dict[str, dict[str, float]]:
    """Recompute grouped OOF predictions for V4 and V5 from training rows only."""
    folds = solution.fold_ids(rows)
    if len(folds) != len(rows):
        raise ValueError("solution.fold_ids returned an unexpected number of folds")
    candidates = _prepare(rows)
    v4_oof: list[list[float] | None] = [None] * len(rows)
    v5_oof: list[list[float] | None] = [None] * len(rows)
    for fold in sorted(set(folds)):
        train_idx = [i for i, assigned in enumerate(folds) if assigned != fold]
        held_idx = [i for i, assigned in enumerate(folds) if assigned == fold]
        held_rows = [rows[i] for i in held_idx]
        v4_probs, v5_probs = _fit_fold(
            [rows[i] for i in train_idx], held_rows,
            [candidates[i] for i in train_idx], [candidates[i] for i in held_idx])
        for index, group in zip(held_idx, v4_probs):
            v4_oof[index] = group
        for index, group in zip(held_idx, v5_probs):
            v5_oof[index] = group

    result: dict[str, dict[str, float]] = {}
    for name, probabilities in (("v4", v4_oof), ("v5", v5_oof)):
        if any(group is None for group in probabilities):
            raise ValueError(f"Incomplete OOF probabilities for {name}")
        normalized = [group for group in probabilities if group is not None]
        normalized = _check_alignment(rows, candidates, normalized, f"OOF {name}")
        predictions = _predictions(rows, candidates, normalized)
        result[name] = _score(f"{name} pooled", rows, predictions)
        for fold in sorted(set(folds)):
            indexes = [i for i, assigned in enumerate(folds) if assigned == fold]
            _score(f"{name} fold {fold + 1}", [rows[i] for i in indexes],
                   [predictions[i] for i in indexes])
    return result


def validate(train_rows: Sequence[Row], val_rows: Sequence[Row]
             ) -> dict[str, dict[str, dict[str, float]]]:
    """Fit once and score full validation plus rows without ID/payload overlap."""
    train_candidates = _prepare(train_rows)
    val_candidates = _prepare(val_rows)
    v4_probs, v5_probs = _fit_fold(train_rows, val_rows, train_candidates, val_candidates)
    predictions = {
        "v4": _predictions(val_rows, val_candidates, v4_probs),
        "v5": _predictions(val_rows, val_candidates, v5_probs),
    }
    result: dict[str, dict[str, dict[str, float]]] = {name: {} for name in predictions}
    for name, values in predictions.items():
        result[name]["full"] = _score(f"{name} full val", val_rows, values)

    train_ids = {row["chat_id"] for row in train_rows}
    train_payloads = {solution._normalized_payload(row) for row in train_rows}
    clean_indices = [i for i, row in enumerate(val_rows)
                     if row["chat_id"] not in train_ids
                     and solution._normalized_payload(row) not in train_payloads]
    clean_rows = [val_rows[i] for i in clean_indices]
    print(f"val_overlap_excluded={len(val_rows) - len(clean_rows)} clean_rows={len(clean_rows)}")
    for name, values in predictions.items():
        result[name]["excluding_overlap"] = _score(
            f"{name} val excluding normalized-payload/ID overlaps", clean_rows,
            [values[i] for i in clean_indices])
    return result


def _evaluate(train_path: Path) -> None:
    started = time.perf_counter()
    evaluate(solution.read_rows(train_path))
    print(f"runtime_seconds={time.perf_counter() - started:.3f}")


def _validate(train_path: Path, val_path: Path) -> None:
    started = time.perf_counter()
    validate(solution.read_rows(train_path), solution.read_rows(val_path))
    print(f"runtime_seconds={time.perf_counter() - started:.3f}")


def _predict(train_path: Path, test_path: Path, output: Path) -> None:
    selector._validate_output(output, train_path, test_path)
    train_rows = solution.read_rows(train_path)
    rows = solution.read_rows(test_path)
    predictions = predict(train_rows, rows)
    selector._validate_output(output, train_path, test_path)
    solution.write_answer(output, rows, predictions)
    print(f"Wrote {len(predictions)} predictions using v5")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[2]
    evaluate_parser = commands.add_parser("evaluate", help="grouped OOF comparison using train.csv only")
    evaluate_parser.add_argument("--train", type=Path, default=root / "train.csv")
    validate_parser = commands.add_parser("validate", help="fit train.csv and assess val.csv")
    validate_parser.add_argument("--train", type=Path, default=root / "train.csv")
    validate_parser.add_argument("--val", type=Path, default=root / "val.csv")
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
