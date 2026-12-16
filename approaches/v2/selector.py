"""V2: sparse CPU candidate classifier; one fixed model and threshold, no tuning.

Only prices.candidates supplies spans. Numeric scaling is fixed, not learned.
cross_validate(rows, solution.fold_ids(rows)) returns pooled OOF strings in input
order; predict(train_rows, rows) refits the vocabulary and model on all training
rows. No model, examples, or predictions are persisted by evaluate.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from approaches.v1 import prices
from approaches.common import solution


THRESHOLD = 0.40  # Declared before the first evaluation; never selected by CV.
SEED = 42
Row = dict[str, str]
Features = dict[str, float | str]
Prepared = list[tuple[list[prices.Candidate], list[Features]]]
Model = tuple[DictVectorizer | None, LogisticRegression | float]


def _unit(value: float, cap: float) -> float:
    return max(0.0, min(value / cap, 1.0))


def _log(value: float, cap: float) -> float:
    return _unit(math.log1p(max(value, 0.0)), math.log1p(cap))


def _normalize(text: str) -> str:
    text = re.sub(r"<[^>]*>|\[[^\]]*\]|https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+(?:[.,]\d+)*", "#", text.casefold())
    return " ".join(text.split())


def _words(features: Features, prefix: str, text: str) -> None:
    tokens = re.findall(r"[а-яёa-z]+|#", _normalize(text))
    for token in tokens:
        features[f"{prefix}:w:{token}"] = 1.0
    for first, second in zip(tokens, tokens[1:]):
        features[f"{prefix}:ww:{first} {second}"] = 1.0


def _features(messages: list[dict], vertical: str,
              candidates: list[prices.Candidate], candidate: prices.Candidate, *,
              v7: bool = False) -> Features:
    """Use payload, vertical and unchanged candidate metadata, never row labels/IDs."""
    text = messages[candidate.index]["text"]
    left = text[max(0, candidate.start - 100):candidate.start]
    right = text[candidate.end:candidate.end + 100]
    maximum = max(c.value for c in candidates)
    offers = [c for c in candidates if "offer" in c.reasons or "budget" in c.reasons]
    offer_maximum = max((c.value for c in offers), default=maximum)
    same_message = [c for c in candidates if c.index == candidate.index]
    last = candidate == candidates[-1]
    if v7:
        final = max(candidates, key=lambda c: (c.index, c.end, c.start))
        last = (candidate.index == final.index and candidate.start < final.end
                and candidate.end > final.start)
    numbers: dict[str, float] = {
        "confidence": candidate.confidence,
        "log_value": _log(candidate.value, 1e9),
        "message_position": candidate.index / max(len(messages) - 1, 1),
        "span_position": candidate.start / max(len(text), 1),
        "span_end": candidate.end / max(len(text), 1),
        "span_length": _unit(len(candidate.text), 40),
        "message_length": _log(len(text), 2000),
        "message_count": _log(len(messages), 100),
        "candidate_count": _log(len(candidates), 30),
        "same_message_count": _log(len(same_message), 10),
        "relative_max": candidate.value / maximum,
        "relative_offer_max": _unit(candidate.value, offer_maximum),
        "higher_fraction": sum(c.value > candidate.value for c in candidates) / len(candidates),
        "higher_offer_fraction": sum(c.value > candidate.value for c in offers) / max(len(offers), 1),
        "higher_here_fraction": sum(c.value > candidate.value for c in same_message) / len(same_message),
        "same_text_fraction": sum(c.text == candidate.text for c in candidates) / len(candidates),
        "is_maximum": float(candidate.value == maximum),
        "is_offer_maximum": float(candidate.value == offer_maximum),
        "highest_confidence": float(candidate.confidence == max(c.confidence for c in candidates)),
        "last_candidate": float(last),
        "question_after": float("?" in right[:30]),
        "has_digits": float(any(char.isdigit() for char in candidate.text)),
    }
    features: Features = {"vertical": vertical, "shape": _normalize(candidate.text)}
    features.update(numbers)
    # Allow category-specific numeric effects without learning category averages.
    features.update({f"{vertical}:{key}": value for key, value in numbers.items()})
    for reason in candidate.reasons:
        features[f"reason:{reason}"] = 1.0
        features[f"{vertical}:reason:{reason}"] = 1.0
    for prefix, context in (("left", left), ("right", right)):
        _words(features, prefix, context)
        normalized = _normalize(context)
        near = normalized[-32:] if prefix == "left" else normalized[:32]
        for width in (3, 4, 5):
            for start in range(len(near) - width + 1):
                features[f"{prefix}:c{width}:{near[start:start + width]}"] = 1.0
    for offset in (-2, -1, 1, 2):
        index = candidate.index + offset
        if 0 <= index < len(messages):
            message = messages[index]
            role = "seller" if message["side"] else "buyer"
            context = message["text"][-160:] if offset < 0 else message["text"][:160]
            _words(features, f"near{offset}:{role}", context)
    return features


def _prepare(rows: Sequence[Row]) -> Prepared:
    result: Prepared = []
    for row in rows:
        messages = json.loads(row["payload"])
        candidates = prices.candidates(messages, row["vertical"])
        result.append((candidates, [
            _features(messages, row["vertical"], candidates, candidate)
            for candidate in candidates
        ]))
    return result


def _fit(rows: Sequence[Row], prepared: Prepared) -> Model:
    if any(not row.get("target") for row in rows):
        raise ValueError("Training rows require non-empty targets")
    labels = [int(candidate.text == row["target"])
              for row, (candidates, _) in zip(rows, prepared) for candidate in candidates]
    # Defined behavior for tiny synthetic folds with no examples or a single class.
    if len(set(labels)) < 2:
        return None, float(labels[0]) if labels else 0.0
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(
        features for _, feature_rows in prepared for features in feature_rows
    )
    classifier = LogisticRegression(solver="liblinear", random_state=SEED,
                                    C=1.0, max_iter=1000, tol=1e-4)
    # Native thread counts otherwise change an OOF decision on the tested stack.
    # Scope the numerical policy to this call; do not mutate process environment.
    with threadpool_limits(limits=1):
        classifier.fit(matrix, labels)
    return vectorizer, classifier


def _choose(candidates: list[prices.Candidate], probabilities: Iterable[float]) -> str:
    eligible = [(float(probability), candidate) for candidate, probability
                in zip(candidates, probabilities) if probability > THRESHOLD]
    if not eligible:
        return "NONE"
    # Probability first; numeric maximum and latest occurrence only break ties.
    return max(eligible, key=lambda pair: (
        pair[0], pair[1].value, pair[1].confidence, pair[1].index, pair[1].start
    ))[1].text


def _apply(model: Model, prepared: Prepared) -> list[str]:
    vectorizer, classifier = model
    count = sum(len(candidates) for candidates, _ in prepared)
    if not count:
        return ["NONE"] * len(prepared)
    if isinstance(classifier, (int, float)):
        probabilities = [classifier] * count
    else:
        assert vectorizer is not None
        matrix = vectorizer.transform(
            features for _, feature_rows in prepared for features in feature_rows
        )
        positive = list(classifier.classes_).index(1)
        with threadpool_limits(limits=1):
            probabilities = classifier.predict_proba(matrix)[:, positive]
    predictions = []
    start = 0
    for candidates, _ in prepared:
        end = start + len(candidates)
        predictions.append(_choose(candidates, probabilities[start:end]))
        start = end
    return predictions


def predict(train_rows: Sequence[Row], rows: Sequence[Row]) -> list[str]:
    """Refit on full train; inference rows need no target or identifier features."""
    return _apply(_fit(train_rows, _prepare(train_rows)), _prepare(rows))


def cross_validate(rows: Sequence[Row], folds: Sequence[int]) -> list[str]:
    """OOF predictions in original order; pass solution.fold_ids(rows) as folds.

    Only stateless feature extraction is shared. Each held-out fold gets a fresh
    DictVectorizer and classifier fitted exclusively on its training rows.
    """
    if len(rows) != len(folds):
        raise ValueError("One fold assignment is required for every row")
    if any(not isinstance(fold, int) or not 0 <= fold < solution.FOLD_COUNT for fold in folds):
        raise ValueError("Invalid fold assignment")
    prepared = _prepare(rows)
    predictions = ["NONE"] * len(rows)
    for fold in sorted(set(folds)):
        train = [i for i, assignment in enumerate(folds) if assignment != fold]
        held_out = [i for i, assignment in enumerate(folds) if assignment == fold]
        model = _fit([rows[i] for i in train], [prepared[i] for i in train])
        values = _apply(model, [prepared[i] for i in held_out])
        for index, value in zip(held_out, values):
            predictions[index] = value
    return predictions


def _report(label: str, rows: Sequence[Row], predictions: Sequence[str]) -> None:
    result = solution.evaluate(rows, predictions)
    print(label + ": " + " ".join(
        f"{vertical}={result['scores'][vertical]:.6f}" for vertical in solution.VERTICALS
    ) + f" macro={result['scores']['macro']:.6f}")
    for vertical in solution.VERTICALS:
        counts = result["counts"][vertical]
        print(f"  {vertical}: FP={counts['fp']} FN={counts['fn']} "
              f"wrong_span={counts['wrong_span']}")


def _corrections(rows: Sequence[Row], predictions: Sequence[str], baseline: Sequence[str]) -> None:
    """Report only aggregate counts and structural facts, never chat text or IDs."""
    corrected = Counter()
    regressed = 0
    example = None
    for row, prediction, previous in zip(rows, predictions, baseline):
        target = row["target"]
        regressed += int(previous == target and prediction != target)
        if prediction != target or previous == target:
            continue
        kind = "fp" if target == "NONE" else "fn" if previous == "NONE" else "wrong_span"
        corrected[kind] += 1
        if example is None and target != "NONE":
            messages = json.loads(row["payload"])
            candidates = prices.candidates(messages, row["vertical"])
            selected = next(c for c in candidates if c.text == prediction)
            # A deliberately abstract, non-identifying example description.
            example = {
                "baseline_error": kind,
                "buyer_amount_count": len(candidates),
                "selected_is_numeric_maximum": selected.value == max(c.value for c in candidates),
                "selected_rule_reasons": list(selected.reasons),
                "v2_matches_target": True,
            }
    print("baseline_errors_corrected=" + json.dumps(dict(corrected), sort_keys=True))
    print(f"baseline_correct_regressed={regressed}")
    if example is not None:
        print("abstract_corrected_example=" + json.dumps(example, sort_keys=True))


def _validate_output(output: Path, train: Path, test: Path) -> None:
    """Reject dataset paths and existing aliases using paths/stat only, not reads.

    Protect the configured inputs plus train/test/val siblings in the project,
    working directory, and input directories. resolve handles symlink/directory
    aliases; samefile also detects hard links. Recheck immediately before writing.
    """
    names = {"train.csv", "test.csv", "val.csv"}
    destination = output.resolve()
    if output.name.casefold() in names or destination.name.casefold() in names:
        raise ValueError("Output must not replace a dataset CSV")
    protected = {train, test}
    for directory in (Path(__file__).resolve().parents[2], Path.cwd(), train.parent, test.parent):
        protected.update(directory / name for name in names)
    for source in protected:
        if destination == source.resolve():
            raise ValueError("Output aliases a dataset CSV")
        try:
            aliases = output.samefile(source)
        except FileNotFoundError:
            continue
        if aliases:
            raise ValueError("Output aliases a dataset CSV")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[2]
    evaluate_parser = subparsers.add_parser("evaluate", help="fixed 5-fold OOF on train.csv only")
    evaluate_parser.add_argument("--train", type=Path, default=root / "train.csv")
    predict_parser = subparsers.add_parser("predict", help="refit train.csv and write answer.csv")
    predict_parser.add_argument("--train", type=Path, default=root / "train.csv")
    predict_parser.add_argument("--test", type=Path, default=root / "test.csv")
    predict_parser.add_argument("--output", type=Path, default=root / "answer.csv")
    args = parser.parse_args(argv)
    if args.train.name != "train.csv":
        parser.error("training/evaluation only accepts a file named train.csv")
    if args.command == "predict":
        if args.test.name != "test.csv":
            parser.error("predict only accepts a file named test.csv")
        _validate_output(args.output, args.train, args.test)
    started = time.perf_counter()
    rows = solution.read_rows(args.train)
    if args.command == "evaluate":
        folds = solution.fold_ids(rows)
        predictions = cross_validate(rows, folds)
        for fold in range(solution.FOLD_COUNT):
            indexes = [i for i, assignment in enumerate(folds) if assignment == fold]
            _report(f"fold {fold + 1}", [rows[i] for i in indexes],
                    [predictions[i] for i in indexes])
        _report("pooled V2", rows, predictions)
        baseline = [prices.baseline(json.loads(row["payload"]), row["vertical"]) for row in rows]
        _report("pooled baseline", rows, baseline)
        _corrections(rows, predictions, baseline)
        print(f"rows={len(rows)} threshold={THRESHOLD:.2f} seed={SEED}")
    else:
        test_rows = solution.read_rows(args.test)
        predictions = predict(rows, test_rows)
        _validate_output(args.output, args.train, args.test)
        solution.write_answer(args.output, test_rows, predictions)
        print(f"Wrote {len(predictions)} predictions")
    print(f"runtime_seconds={time.perf_counter() - started:.3f}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        # Do not expose source rows or candidate text in error logs.
        print(f"error: {type(exc).__name__}; check inputs and local dependencies", file=sys.stderr)
        raise SystemExit(2)
