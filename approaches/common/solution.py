"""Baseline solution and evaluation utilities for the Avito price task."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

VERTICALS = ("Goods", "Realty", "Transport", "Services")
FOLD_COUNT = 5


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, "error: invalid command arguments\n")


def _safe_error_line(exc: Exception) -> int | None:
    match = re.search(r"\bat CSV line (\d+)\b", str(exc))
    return int(match.group(1)) if match else None


def _validate_row(row: dict[str, str], line: int | None = None) -> None:
    where = f" at CSV line {line}" if line is not None else ""
    for field in ("chat_id", "vertical", "payload"):
        if field not in row:
            raise ValueError(f"Missing {field!r}{where}")
    if not isinstance(row["chat_id"], str) or not row["chat_id"]:
        raise ValueError(f"chat_id must be a non-empty string{where}")
    if row["vertical"] not in VERTICALS:
        raise ValueError(f"Unknown vertical{where}")
    try:
        messages = json.loads(row["payload"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid payload JSON{where}") from exc
    if not isinstance(messages, list):
        raise ValueError(f"payload must be a JSON list{where}")
    for message in messages:
        if (not isinstance(message, dict) or not isinstance(message.get("text"), str)
                or not isinstance(message.get("side"), bool)):
            raise ValueError(f"Each payload message needs string text and boolean side{where}")


def read_rows(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Read and validate task CSV rows without coercing identifiers to numbers."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if not {"chat_id", "vertical", "payload"} <= fields:
            raise ValueError("CSV must contain chat_id, vertical, and payload columns")
        rows: list[dict[str, str]] = []
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row at line {line}")
            _validate_row(row, line)
            rows.append(row)
        return rows


def _normalized_payload(row: dict[str, str]) -> tuple[tuple[bool, str], ...]:
    messages = json.loads(row["payload"])
    return tuple((message["side"], " ".join(
        unicodedata.normalize("NFKC", message["text"]).casefold().split()
    )) for message in messages)


def fold_ids(rows: Sequence[dict[str, str]]) -> list[int]:
    """Return deterministic, balanced folds, keeping ID/payload-connected rows together."""
    size = len(rows)
    parent = list(range(size))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    seen_ids: dict[str, int] = {}
    seen_payloads: dict[tuple[tuple[bool, str], ...], int] = {}
    for i, row in enumerate(rows):
        _validate_row(row)
        if row["chat_id"] in seen_ids:
            union(i, seen_ids[row["chat_id"]])
        else:
            seen_ids[row["chat_id"]] = i
        payload = _normalized_payload(row)
        if payload in seen_payloads:
            union(i, seen_payloads[payload])
        else:
            seen_payloads[payload] = i

    components: dict[int, list[int]] = {}
    for i in range(size):
        components.setdefault(find(i), []).append(i)

    strata = [(vertical, positive) for vertical in VERTICALS for positive in (False, True)]
    stratum_index = {key: i for i, key in enumerate(strata)}
    component_data = []
    totals = [0] * len(strata)
    for members in components.values():
        counts = [0] * len(strata)
        for i in members:
            if "target" not in rows[i] or rows[i]["target"] == "":
                raise ValueError("fold_ids requires non-empty target values in every row")
            counts[stratum_index[(rows[i]["vertical"], rows[i]["target"] != "NONE")]] += 1
        for j, count in enumerate(counts):
            totals[j] += count
        signature = tuple(sorted((rows[i]["chat_id"], _normalized_payload(rows[i])) for i in members))
        digest = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()
        component_data.append((members, counts, digest))

    # Largest components first, with stable content-based ties. Greedy placement minimizes
    # normalized stratum imbalance and then total fold-size imbalance.
    component_data.sort(key=lambda item: (-len(item[0]), item[2]))
    fold_counts = [[0] * len(strata) for _ in range(FOLD_COUNT)]
    fold_sizes = [0] * FOLD_COUNT
    assignments = [-1] * size
    for members, counts, _ in component_data:
        best_fold = min(range(FOLD_COUNT), key=lambda fold: (
            sum(((fold_counts[f][j] + (counts[j] if f == fold else 0)
                  - totals[j] / FOLD_COUNT) / max(totals[j] / FOLD_COUNT, 1)) ** 2
                for f in range(FOLD_COUNT) for j in range(len(strata)))
            + sum(((fold_sizes[f] + (len(members) if f == fold else 0)
                    - size / FOLD_COUNT) / max(size / FOLD_COUNT, 1)) ** 2
                  for f in range(FOLD_COUNT)),
            fold_sizes[fold], fold,
        ))
        for j, count in enumerate(counts):
            fold_counts[best_fold][j] += count
        fold_sizes[best_fold] += len(members)
        for i in members:
            assignments[i] = best_fold
    return assignments


def score(rows: Sequence[dict[str, str]], predictions: Sequence[str]) -> dict[str, float]:
    """Exact-text F1 by vertical and the unweighted macro-F1."""
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must have equal lengths")
    counts = {vertical: [0, 0, 0] for vertical in VERTICALS}  # predicted, true, correct
    for row, prediction in zip(rows, predictions):
        if "target" not in row or not row["target"]:
            raise ValueError("Every row must have a non-empty target")
        if not isinstance(prediction, str) or not prediction:
            raise ValueError("Every prediction must be a non-empty string")
        vertical = row["vertical"]
        if vertical not in counts:
            raise ValueError("Unknown vertical")
        target = row["target"]
        if prediction != "NONE":
            counts[vertical][0] += 1
        if target != "NONE":
            counts[vertical][1] += 1
        if prediction != "NONE" and target != "NONE" and prediction == target:
            counts[vertical][2] += 1
    result = {}
    for vertical, (predicted, true, correct) in counts.items():
        result[vertical] = 2.0 * correct / (predicted + true) if predicted + true else 0.0
    result["macro"] = sum(result[v] for v in VERTICALS) / len(VERTICALS)
    return result


def evaluate(rows: Sequence[dict[str, str]], predictions: Sequence[str]) -> dict[str, Any]:
    """Shared exact-match metrics and diagnostics for any prediction source."""
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must have equal lengths")
    diagnostics = {v: Counter(fp=0, fn=0, wrong_span=0) for v in VERTICALS}
    for row, prediction in zip(rows, predictions):
        target = row["target"]
        counts = diagnostics[row["vertical"]]
        if target == "NONE" and prediction != "NONE":
            counts["fp"] += 1
        elif target != "NONE" and prediction == "NONE":
            counts["fn"] += 1
        elif target != "NONE" and prediction != target:
            counts["wrong_span"] += 1
    return {"scores": score(rows, predictions), "counts": {
        v: dict(diagnostics[v]) for v in VERTICALS
    }}


def write_answer(path: str | os.PathLike[str], rows: Sequence[dict[str, str]],
                 predictions: Sequence[str]) -> None:
    """Write the required answer CSV, then read it back and verify its exact contents."""
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must have equal lengths")
    ids = [row.get("chat_id") for row in rows]
    if any(not isinstance(chat_id, str) or not chat_id for chat_id in ids):
        raise ValueError("chat_id values must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chat_id values cannot be written to answer.csv")
    if any(not isinstance(value, str) or not value.strip() for value in predictions):
        raise ValueError("target predictions must be non-blank strings")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="",
                                         dir=destination.parent, delete=False) as handle:
            temporary = handle.name
            writer = csv.writer(handle)
            writer.writerow(("chat_id", "target_price"))
            writer.writerows(zip(ids, predictions))
        with open(temporary, "r", encoding="utf-8", newline="") as handle:
            actual = list(csv.reader(handle))
        expected = [["chat_id", "target_price"], *([chat_id, prediction]
                   for chat_id, prediction in zip(ids, predictions))]
        if actual != expected:
            raise OSError("answer CSV verification failed")
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _prices():
    try:
        from approaches.v1 import prices  # supplied by the task runtime
    except ImportError as exc:
        raise RuntimeError("The task runtime module 'prices' is unavailable") from exc
    return prices


def _messages(row: dict[str, str]) -> list[dict[str, Any]]:
    return json.loads(row["payload"])


def _predict_one(prices: Any, row: dict[str, str]) -> tuple[str, set[str]]:
    messages = _messages(row)
    baseline = prices.baseline(messages, row["vertical"])
    candidates = prices.candidates(messages, row["vertical"])
    return baseline, {candidate.text for candidate in candidates}


def _evaluate_cli(path: Path) -> None:
    rows = read_rows(path)
    folds = fold_ids(rows)
    prices = _prices()
    all_predictions = [""] * len(rows)
    candidate_hits = Counter()
    candidate_totals = Counter()
    started = time.perf_counter()
    for fold in range(FOLD_COUNT):
        indexes = [i for i, value in enumerate(folds) if value == fold]
        predictions = []
        for i in indexes:
            prediction, candidates = _predict_one(prices, rows[i])
            all_predictions[i] = prediction
            predictions.append(prediction)
            if rows[i]["target"] != "NONE":
                candidate_totals[rows[i]["vertical"]] += 1
                candidate_hits[rows[i]["vertical"]] += rows[i]["target"] in candidates
        result = evaluate([rows[i] for i in indexes], predictions)
        print(f"fold {fold + 1}: " + " ".join(
            f"{v}={result['scores'][v]:.6f}" for v in VERTICALS
        ) + f" macro={result['scores']['macro']:.6f}")
    result = evaluate(rows, all_predictions)
    print("pooled: " + " ".join(f"{v}={result['scores'][v]:.6f}" for v in VERTICALS)
          + f" macro={result['scores']['macro']:.6f}")
    for vertical in VERTICALS:
        counts = result["counts"][vertical]
        recall = candidate_hits[vertical] / candidate_totals[vertical] if candidate_totals[vertical] else 0.0
        print(f"{vertical}: candidate_exact_recall={recall:.6f} "
              f"FP={counts['fp']} FN={counts['fn']} wrong_span={counts['wrong_span']}")
    print(f"runtime_seconds={time.perf_counter() - started:.3f}")


def _predict_cli(source: Path, destination: Path) -> None:
    reserved_names = {"train.csv", "val.csv", "test.csv"}
    if destination.name.casefold() in reserved_names:
        raise ValueError("output filename cannot be train.csv, val.csv, or test.csv")
    source_path = source.resolve()
    destination_path = destination.resolve()
    if os.path.normcase(os.fspath(source_path)) == os.path.normcase(os.fspath(destination_path)):
        raise ValueError("input and output paths must be different")
    if source.exists() and destination.exists() and os.path.samefile(source, destination):
        raise ValueError("input and output refer to the same file")
    rows = read_rows(source)
    prices = _prices()
    predictions = [_predict_one(prices, row)[0] for row in rows]
    write_answer(destination, rows, predictions)
    print("Prediction file written successfully.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _SafeArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = subparsers.add_parser("evaluate", help="5-fold evaluation on train.csv only")
    evaluate_parser.add_argument("--train", type=Path, default=Path(__file__).resolve().parents[2] / "train.csv")
    predict_parser = subparsers.add_parser("predict", help="write predictions for a CSV")
    predict_parser.add_argument("input", type=Path)
    predict_parser.add_argument("output", type=Path, nargs="?", default=Path("answer.csv"))
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.train.name != "train.csv":
            parser.error("evaluate only accepts a file named train.csv")
        _evaluate_cli(args.train)
    else:
        _predict_cli(args.input, args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        line = _safe_error_line(exc)
        suffix = f" (CSV line {line})" if line is not None else ""
        print(f"error: operation failed{suffix}", file=sys.stderr)
        raise SystemExit(2)
