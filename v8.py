"""V8 extractive QA evaluation; this module never exposes a prediction CLI."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import solution

METHODS = ("qa", "joint")
THRESHOLDS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "generated" / "v8" / "qa_cache"
_NONE = "NONE"


def _finite_threshold(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("threshold must be finite")
    return value


def _messages(row: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(row, dict) or row.get("vertical") not in solution.VERTICALS:
        raise ValueError("invalid row vertical")
    payload = row.get("payload")
    try:
        messages = json.loads(payload) if isinstance(payload, str) else None
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid payload JSON") from exc
    if not isinstance(messages, list):
        raise ValueError("payload must be a JSON list")
    for message in messages:
        if (not isinstance(message, dict) or not isinstance(message.get("text"), str)
                or not isinstance(message.get("side"), bool)):
            raise ValueError("invalid payload message")
    return messages


def _checked_record(row: dict[str, Any], record: Any) -> tuple[int, int, int, float] | None:
    if record is None:
        return None
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    message_index, start, end, margin = record
    if any(not isinstance(x, int) or isinstance(x, bool) for x in (message_index, start, end)):
        return None
    if not isinstance(margin, (int, float)) or isinstance(margin, bool):
        return None
    margin = float(margin)
    if not math.isfinite(margin):
        return None
    messages = _messages(row)
    if not (0 <= message_index < len(messages)):
        return None
    message = messages[message_index]
    if message["side"] is not False or not (0 <= start < end <= len(message["text"])):
        return None
    return message_index, start, end, margin


def predict_text(row: dict[str, Any], record: Any, threshold: float = 0.0) -> str:
    """Return the exact buyer substring for a valid accepted span, otherwise NONE."""
    threshold = _finite_threshold(threshold)
    checked = _checked_record(row, record)
    if checked is None:
        return _NONE
    message_index, start, end, margin = checked
    if margin <= threshold:
        return _NONE
    return _messages(row)[message_index]["text"][start:end]


def _digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _rows_fingerprint(rows: Sequence[dict[str, Any]]) -> str:
    # Hash only: identifiers, labels and text never enter cache files.
    return _digest([[row.get("chat_id"), row.get("vertical"), row.get("payload"),
                     row.get("target")] for row in rows])


def _source_fingerprint() -> str:
    paths = (ROOT / name for name in ("solution.py", "v8.py", "v8_model.py", "v8_data.py",
                                      "neural.py", "prepare_encoder.py"))
    values = []
    for path in paths:
        if not path.is_file():
            values.append((path.name, None))
            continue
        values.append((path.name, hashlib.sha256(path.read_bytes()).hexdigest()))
    return _digest(values)


def _asset_fingerprint() -> str:
    import prepare_encoder
    prepare_encoder.check_directory(offline=True)
    entries = []
    for name, (size, digest) in sorted(prepare_encoder.FILES.items()):
        path = prepare_encoder.DESTINATION / name
        prepare_encoder.verify_file(path, size, digest)
        entries.append((name, size, digest))
    prepare_encoder.validate_assets()
    return _digest(entries)


def _dependency_versions() -> dict[str, str]:
    names = ("torch", "transformers", "tokenizers", "safetensors", "numpy")
    return {name: importlib.metadata.version(name) for name in names}


def _fingerprint(rows: Sequence[dict[str, Any]], folds: Sequence[int], fold: int, method: str,
                 asset_hash: str, versions: dict[str, str]) -> str:
    return _digest({"source": _source_fingerprint(), "data_order": _rows_fingerprint(rows),
                    "folds": list(folds), "fold": fold,
                    "held_indices": [i for i, value in enumerate(folds) if value == fold],
                    "method": method, "assets": asset_hash,
                    "dependencies": versions})


def _record_array(rows: Sequence[dict[str, Any]], records: Sequence[Any]) -> list[Any]:
    if len(rows) != len(records):
        raise ValueError("record count does not match rows")
    result = []
    for row, record in zip(rows, records):
        checked = _checked_record(row, record)
        if record is not None and checked is None:
            raise ValueError("model returned an invalid span record")
        result.append(None if checked is None else list(checked))
    return result


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as handle:
            temporary = handle.name
            json.dump(data, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _load_cache(path: Path, fingerprint: str, rows: Sequence[dict[str, Any]]) -> list[Any] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(obj, dict) or obj.get("version") != 1
                or obj.get("fingerprint") != fingerprint or not isinstance(obj.get("records"), list)
                or obj.get("integrity") != _digest(obj.get("records"))):
            return None
        records = obj["records"]
        checked = _record_array(rows, records)
        if checked != records:
            return None
        return checked
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, OverflowError):
        return None


def _save_cache(path: Path, fingerprint: str, rows: Sequence[dict[str, Any]],
                records: Sequence[Any]) -> list[Any]:
    array = _record_array(rows, records)
    _atomic_json(path, {"version": 1, "fingerprint": fingerprint,
                        "integrity": _digest(array), "records": array})
    return array


def _evaluate_folded(rows: Sequence[dict[str, Any]], methods: Sequence[str],
                     cache_dir: str | os.PathLike[str] | None = DEFAULT_CACHE,
                     progress=None) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to evaluate")
    if any(method not in METHODS for method in methods) or not methods:
        raise ValueError("methods must contain qa and/or joint")
    if any(not isinstance(row.get("target"), str) or not row["target"] for row in rows):
        raise ValueError("evaluation rows require non-empty targets")
    folds = solution.fold_ids(rows)
    if len(folds) != len(rows) or any(not isinstance(fold, int) or not 0 <= fold < 5 for fold in folds):
        raise ValueError("solution.fold_ids returned invalid grouped folds")
    fold_sizes = [sum(value == fold for value in folds) for fold in range(5)]
    if any(size == 0 for size in fold_sizes):
        raise ValueError("5-fold evaluation requires all five folds to be nonempty")
    cache = None if cache_dir is None else Path(cache_dir)
    asset_hash, versions = _asset_fingerprint(), _dependency_versions()
    import v8_model
    output: dict[str, Any] = {}
    for method in methods:
        all_records: list[Any] = [None] * len(rows)
        fold_results = []
        for fold in range(5):
            held_idx = [i for i, value in enumerate(folds) if value == fold]
            train_idx = [i for i, value in enumerate(folds) if value != fold]
            held_rows = [rows[i] for i in held_idx]
            train_rows = [rows[i] for i in train_idx]
            fingerprint = _fingerprint(rows, folds, fold, method, asset_hash, versions)
            cache_path = cache / f"{method}_fold_{fold}.json" if cache else None
            records = _load_cache(cache_path, fingerprint, held_rows) if cache_path else None
            if records is None:
                print(f"{method} fold {fold + 1}/5: fitting on {len(train_rows)} rows, "
                      f"scoring {len(held_rows)} rows", flush=True)
                # Enforce the model boundary here, not merely inside its implementation.
                model_train = [{key: row[key] for key in ("payload", "vertical", "target")}
                               for row in train_rows]
                model_held = [{key: row[key] for key in ("payload", "vertical")}
                              for row in held_rows]
                raw = v8_model.fit_predict(model_train, model_held,
                                           method=method, progress=progress)
                records = _save_cache(cache_path, fingerprint, held_rows, raw) if cache_path else _record_array(held_rows, raw)
            else:
                print(f"{method} fold {fold + 1}/5: loaded verified cache", flush=True)
            for index, record in zip(held_idx, records):
                all_records[index] = record
            preds = [predict_text(row, record) for row, record in zip(held_rows, records)]
            result = solution.evaluate(held_rows, preds)
            fold_results.append({"fold": fold, **result})
            print(f"{method} fold {fold + 1}/5: complete", flush=True)
        predictions = [predict_text(row, record) for row, record in zip(rows, all_records)]
        aggregate = solution.evaluate(rows, predictions)
        output[method] = {"folds": fold_results, "aggregate": aggregate,
                          "oof_records": all_records, "predictions": predictions,
                          "fold_ids": list(folds)}
    return output


def evaluate(rows: Sequence[dict[str, Any]], methods: Sequence[str] = METHODS,
             cache_dir: str | os.PathLike[str] | None = DEFAULT_CACHE) -> dict[str, Any]:
    """Return OOF predictions/records and fold/pooled metrics for requested methods."""
    return _evaluate_folded(rows, methods, cache_dir)


def _print_result(method: str, label: str, result: dict[str, Any]) -> None:
    score = result["scores"]
    print(f"{method} {label}: " + " ".join(f"{v}={score[v]:.6f}" for v in solution.VERTICALS)
          + f" macro={score['macro']:.6f}")
    for vertical in solution.VERTICALS:
        count = result["counts"][vertical]
        print(f"  {vertical}: FP={count['fp']} FN={count['fn']} wrong={count['wrong_span']}")


def _print_oof(method: str, result: dict[str, Any]) -> None:
    for fold in result["folds"]:
        _print_result(method, f"fold {fold['fold'] + 1}", fold)
    _print_result(method, "OOF aggregate", result["aggregate"])


def _compare_thresholds(rows: Sequence[dict[str, Any]], result: dict[str, Any]) -> None:
    print("threshold comparison: tuned OOF optimistic (global raw-margin threshold)")
    for threshold in THRESHOLDS:
        predictions = [predict_text(row, record, threshold)
                       for row, record in zip(rows, result["oof_records"])]
        metrics = solution.evaluate(rows, predictions)
        print(f"  threshold={threshold:g} macro={metrics['scores']['macro']:.6f}")


def _cli_cache_dir(value: str | os.PathLike[str]) -> Path:
    """Resolve a CLI cache path under generated/v8, refusing symlink components."""
    base = Path(os.path.abspath(ROOT / "generated" / "v8"))
    candidate = Path(os.path.abspath(value))
    try:
        parts = candidate.relative_to(base).parts
    except ValueError as exc:
        raise ValueError("CLI cache directory must be under generated/v8") from exc
    current = ROOT
    for name in ("generated", "v8", *parts):
        current = current / name
        if current.is_symlink():
            raise ValueError("CLI cache path cannot contain symlinks")
        if current.exists() and current != candidate and not current.is_dir():
            raise ValueError("CLI cache parent must be a directory")
    if candidate.exists() and not candidate.is_dir():
        raise ValueError("CLI cache path must be a directory")
    return candidate


def _validate_cli(train_path: Path, val_path: Path, method: str, threshold: float) -> None:
    train = solution.read_rows(train_path)
    val = solution.read_rows(val_path)
    if any(not isinstance(row.get("target"), str) or not row["target"] for row in train):
        raise ValueError("training rows require non-empty targets")
    if any(not isinstance(row.get("target"), str) or not row["target"] for row in val):
        raise ValueError("validation rows require non-empty targets")
    # Holdout rows are passed through unchanged, including rows later excluded from clean scoring.
    import v8_model
    model_train = [{key: row[key] for key in ("payload", "vertical", "target")} for row in train]
    model_val = [{key: row[key] for key in ("payload", "vertical")} for row in val]
    records = v8_model.fit_predict(model_train, model_val, method=method)
    records = _record_array(val, records)
    preds = [predict_text(row, record, threshold) for row, record in zip(val, records)]
    labeled = list(range(len(val)))
    full = solution.evaluate([val[i] for i in labeled], [preds[i] for i in labeled])
    print(f"validation rows={len(val)} labeled={len(labeled)} unlabeled={len(val) - len(labeled)}")
    _print_result(method, f"validation full threshold={threshold:g}", full)
    train_ids = {row["chat_id"] for row in train}
    train_payloads = {solution._normalized_payload(row) for row in train}
    labeled_set = set(labeled)
    clean_indices = [i for i, row in enumerate(val)
                     if i in labeled_set
                     if row["chat_id"] not in train_ids
                     and solution._normalized_payload(row) not in train_payloads]
    clean = solution.evaluate([val[i] for i in clean_indices], [preds[i] for i in clean_indices])
    print(f"clean labeled_rows={len(clean_indices)} overlap_excluded={len(labeled) - len(clean_indices)}")
    _print_result(method, f"validation clean threshold={threshold:g}", clean)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = sub.add_parser("evaluate", help="grouped 5-fold OOF evaluation on train only")
    evaluate_parser.add_argument("--train", type=Path, default=ROOT / "train.csv")
    evaluate_parser.add_argument("--method", choices=METHODS, action="append")
    evaluate_parser.add_argument("--compare-thresholds", action="store_true")
    evaluate_parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    validate_parser = sub.add_parser("validate", help="fit train and score validation, full and clean")
    validate_parser.add_argument("--train", type=Path, default=ROOT / "train.csv")
    validate_parser.add_argument("--val", type=Path, default=ROOT / "val.csv")
    validate_parser.add_argument("--method", choices=METHODS, required=True)
    validate_parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.train.name != "train.csv":
            parser.error("evaluate only accepts train.csv")
        rows = solution.read_rows(args.train)
        chosen = args.method or list(METHODS)
        results = _evaluate_folded(rows, chosen, _cli_cache_dir(args.cache_dir))
        for method, result in results.items():
            _print_oof(method, result)
            if args.compare_thresholds:
                _compare_thresholds(rows, result)
    else:
        if args.train.name != "train.csv" or args.val.name != "val.csv":
            parser.error("validate accepts only train.csv and val.csv")
        _validate_cli(args.train, args.val, args.method, _finite_threshold(args.threshold))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("error: operation failed", file=sys.stderr)
        raise SystemExit(2)
