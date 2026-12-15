"""V9 grouped training evaluation and explicit validation; no prediction CLI."""
from __future__ import annotations

import argparse
import ast
import ctypes
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import solution
import v4

METHODS = ("listwise", "aux", "interaction")
ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "generated" / "v9"


def _digest(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _probabilities(group: Sequence, probs: Sequence) -> list[float]:
    if len(group) != len(probs):
        raise ValueError("candidate/probability alignment mismatch")
    try:
        values = [float(p) for p in probs]
        if any(not math.isfinite(p) or p < 0 for p in values):
            raise ValueError("invalid probability")
        if math.fsum(values) > 1.0 + 1e-5:
            raise ValueError("candidate probability mass exceeds one")
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid probability") from exc
    return values


def predict_text(vertical: str, group: Sequence, probs: Sequence[float]) -> str:
    """Sum probability by exact candidate text; abstain at the fixed threshold."""
    if vertical not in solution.VERTICALS:
        raise ValueError("unknown vertical")
    values = _probabilities(group, probs)
    totals: dict[str, list[float]] = {}
    for candidate, value in zip(group, values):
        if not isinstance(candidate.text, str) or not candidate.text:
            raise ValueError("invalid candidate text")
        totals.setdefault(candidate.text, []).append(value)
    if not totals:
        return "NONE"
    text = max(totals, key=lambda item: math.fsum(totals[item]))
    threshold = 0.33 if vertical == "Services" else 0.40
    return text if math.fsum(totals[text]) > threshold else "NONE"


def _checked(groups: Sequence[Sequence], raw: Sequence) -> list[list[float]]:
    if len(groups) != len(raw):
        raise ValueError("row/probability alignment mismatch")
    return [_probabilities(group, probs) for group, probs in zip(groups, raw)]


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint() -> str:
    """Hash the transitive local Python import closure, including function-local imports."""
    pending = ["v9", "v9_model", "solution", "v4"]
    seen: dict[str, str | None] = {}
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = ROOT / (name + ".py")
        if not path.is_file():
            seen[name] = None
            continue
        source = path.read_bytes()
        seen[name] = hashlib.sha256(source).hexdigest()
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            for imported in names:
                if (ROOT / (imported + ".py")).is_file():
                    pending.append(imported)
    return _digest(seen)


def _gpu_identity() -> dict:
    """Capture the CUDA execution environment without launching a model or subprocess."""
    try:
        import neural
        torch = neural._runtime()
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            raise RuntimeError("CUDA device is required for cached evaluation")
        devices = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            details = {}
            for name in ("name", "major", "minor", "total_memory", "multi_processor_count",
                         "uuid", "L2_cache_size", "is_multi_gpu_board", "is_integrated",
                         "pci_bus_id"):
                value = getattr(properties, name, None)
                if value is not None:
                    details[name] = value if isinstance(value, (str, int, float, bool)) else str(value)
            devices.append({"index": index, "name": torch.cuda.get_device_name(index),
                            "capability": list(torch.cuda.get_device_capability(index)),
                            "properties": details, "properties_repr": repr(properties)})
        current = torch.cuda.current_device()
        if not 0 <= current < len(devices):
            raise RuntimeError("invalid current CUDA device")
        cudnn = torch.backends.cudnn.version()
        cuda = torch.version.cuda
        if cuda is None or cudnn is None:
            raise RuntimeError("CUDA and cuDNN runtime versions are required")
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError("CUDA identity unavailable for cached evaluation") from exc

    # Driver API is optional: some runtimes do not expose the library/symbol.
    driver = None
    try:
        library = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        library.cuInit.argtypes = [ctypes.c_uint]
        library.cuInit.restype = ctypes.c_int
        library.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        library.cuDriverGetVersion.restype = ctypes.c_int
        version = ctypes.c_int()
        if library.cuInit(0) == 0 and library.cuDriverGetVersion(ctypes.byref(version)) == 0:
            driver = version.value
    except (OSError, AttributeError):
        pass
    return {"torch": str(torch.__version__), "cuda_runtime": str(cuda), "cudnn": cudnn,
            "driver_api_version": driver, "current_device": current, "devices": devices,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def _environment_fingerprint() -> str:
    # Hash actual local encoder bytes, including missing/extra assets, not only pins.
    gpu = _gpu_identity()
    directory = ROOT / "generated" / "v5_encoder"
    assets = []
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                assets.append((path.relative_to(directory).as_posix(), _file_hash(path)))
    versions = sorted((dist.metadata.get("Name", ""), dist.version)
                      for dist in importlib.metadata.distributions())
    return _digest({"assets_present": directory.is_dir(), "assets": assets,
                    "python": sys.version, "platform": platform.platform(),
                    "packages": versions, "gpu": gpu})


def _candidate_identity(groups: Sequence[Sequence]) -> str:
    # The shared extractor produces frozen Candidate dataclasses, including offsets,
    # value, confidence and reasons; retain order and repeated occurrences.
    return _digest([[dataclasses.asdict(candidate) for candidate in group] for group in groups])


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _load_cache(path: Path, fingerprint: str, groups: Sequence[Sequence]) -> list[list[float]] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(payload, dict) or payload.get("version") != 1
                or payload.get("fingerprint") != fingerprint
                or not isinstance(payload.get("probabilities"), list)
                or payload.get("checksum") != _digest(payload["probabilities"])):
            return None
        raw = payload["probabilities"]
        if any(not isinstance(group, list) or any(type(p) not in (int, float) for p in group)
               for group in raw):
            return None
        return _checked(groups, raw)
    except (OSError, UnicodeError, ValueError, TypeError, OverflowError):
        return None


def _fit(train_rows, rows, train_groups, groups, method: str, seed: int):
    if method not in METHODS:
        raise ValueError("unknown method")
    _check_seed(seed)
    if len(train_rows) != len(train_groups) or len(rows) != len(groups):
        raise ValueError("rows/candidates alignment mismatch")
    import v9_model
    training = [{key: row[key] for key in ("payload", "vertical", "target")}
                for row in train_rows]
    held = [{key: row[key] for key in ("payload", "vertical")} for row in rows]
    return _checked(groups, v9_model.fit_predict(training, held, train_groups, groups,
                                               method=method, seed=seed))


def _require_labels(rows: Sequence[dict]) -> None:
    if not rows or any(not isinstance(row.get("target"), str) or not row["target"] for row in rows):
        raise ValueError("nonempty labeled rows required")


def _check_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def evaluate(rows: Sequence[dict], methods: Sequence[str] = METHODS, *, seed: int = 42,
             cache_dir: str | os.PathLike | None = DEFAULT_CACHE) -> dict:
    """Return aligned grouped OOF predictions and pooled/per-fold diagnostics."""
    rows, methods = list(rows), tuple(methods)
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError("unknown or empty methods")
    _check_seed(seed)
    _require_labels(rows)
    folds = list(solution.fold_ids(rows))
    if (len(folds) != len(rows) or any(type(f) is not int for f in folds)
            or set(folds) != set(range(solution.FOLD_COUNT))):
        raise ValueError("invalid grouped folds")
    groups = v4._prepare(rows)
    if len(groups) != len(rows):
        raise ValueError("candidate groups not aligned")
    data_hash = _digest(rows)
    candidate_hash = _candidate_identity(groups)
    source_hash = _source_fingerprint() if cache_dir is not None else None
    environment_hash = _environment_fingerprint() if cache_dir is not None else None
    output = {}
    for method in methods:
        predictions = [None] * len(rows)
        fold_results = []
        for fold in sorted(set(folds)):
            held_idx = [i for i, f in enumerate(folds) if f == fold]
            train_idx = [i for i, f in enumerate(folds) if f != fold]
            held_groups = [groups[i] for i in held_idx]
            fingerprint = _digest({"data": data_hash, "candidates": candidate_hash,
                                   "folds": folds, "held": held_idx, "method": method,
                                   "seed": seed, "source": source_hash,
                                   "environment": environment_hash})
            path = Path(cache_dir) / f"{method}_seed_{seed}_fold_{fold}.json" if cache_dir is not None else None
            probs = _load_cache(path, fingerprint, held_groups) if path else None
            if probs is None:
                probs = _fit([rows[i] for i in train_idx], [rows[i] for i in held_idx],
                             [groups[i] for i in train_idx], held_groups, method, seed)
                if path:
                    _atomic_json(path, {"version": 1, "fingerprint": fingerprint,
                                        "checksum": _digest(probs), "probabilities": probs})
            values = [predict_text(rows[i]["vertical"], group, p)
                      for i, group, p in zip(held_idx, held_groups, probs)]
            for i, value in zip(held_idx, values):
                predictions[i] = value
            fold_results.append({"fold": fold, **solution.evaluate([rows[i] for i in held_idx], values)})
        output[method] = {"predictions": predictions, "fold_ids": folds[:],
                          "aggregate": solution.evaluate(rows, predictions), "folds": fold_results}
    return output


def _report(label: str, result: dict) -> None:
    scores = result["scores"]
    print(f"{label}: " + " ".join(f"{v}={scores[v]:.6f}" for v in solution.VERTICALS)
          + f" macro={scores['macro']:.6f}")
    for vertical in solution.VERTICALS:
        counts = result["counts"][vertical]
        print(f"  {vertical}: FP={counts['fp']} FN={counts['fn']} wrong={counts['wrong_span']}")


def _validate(train: Sequence[dict], val: Sequence[dict], method: str, seed: int) -> dict:
    _require_labels(train)
    _require_labels(val)
    train_groups, groups = v4._prepare(train), v4._prepare(val)
    probs = _fit(train, val, train_groups, groups, method, seed)
    predictions = [predict_text(row["vertical"], group, p) for row, group, p in zip(val, groups, probs)]
    ids = {row["chat_id"] for row in train}
    payloads = {solution._normalized_payload(row) for row in train}
    clean = [i for i, row in enumerate(val) if row["chat_id"] not in ids
             and solution._normalized_payload(row) not in payloads]
    return {"full": solution.evaluate(val, predictions),
            "clean": solution.evaluate([val[i] for i in clean], [predictions[i] for i in clean]),
            "clean_count": len(clean), "excluded_count": len(val) - len(clean)}


def _cli_cache(value: Path) -> Path:
    base = DEFAULT_CACHE.absolute()
    candidate = Path(os.path.abspath(value))
    try:
        parts = candidate.relative_to(base).parts
    except ValueError as exc:
        raise ValueError("CLI cache must be under generated/v9") from exc
    current = ROOT
    for part in ("generated", "v9", *parts):
        current = current / part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            raise ValueError("invalid CLI cache path")
    return candidate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    oof = commands.add_parser("evaluate", help="grouped OOF on train only")
    oof.add_argument("--train", type=Path, default=ROOT / "train.csv")
    oof.add_argument("--method", choices=METHODS, action="append")
    oof.add_argument("--seed", type=int, default=42)
    oof.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    val = commands.add_parser("validate", help="fit train and score full/clean val")
    val.add_argument("--train", type=Path, default=ROOT / "train.csv")
    val.add_argument("--val", type=Path, default=ROOT / "val.csv")
    val.add_argument("--method", choices=METHODS, required=True)
    val.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.train.name != "train.csv":
        parser.error("--train must name train.csv")
    if args.command == "evaluate":
        results = evaluate(solution.read_rows(args.train), args.method or METHODS,
                           seed=args.seed, cache_dir=_cli_cache(args.cache_dir))
        for method, result in results.items():
            for fold in result["folds"]:
                _report(f"{method} fold {fold['fold'] + 1}", fold)
            _report(f"{method} pooled", result["aggregate"])
    else:
        if args.val.name != "val.csv":
            parser.error("--val must name val.csv")
        result = _validate(solution.read_rows(args.train), solution.read_rows(args.val),
                           args.method, args.seed)
        _report(f"{args.method} full val", result["full"])
        print(f"clean_rows={result['clean_count']} overlap_excluded={result['excluded_count']}")
        _report(f"{args.method} clean val", result["clean"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError):
        print("error: operation failed; check inputs and local dependencies", file=sys.stderr)
        raise SystemExit(2)
