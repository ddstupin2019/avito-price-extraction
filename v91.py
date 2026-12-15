"""Train-only grouped evaluation of V5 context variants."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import neural
import solution
import v4
import v5
import v9
import v91_context

METHODS = v91_context.METHODS
ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "generated" / "v91" / "cache"


def _source_fingerprint() -> str:
    """Hash the local import closure of both the baseline and context paths."""
    pending = ["v91", "v91_context", "neural", "v5", "v4", "solution"]
    seen = {}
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
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            pending.extend(name for name in names if (ROOT / (name + ".py")).is_file())
    return v9._digest(seen)


def _load_cache(path: Path, fingerprint: str, rows, groups):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload["probabilities"]
        if (payload.get("version") != 1 or payload.get("fingerprint") != fingerprint
                or not isinstance(raw, list) or payload.get("checksum") != v9._digest(raw)
                or any(not isinstance(group, list)
                       or any(type(value) not in (int, float) for value in group)
                       for group in raw)):
            return None
        return v5._check_alignment(rows, groups, raw, "cache")
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None


def _cached(cache_dir, name, fold, identity, rows, groups, fit, cache_only):
    fingerprint = v9._digest({**identity, "component": name, "fold": fold})
    path = Path(cache_dir) / f"{name}_fold_{fold}.json" if cache_dir is not None else None
    result = _load_cache(path, fingerprint, rows, groups) if path is not None else None
    if result is not None:
        print(f"fold {fold + 1} {name}: cache hit", file=sys.stderr, flush=True)
        return result
    if cache_only:
        raise RuntimeError(f"cache miss for fold {fold + 1} {name}; fitting disabled")
    print(f"fold {fold + 1} {name}: fitting", file=sys.stderr, flush=True)
    result = v5._check_alignment(rows, groups, fit(), name)
    if path is not None:
        v9._atomic_json(path, {"version": 1, "fingerprint": fingerprint,
                               "checksum": v9._digest(result), "probabilities": result})
    return result


def evaluate(rows, methods=METHODS, *, cache_dir=None, cache_only=False):
    """Evaluate every selected method on identical grouped, out-of-fold splits."""
    rows, methods = list(rows), tuple(methods)
    if not methods or len(set(methods)) != len(methods) or any(
            method not in (*METHODS, "control") for method in methods):
        raise ValueError("unknown, duplicate or empty methods")
    if cache_only and cache_dir is None:
        raise ValueError("cache_only requires a cache directory")
    v9._require_labels(rows)
    folds = list(solution.fold_ids(rows))
    if (len(folds) != len(rows) or any(type(fold) is not int for fold in folds)
            or set(folds) != set(range(solution.FOLD_COUNT))):
        raise ValueError("invalid grouped folds")
    groups = v5._prepare(rows)
    if len(groups) != len(rows):
        raise ValueError("candidate groups not aligned")
    identity = {}
    if cache_dir is not None:
        identity = {"data": v9._digest(rows), "candidates": v9._candidate_identity(groups),
                    "folds": folds, "source": _source_fingerprint(),
                    "environment": v9._environment_fingerprint(), "seed": neural.SEED}
    predictions = {method: [None] * len(rows) for method in methods}
    fold_results = {method: [] for method in methods}
    for fold in range(solution.FOLD_COUNT):
        held_idx = [i for i, assigned in enumerate(folds) if assigned == fold]
        train_idx = [i for i, assigned in enumerate(folds) if assigned != fold]
        train = [{key: rows[i][key] for key in ("payload", "vertical", "target")}
                 for i in train_idx]
        held = [{key: rows[i][key] for key in ("payload", "vertical")} for i in held_idx]
        train_groups = [groups[i] for i in train_idx]
        held_groups = [groups[i] for i in held_idx]
        fold_identity = {**identity, "held": held_idx, "train": train_idx}
        base = _cached(cache_dir, "v4", fold, fold_identity, held, held_groups,
                       lambda train=train, held=held, train_groups=train_groups,
                       held_groups=held_groups: v4._fit_fold(
                           train, held, train_groups, held_groups)[1],
                       cache_only)
        for method in methods:
            def fit(method=method, train=train, held=held, train_groups=train_groups,
                    held_groups=held_groups):
                if method == "control":
                    return v5._neural_fit_predict(train, held, train_groups, held_groups)
                return v91_context.fit_predict(train, held, train_groups, held_groups,
                                               method=method)

            extra = _cached(cache_dir, method, fold, fold_identity, held, held_groups,
                            fit, cache_only)
            blended = [[(left + right) / 2.0 for left, right in zip(a, b)]
                       for a, b in zip(base, extra)]
            values = v5._predictions(held, held_groups, blended)
            for index, value in zip(held_idx, values):
                predictions[method][index] = value
            fold_results[method].append({"fold": fold, **solution.evaluate(
                [rows[i] for i in held_idx], values)})
    return {method: {"predictions": predictions[method], "fold_ids": folds[:],
                     "aggregate": solution.evaluate(rows, predictions[method]),
                     "folds": fold_results[method]} for method in methods}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="grouped OOF on the fixed train.csv")
    evaluation.add_argument("--method", action="append", choices=(*METHODS, "control"))
    evaluation.add_argument("--cache-only", action="store_true")
    args = parser.parse_args(argv)
    results = evaluate(solution.read_rows(ROOT / "train.csv"), args.method or METHODS,
                       cache_dir=DEFAULT_CACHE, cache_only=args.cache_only)
    for method, result in results.items():
        for fold in result["folds"]:
            v9._report(f"{method} fold {fold['fold'] + 1}", fold)
        v9._report(f"{method} pooled", result["aggregate"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {type(exc).__name__}; check inputs and local dependencies", file=sys.stderr)
        raise SystemExit(2)
