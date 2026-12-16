"""V7 eval-only grouped experiment; no prediction command or model selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path

from approaches.common.paths import source_hashes, source_names
from approaches.v4 import focus
from approaches.v5 import neural
from approaches.common import solution
from approaches.v3 import v3
from approaches.v4 import v4
from approaches.v6 import v6_base
from approaches.v7 import v7_services

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "generated" / "v7"
METHODS = ("fixed", "context", "specialist", "positive", "hard")
COMPONENTS = ("v5", "chronology", "neural", "fixed", "context", "joint_v7", "services_v7")
WEIGHTS = {"logistic": .125, "boost": .125, "focus": .25, "neural": .5}
SOURCES = source_names(("v7.py", "v7_services.py", "v6_base.py", "v3.py", "v4.py", "selector.py",
           "focus.py", "neural.py", "boost.py", "prices.py", "spans.py", "solution.py",
           "v7_features.py", "prepare_encoder.py", "requirements.txt", "requirements-v5.txt",
           "requirements-boost.txt"))


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


def _source_fingerprint() -> dict:
    result = source_hashes(SOURCES, root=ROOT)
    environment = v6_base._environment()
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "threadpoolctl", "catboost", "torch",
                    "transformers", "safetensors", "tokenizers", "huggingface-hub", "regex"):
        versions[package] = distribution(package).version
    return {"sources": result, "environment": environment, "dependencies": versions,
            "blend": WEIGHTS, "thresholds": v3.THRESHOLDS, "neural_settings": neural.SETTINGS}


def _fingerprint(rows, groups, folds, environment) -> str:
    return _digest({"schema": 1, "environment": environment,
                    "rows": [_digest(row) for row in rows],
                    "groups": [_digest([asdict(c) for c in group]) for group in groups],
                    "folds": list(folds)})


def _atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing symlink cache output")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_json(value)); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate cache JSON key")
        result[key] = value
    return result


def _checked(values, rows, groups, label):
    if len(values) != len(rows) or len(groups) != len(rows):
        raise ValueError(f"{label}: row alignment mismatch")
    result = []
    for i, (pred, group) in enumerate(zip(values, groups)):
        if len(pred) != len(group):
            raise ValueError(f"{label}: candidate alignment mismatch at row {i}")
        numeric = [float(p) for p in pred]
        if any(not math.isfinite(p) or not 0 <= p <= 1 for p in numeric):
            raise ValueError(f"{label}: probability outside finite [0,1]")
        result.append(numeric)
    return result


def _features(rows, *, training=False):
    clean = []
    for row in rows:
        item = {key: row[key] for key in ("payload", "vertical")}
        if training:
            if not isinstance(row.get("target"), str) or not row["target"]:
                raise ValueError("Training rows need nonempty targets")
            item["target"] = row["target"]
        clean.append(item)
    return clean


def _cache_component(root: Path, fingerprint: str, fold: int, component: str,
                     train_rows, held_rows, train_groups, held_groups, fit):
    path = root / fingerprint / f"fold-{fold}-{component}.json"
    cache_dir = path.parent
    if cache_dir.is_symlink() or path.is_symlink():
        raise ValueError("Refusing symlink cache input")
    try:
        cache_dir.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Cache component escaped its V7 cache root") from exc
    if path.exists():
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Oversized probability cache")
        saved = json.loads(path.read_bytes(), object_pairs_hook=_unique_json)
        if not isinstance(saved, dict) or set(saved) != {
                "fingerprint", "fold", "component", "probabilities", "sha256"}:
            raise ValueError("Malformed probability cache")
        payload = {key: saved[key] for key in ("fingerprint", "fold", "component", "probabilities")}
        if (payload["fingerprint"] != fingerprint or payload["fold"] != fold
                or payload["component"] != component or saved["sha256"] != _digest(payload)):
            raise ValueError("Cache fingerprint/integrity mismatch")
        return _checked(payload["probabilities"], held_rows, held_groups, component)
    result = _checked(fit(), held_rows, held_groups, component)
    payload = {"fingerprint": fingerprint, "fold": fold, "component": component,
               "probabilities": result}
    _atomic(path, {**payload, "sha256": _digest(payload)})
    return result


def _safe_cache_root(path: Path) -> Path:
    base = CACHE.resolve()
    candidate = path.absolute()
    # Reject symlinked path components and anything outside the dedicated V7 tree.
    current = candidate
    while current != current.parent:
        if current.is_symlink():
            raise ValueError("V7 cache path must not contain symlinks")
        if current == base:
            break
        current = current.parent
    try:
        candidate.resolve().relative_to(base)
    except ValueError as exc:
        raise ValueError("V7 cache must remain under generated/v7") from exc
    return candidate


def _v3_parts(train_rows, rows, train_groups, groups):
    # V3's fitted logistic and boost are the exact legacy-control implementations.
    return v3._fit_fold(_features(train_rows, training=True), _features(rows),
                        train_groups, groups, True)


def _neural_fit(train_rows, rows, train_groups, groups, *, v7=False, sample_weights=None):
    return neural.fit_predict(_features(train_rows, training=True), _features(rows),
                              train_groups, groups, v7=v7, sample_weights=sample_weights)


def _blend(parts, groups):
    names = ("logistic", "boost", "focus", "neural")
    aligned = [_checked(parts[name], [{}] * len(groups), groups, name) for name in names]
    output = []
    for rows in zip(*(aligned[i] for i in range(len(names)))):
        output.append([_blend_candidate(*(row[j] for row in rows))
                       for j in range(len(rows[0]))])
    return _checked(output, [{}] * len(groups), groups, "V5 blend")


def _blend_candidate(logistic, boost, focus_probability, neural_probability):
    return (WEIGHTS["logistic"] * logistic + WEIGHTS["boost"] * boost
            + WEIGHTS["focus"] * focus_probability + WEIGHTS["neural"] * neural_probability)


def _services_variant(method, train_rows, rows, train_groups, groups, fixed_parts, context_parts,
                      cache_root=None, fingerprint=None, fold=0):
    if method not in ("context", "specialist", "positive", "hard"):
        raise ValueError("Services variant must be context, specialist, positive, or hard")
    if method == "context":
        result = _blend(fixed_parts, groups)
        for i, row in enumerate(rows):
            if row["vertical"] == "Services":
                result[i] = [_blend_candidate(context_parts["logistic"][i][j],
                                              fixed_parts["boost"][i][j],
                                              fixed_parts["focus"][i][j],
                                              fixed_parts["neural"][i][j])
                             for j in range(len(result[i]))]
        return _checked(result, rows, groups, method)
    service_held = [i for i, row in enumerate(rows) if row["vertical"] == "Services"]
    weights = v7_services.weights(train_rows, train_groups, method) if method in ("positive", "hard") else None
    # Weighted experimental models are jointly fitted, but their effect is routed
    # only to Services below. Specialist alone is trained on Services rows only.
    service_train = ([i for i, row in enumerate(train_rows) if row["vertical"] == "Services"]
                     if method == "specialist" else list(range(len(train_rows))))
    train_subset = [train_rows[i] for i in service_train]
    groups_subset = [train_groups[i] for i in service_train]
    cache_name = f"{method}_services_v7"
    service_rows = [rows[i] for i in service_held]
    service_groups = [groups[i] for i in service_held]
    def fit_subset():
        return _neural_fit(train_subset, service_rows, groups_subset, service_groups,
                           v7=True, sample_weights=weights)
    if cache_root is not None:
        predicted_subset = _cache_component(cache_root, fingerprint, fold, cache_name,
                                            service_rows, service_rows, service_groups,
                                            service_groups, fit_subset)
    else:
        predicted_subset = fit_subset()
    predicted_subset = _checked(predicted_subset, service_rows, service_groups,
                                 f"{method} Services neural")
    result = [list(group) for group in _blend(fixed_parts, groups)]
    for pos, index in enumerate(service_held):
        neural_values = predicted_subset[pos]
        if method == "specialist":
            neural_values = [(joint + expert) / 2
                             for joint, expert in zip(fixed_parts["neural"][index], neural_values)]
        result[index] = [_blend_candidate(context_parts["logistic"][index][j],
                                          fixed_parts["boost"][index][j],
                                          fixed_parts["focus"][index][j], neural_values[j])
                         for j in range(len(result[index]))]
    return _checked(result, rows, groups, method)


def _fit_variants(train_rows, rows, train_groups, groups, cache_root, fingerprint, fold):
    def part(name, fit):
        return _cache_component(cache_root, fingerprint, fold, name, train_rows, rows,
                                train_groups, groups, fit)
    baseline = None
    def legacy_part(name):
        nonlocal baseline
        def fit():
            nonlocal baseline
            if baseline is None:
                baseline = _v3_parts(train_rows, rows, train_groups, groups)
            return baseline[name]
        return part(name, fit)
    parts = {"logistic": legacy_part("logistic"),
             "boost": legacy_part("boost"),
             "focus": part("focus", lambda: focus.fit_predict(
                 _features(train_rows, training=True), _features(rows), train_groups, groups)),
             "neural": part("neural", lambda: _neural_fit(train_rows, rows, train_groups, groups))}
    # Cache old and corrected logistics/neural as independent components for resume.
    chronology = dict(parts)
    chronology["logistic"] = part("chronology", lambda: v7_services.logistic(
        _features(train_rows, training=True), _features(rows), train_groups, groups, context=False))
    corrected = dict(parts)
    corrected["neural"] = part("joint_v7", lambda: _neural_fit(
        train_rows, rows, train_groups, groups, v7=True))
    fixed = dict(chronology)
    fixed["neural"] = corrected["neural"]
    context = dict(fixed)
    context["logistic"] = part("context", lambda: v7_services.logistic(
        _features(train_rows, training=True), _features(rows), train_groups, groups, context=True))
    return {"v5": _blend(parts, groups), "chronology": _blend(chronology, groups),
            "neural": _blend(corrected, groups), "fixed": _blend(fixed, groups),
            "context": _services_variant("context", train_rows, rows, train_groups, groups,
                                         fixed, context)}, fixed, context


def _fit_validation_variants(train_rows, rows, train_groups, groups, cache_root, fingerprint,
                             need_context):
    def part(name, fit):
        return _cache_component(cache_root, fingerprint, 0, name, train_rows, rows,
                                train_groups, groups, fit)

    legacy = None
    def legacy_part(name):
        nonlocal legacy
        def fit():
            nonlocal legacy
            if legacy is None:
                legacy = _v3_parts(train_rows, rows, train_groups, groups)
            return legacy[name]
        return part(name, fit)

    v5_parts = {
        "logistic": legacy_part("logistic"),
        "boost": legacy_part("boost"),
        "focus": part("focus", lambda: focus.fit_predict(
            _features(train_rows, training=True), _features(rows), train_groups, groups)),
        "neural": part("neural", lambda: _neural_fit(train_rows, rows, train_groups, groups)),
    }
    fixed_parts = dict(v5_parts)
    fixed_parts["logistic"] = part("chronology", lambda: v7_services.logistic(
        _features(train_rows, training=True), _features(rows), train_groups, groups, context=False))
    fixed_parts["neural"] = part("joint_v7", lambda: _neural_fit(
        train_rows, rows, train_groups, groups, v7=True))
    results = {"v5": _blend(v5_parts, groups), "fixed": _blend(fixed_parts, groups)}
    context_parts = dict(fixed_parts)
    if need_context:
        context_parts["logistic"] = part("context", lambda: v7_services.logistic(
            _features(train_rows, training=True), _features(rows), train_groups, groups,
            context=True))
        results["context"] = _services_variant("context", train_rows, rows, train_groups,
                                               groups, fixed_parts, context_parts)
    else:
        results["context"] = results["fixed"]
    return results, fixed_parts, context_parts


def _predict(rows, groups, probabilities):
    return v3._convert(rows, groups, _checked(probabilities, rows, groups, "blend"), v3.THRESHOLDS)


def _score(rows, predictions):
    return solution.score(rows, predictions)


def _clean_indices(train_rows, rows):
    ids = {row["chat_id"] for row in train_rows}
    payloads = {solution._normalized_payload(row) for row in train_rows}
    return [i for i, row in enumerate(rows) if row["chat_id"] not in ids
            and solution._normalized_payload(row) not in payloads]


def _print_scores(label, rows, predictions):
    score = _score(rows, predictions)
    print(f"{label}: " + " ".join(f"{v}={score[v]:.6f}" for v in solution.VERTICALS)
          + f" macro={score['macro']:.6f}")
    return score


def evaluate(rows: Sequence[dict[str, str]], cache_dir: Path = CACHE):
    cache_dir = _safe_cache_root(Path(cache_dir))
    folds = solution.fold_ids(rows)
    if len(folds) != len(rows) or set(folds) != set(range(5)):
        raise ValueError("Expected the five nonempty solution.fold_ids folds")
    groups = v4._prepare(_features(rows))
    fingerprint = _fingerprint(rows, groups, folds, _source_fingerprint())
    names = ("v5", "chronology", "neural", "fixed", "context", "specialist", "positive", "hard")
    oof = {name: [None] * len(rows) for name in names}
    for fold in range(5):
        tr = [i for i, value in enumerate(folds) if value != fold]
        held = [i for i, value in enumerate(folds) if value == fold]
        print(f"fold {fold + 1}/5: fitting {len(tr)} train, {len(held)} held rows", flush=True)
        train_rows = [rows[i] for i in tr]; held_rows = [rows[i] for i in held]
        train_groups = [groups[i] for i in tr]; held_groups = [groups[i] for i in held]
        basics, fixed_parts, context_parts = _fit_variants(train_rows, held_rows, train_groups,
                                                            held_groups, cache_dir, fingerprint, fold)
        extras = {method: _services_variant(method, train_rows, held_rows, train_groups, held_groups,
                                             fixed_parts, context_parts, cache_dir, fingerprint, fold)
                  for method in ("specialist", "positive", "hard")}
        basics.update(extras)
        for name, values in basics.items():
            for idx, probs in zip(held, values):
                oof[name][idx] = probs
        print(f"fold {fold + 1}/5: complete", flush=True)
    results = {}
    predictions_by_name = {}
    for name in names:
        if any(value is None for value in oof[name]):
            raise ValueError(f"Incomplete OOF probabilities for {name}")
        probabilities = [value for value in oof[name] if value is not None]
        pred = _predict(rows, groups, probabilities)
        predictions_by_name[name] = pred
        results[name] = _print_scores(name, rows, pred)
        for fold in range(5):
            idx = [i for i, assigned in enumerate(folds) if assigned == fold]
            _print_scores(f"{name} fold {fold + 1}", [rows[i] for i in idx], [pred[i] for i in idx])
    for name in names:
        if name in ("v5", "fixed"):
            continue
        print(f"{name} Services fold deltas/errors:")
        for fold in range(5):
            idx = [i for i, assigned in enumerate(folds)
                   if assigned == fold and rows[i]["vertical"] == "Services"]
            subset = [rows[i] for i in idx]
            diagnostic = solution.evaluate(subset, [predictions_by_name[name][i] for i in idx])
            base_v5 = solution.score(subset, [predictions_by_name["v5"][i] for i in idx])["Services"]
            base_fixed = solution.score(subset, [predictions_by_name["fixed"][i] for i in idx])["Services"]
            errors = diagnostic["counts"]["Services"]
            print(f"  fold {fold + 1}: delta_v5={diagnostic['scores']['Services']-base_v5:+.6f} "
                  f"delta_fixed={diagnostic['scores']['Services']-base_fixed:+.6f} "
                  f"FP={errors['fp']} FN={errors['fn']} wrong_span={errors['wrong_span']}")
    return results


def validate(train_rows, val_rows, method: str, cache_dir: Path = CACHE):
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    cache_dir = _safe_cache_root(Path(cache_dir))
    train_groups = v4._prepare(_features(train_rows)); groups = v4._prepare(_features(val_rows))
    # Val targets/IDs are retained only for reporting/overlap control, never passed to predictors.
    fp = _fingerprint(list(train_rows) + list(val_rows), train_groups + groups,
                      [0] * len(train_rows) + [1] * len(val_rows), _source_fingerprint())
    baseline, fixed_parts, context_parts = _fit_validation_variants(
        train_rows, val_rows, train_groups, groups, cache_dir, fp, method != "fixed")
    selected = baseline["fixed"] if method == "fixed" else baseline["context"]
    if method in ("specialist", "positive", "hard"):
        selected = _services_variant(method, train_rows, val_rows, train_groups, groups,
                                     fixed_parts, context_parts, cache_dir, fp, 0)
    preds = {"v5": _predict(val_rows, groups, baseline["v5"]),
             "fixed": _predict(val_rows, groups, baseline["fixed"]),
             method: _predict(val_rows, groups, selected)}
    # Selected/fixed may be same key. Ensure control reporting remains explicit.
    result = {}
    for name, values in preds.items():
        result[name] = {"full": _print_scores(f"{name} full val", val_rows, values)}
    clean = _clean_indices(train_rows, val_rows)
    clean_rows = [val_rows[i] for i in clean]
    print(f"val_overlap_excluded={len(val_rows) - len(clean)} clean_rows={len(clean_rows)}")
    for name, values in preds.items():
        result[name]["excluding_overlap"] = _print_scores(
            f"{name} clean val", clean_rows, [values[i] for i in clean])
    return result


def _evaluate(path):
    start = time.perf_counter(); evaluate(solution.read_rows(path))
    print(f"runtime_seconds={time.perf_counter() - start:.3f}")


def _validate(train, val, method):
    start = time.perf_counter(); validate(solution.read_rows(train), solution.read_rows(val), method)
    print(f"runtime_seconds={time.perf_counter() - start:.3f}")


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[2]
    ev = commands.add_parser("evaluate", help="grouped OOF using train.csv only")
    ev.add_argument("--train", type=Path, default=root / "train.csv")
    va = commands.add_parser("validate", help="compare one frozen method to controls on val.csv")
    va.add_argument("--train", type=Path, default=root / "train.csv")
    va.add_argument("--val", type=Path, default=root / "val.csv")
    va.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args(argv)
    if args.train.name != "train.csv": parser.error("--train must name train.csv")
    if args.command == "evaluate": _evaluate(args.train)
    else:
        if args.val.name != "val.csv": parser.error("--val must name val.csv")
        _validate(args.train, args.val, args.method)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {type(exc).__name__}; check inputs and local dependencies", file=sys.stderr)
        raise SystemExit(2)
