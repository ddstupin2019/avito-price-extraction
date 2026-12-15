"""Train-only Services experiment; frozen V5 control and nested rejection verifier.

CLI: python -B v10.py evaluate [--strong] [--cache-only].  Only the CLI reads
ROOT/train.csv.  evaluate returns aggregates, never examples or predictions.
Cache-only disables *base* fitting on a miss, not the small nested verifier.
V6's other verticals are untouched; their absolute scores are not recomputed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import solution
import v3
import v6
import v6_base
import v10_audit
import v10_verify

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "generated" / "v10"
DEFAULT_CACHE = REPORT_DIR / "base"
# Predeclared, never selected using the evaluation scores.
STRONG_VETO_THRESHOLD = 0.15
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _features(rows, *, training=False):
    keys = ("payload", "vertical", "target") if training else ("payload", "vertical")
    return [{key: row[key] for key in keys} for row in rows]


def _subset(values, indexes):
    return [values[i] for i in indexes]


def _no_fit(*args, **kwargs):
    # v6_base.oof has NO cache_only argument.  Its _get_fit falls straight
    # through to fit_predict when a cache file is absent.  Guard that exact
    # boundary for the entire singleton + pair-cache read, including races.
    raise RuntimeError("V10 base cache miss; cache-only forbids fitting")


def _base_scores(rows, groups, folds, cache, cache_only):
    guard = patch.object(v6_base, "fit_predict", _no_fit) if cache_only else nullcontext()
    # This temporary module-level guard is for a single evaluation process;
    # callers must not run concurrent base fits in the same interpreter.
    with guard:
        ordinary = v6._checked_scores(
            rows, groups, v6_base.oof(rows, groups, folds, cache_dir=cache), "OOF")
        inner_views = []
        for outer in range(solution.FOLD_COUNT):
            held = {i for i, fold in enumerate(folds) if fold == outer}
            inner = v6._checked_scores(
                rows, groups,
                v6_base.oof(rows, groups, folds, outer=outer, cache_dir=cache),
                f"inner OOF {outer}", empty_indices=held)
            if any(inner[name][i] for name in v6.BASE_NAMES for i in held):
                raise ValueError("Inner OOF must leave outer-held rows empty")
            inner_views.append(inner)
    return ordinary, inner_views


def _verified(rows, groups, folds, ordinary, inner_views, services):
    result = [None] * len(services)
    positions = {index: position for position, index in enumerate(services)}
    for outer in range(solution.FOLD_COUNT):
        train = [i for i in services if folds[i] != outer]
        held = [i for i in services if folds[i] == outer]
        if not held:
            continue
        train_scores = v6._blend(
            {name: _subset(inner_views[outer][name], train) for name in v6.BASE_NAMES},
            v6.V5_WEIGHTS)
        held_scores = v6._blend(
            {name: _subset(ordinary[name], held) for name in v6.BASE_NAMES},
            v6.V5_WEIGHTS)
        train_rows = _features(_subset(rows, train), training=True)
        held_rows = _features(_subset(rows, held))
        held_groups = _subset(groups, held)
        values = v10_verify.verify(train_rows, _subset(groups, train), train_scores,
                                   held_rows, held_groups, held_scores)
        baseline = v6._select(held_rows, held_groups, held_scores)
        if len(values) != len(held) or any(
                not isinstance(value, str) or value not in (original, "NONE")
                for value, original in zip(values, baseline)):
            raise ValueError("Verifier must preserve the V5 winner or return NONE")
        for index, value in zip(held, values):
            result[positions[index]] = value
    if any(value is None for value in result):
        raise ValueError("Incomplete Services verifier OOF coverage")
    return result


def _clusters(rows, services):
    """Full-data ID/payload connected components, projected onto Services.

    Non-Services rows may transitively connect two Services rows.  Build the
    components BEFORE projecting; never use folds as bootstrap clusters.
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ids, payloads = {}, {}
    for i, row in enumerate(rows):
        for mapping, key in ((ids, row["chat_id"]),
                             (payloads, solution._normalized_payload(row))):
            if key in mapping:
                a, b = find(i), find(mapping[key])
                parent[max(a, b)] = min(a, b)
            else:
                mapping[key] = i
    components = {}
    for position, index in enumerate(services):
        components.setdefault(find(index), []).append(position)
    return list(components.values())


def _sufficient(rows, predictions, indexes):
    predicted = positive = correct = 0
    for i in indexes:
        target, guess = rows[i]["target"], predictions[i]
        predicted += guess != "NONE"
        positive += target != "NONE"
        correct += guess != "NONE" and guess == target
    return predicted, positive, correct


def _f1(counts):
    predicted, positive, correct = counts
    return 2.0 * correct / (predicted + positive) if predicted + positive else 0.0


def _percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _bootstrap(rows, predictions, clusters):
    """Paired pooled-F1 delta, percentile 95% CI; 2k fixed-seed cluster draws."""
    counts = {name: [_sufficient(rows, values, members) for members in clusters]
              for name, values in predictions.items()}
    deltas = {name: [] for name in predictions if name != "v5"}
    rng = random.Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_SAMPLES):
        # Identical cluster multiplicities for baseline and ALL comparisons.
        weights = [0] * len(clusters)
        for _ in clusters:
            weights[rng.randrange(len(clusters))] += 1
        scores = {name: _f1(tuple(sum(weight * count[j]
                                     for weight, count in zip(weights, values))
                                 for j in range(3)))
                  for name, values in counts.items()}
        for name, values in deltas.items():
            values.append(scores[name] - scores["v5"])
    intervals = {}
    for name, values in deltas.items():
        ordered = sorted(values)
        intervals[name] = {"low": _percentile(ordered, 0.025),
                           "high": _percentile(ordered, 0.975)}
    return intervals


def _metrics(rows, predictions):
    result = solution.evaluate(rows, predictions)
    counts = result["counts"]["Services"]
    return {"rows": len(rows), "f1": result["scores"]["Services"],
            "fp": counts["fp"], "fn": counts["fn"], "wrong": counts["wrong_span"]}


def _paired(rows, baseline, predictions):
    fixes = regressions = changed = both_wrong = 0
    for row, before, after in zip(rows, baseline, predictions):
        was_correct, now_correct = before == row["target"], after == row["target"]
        fixes += not was_correct and now_correct
        regressions += was_correct and not now_correct
        changed += before != after
        both_wrong += not was_correct and not now_correct
    return {"fixes": fixes, "regressions": regressions, "changed": changed,
            "both_wrong": both_wrong}


def _sources(strong):
    """Hash root-local source closure only; never load code from generated/."""
    pending = ["v10", "v10_audit", "v10_verify", "v6", *(
        Path(name).stem for name in v6_base.SOURCES if name.endswith(".py"))]
    if strong:
        pending.append("v10_strong")
    seen = {}
    while pending:
        name = pending.pop()
        if name in seen or (name == "v10_strong" and not strong):
            continue
        path = ROOT / (name + ".py")
        if not path.is_file():
            seen[name] = None
            continue
        source = path.read_bytes()
        seen[name] = hashlib.sha256(source).hexdigest()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            pending.extend(n for n in names if (ROOT / (n + ".py")).is_file())
    return seen


def evaluate(rows, *, cache_dir=DEFAULT_CACHE, strong=False, cache_only=False):
    """Return reproducible Services-only aggregates on full-train grouped folds.

    None selects the fresh V10 default cache (never V6's cache).  The base's
    own fingerprint/integrity validation remains in force, also in cache-only
    mode, so local assets/runtime must satisfy v6_base's cache contract.
    No paths are read as datasets here; rows are supplied by the caller.
    """
    rows = list(rows)
    if not rows or any(not isinstance(row.get("target"), str) or not row["target"]
                       for row in rows):
        raise ValueError("evaluate requires nonempty labeled rows")
    cache = DEFAULT_CACHE if cache_dir is None else Path(cache_dir)
    if cache == DEFAULT_CACHE:
        _report_directory()  # Check default output ancestry before cache writes.
        if (cache.is_symlink() or cache.resolve() != cache
                or (cache.exists() and not cache.is_dir())):
            raise ValueError("Unsafe default base cache directory")
    # One assignment on ALL rows: never re-split the Services subset.
    folds = list(solution.fold_ids(rows))
    groups = v6._groups(_features(rows))
    v6._validate_groups(rows, groups, "V10")
    v6_base._validate(rows, groups, folds, None)
    services = [i for i, row in enumerate(rows) if row["vertical"] == "Services"]
    if not services:
        raise ValueError("evaluate requires Services rows")
    # Freeze all policy settings before obtaining any scores.
    policy = {"v5_weights": dict(v6.V5_WEIGHTS),
              "selection_thresholds": dict(v3.THRESHOLDS),
              "verifier_keep_threshold": v10_verify.KEEP_THRESHOLD,
              "strong_veto_threshold": STRONG_VETO_THRESHOLD,
              "post_hoc_tuning": False}
    if strong:
        # Fail before any expensive base fitting if the optional provider is
        # unavailable.  Never search generated/ for an alternative provider.
        import v10_strong

    ordinary, inner_views = _base_scores(rows, groups, folds, cache, cache_only)
    service_rows, service_groups = _subset(rows, services), _subset(groups, services)
    service_scores = {name: _subset(ordinary[name], services) for name in v6.BASE_NAMES}
    blended = v6._blend(service_scores, v6.V5_WEIGHTS)
    held_features = _features(service_rows)
    predictions = {"v5": v6._select(held_features, service_groups, blended)}
    audit = v10_audit.audit(service_rows, service_groups, blended)
    if strong:
        # Strong owns its grouped OOF/cache contract.  It needs the complete
        # assignment, but returns ONLY Services rows, in original row order.
        raw = v10_strong.strong_oof(rows, groups, folds, cache_only=cache_only)
        if not isinstance(raw, list) or any(not isinstance(values, list) for values in raw):
            raise ValueError("Strong OOF must return a list of Services probability lists")
        replacement = v6._checked_scores(
            service_rows, service_groups, {**service_scores, "neural": raw}, "strong OOF")
    # Resolve ALL requested base caches before the small verifier fit too: a
    # cache-only miss, including a strong-cache miss, must fail before fitting.
    predictions["verify"] = _verified(rows, groups, folds, ordinary, inner_views, services)
    if strong:
        predictions["strong_v5"] = v6._select(
            held_features, service_groups, v6._blend(replacement, v6.V5_WEIGHTS))
        # Independent ablation: veto ORIGINAL V5, never choose a new span, and
        # take MAX over all occurrences of its exact text (not sum/first/global).
        predictions["strong_veto"] = [
            "NONE" if answer != "NONE" and max(
                (prob for candidate, prob in zip(group, probabilities)
                 if candidate.text == answer), default=0.0) <= STRONG_VETO_THRESHOLD else answer
            for answer, group, probabilities in zip(
                predictions["v5"], service_groups, replacement["neural"])]
    clusters = _clusters(rows, services)
    intervals = _bootstrap(service_rows, predictions, clusters)
    baseline = _metrics(service_rows, predictions["v5"])
    methods = {}
    service_folds = _subset(folds, services)
    for name, values in predictions.items():
        metrics = _metrics(service_rows, values)
        delta = metrics["f1"] - baseline["f1"]
        per_fold = []
        for fold in range(solution.FOLD_COUNT):
            indexes = [i for i, assigned in enumerate(service_folds) if assigned == fold]
            fold_rows = _subset(service_rows, indexes)
            reference = _metrics(fold_rows, _subset(predictions["v5"], indexes))
            measured = _metrics(fold_rows, _subset(values, indexes))
            fold_delta = measured["f1"] - reference["f1"]
            per_fold.append({"fold": fold, **measured, "baseline_f1": reference["f1"],
                             "services_delta": fold_delta,
                             "overall_macro_delta": fold_delta / 4})
        methods[name] = {**metrics, "services_delta": delta,
                         "overall_macro_delta": delta / 4,
                         "paired": _paired(service_rows, predictions["v5"], values),
                         "services_delta_ci95": intervals.get(name, {"low": 0.0, "high": 0.0}),
                         "folds": per_fold}
    return {"schema": 1, "status": "complete", "scope": "Services only; other V6 verticals frozen",
            "strong": bool(strong), "policy": policy, "methods": methods, "audit": audit,
            "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
                          "clusters": len(clusters), "confidence": 0.95,
                          "method": "paired ID/normalized-payload connected-cluster percentile",
                          "scope": "Services F1; full-data connectivity before projection",
                          "zero_denominator_f1": 0.0},
            "provenance": {"rows": len(rows), "services_rows": len(services),
                           "fold_sizes": [folds.count(f) for f in range(solution.FOLD_COUNT)],
                           "rows_sha256": _digest(rows), "folds_sha256": _digest(folds),
                           "candidates_sha256": _digest([[asdict(c) for c in g] for g in groups]),
                           "sources_sha256": _sources(bool(strong)),
                           "python": sys.version,
                           "base_cache_validation": "v6_base environment/data/candidate fingerprint + checksum"}}


def _report_directory():
    """Reject redirected output ancestors, including Windows junctions."""
    directory = ROOT
    for part in ("generated", "v10"):
        directory = directory / part
        if (directory.is_symlink() or directory.resolve() != directory
                or (directory.exists() and not directory.is_dir())):
            raise ValueError("Unsafe report directory")
    return directory


def _write_report(report):
    """Content-addressed, exclusive creation: no unrelated file is overwritten."""
    directory = _report_directory()
    directory.mkdir(parents=True, exist_ok=True)
    contents = _json(report) + b"\n"
    path = directory / ("report-" + hashlib.sha256(contents).hexdigest() + ".json")
    if path.is_symlink():
        raise ValueError("Unsafe report path")
    try:
        with path.open("xb") as handle:
            handle.write(contents)
    except FileExistsError:
        if path.read_bytes() != contents:
            raise ValueError("Existing report does not match its content address") from None
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="fixed root train.csv only")
    evaluation.add_argument("--strong", action="store_true")
    evaluation.add_argument("--cache-only", action="store_true")
    args = parser.parse_args(argv)
    _report_directory()
    # Third-party progress must not contaminate the aggregate JSON on stdout.
    with redirect_stdout(sys.stderr):
        report = evaluate(solution.read_rows(ROOT / "train.csv"), cache_dir=DEFAULT_CACHE,
                          strong=args.strong, cache_only=args.cache_only)
        path = _write_report(report)
    print(json.dumps({**report, "report_path": path.relative_to(ROOT).as_posix()},
                     ensure_ascii=True, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {type(exc).__name__}; evaluation failed; check local inputs/cache/dependencies",
              file=sys.stderr)
        raise SystemExit(2)
