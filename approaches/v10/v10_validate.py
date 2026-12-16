"""Frozen V6 hybrid versus V10 neural replacement, with aggregate-only validation.

API: predict_pair(train_rows, rows, *, cache_dir) -> (hybrid, strong_hybrid).
Both lists contain exact candidate text or NONE, in input order. One singleton
train OOF view and one full-train four-base fit are shared. Only Services neural
scores change; V5 weights, selection thresholds and the other verticals freeze.
IDs are used only for grouping/cache provenance and overlap accounting, never as
model inputs. Prediction targets and all non-whitelisted fields are discarded.

CLI (after separate approval of the latest sources):
  generated\\v5_env\\Scripts\\python.exe -B -m approaches.v10.v10_validate
No arguments other than --help; only ROOT/train.csv and ROOT/val.csv are read as
datasets. Requires the existing V5 runtime, both prepared local encoders, and
five valid singleton OOF caches in generated/v10/base, fingerprinted for the
current train, candidates, sources, assets and runtime. Pair/strong OOF caches
are NOT required. CLI cache misses fail BEFORE any full-train model fit; there
is no automatic cache build. The API permits ordinary OOF cache building (None
disables caching), as v6.predict does. Neither entry point saves inference
probabilities, predictions or weights. CLI writes one fresh aggregate JSON in
generated/v10/validation. Local validation is reused development data, not an
independent holdout. Do not run concurrent fits in the same interpreter: the
CLI's temporary OOF-miss guard patches the base fit boundary process-locally.
"""

from __future__ import annotations

import json
import stat
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import Sequence
from unittest.mock import patch
from uuid import uuid4

from approaches.common import solution
from approaches.v3 import v3
from approaches.v6 import v6

Row = dict[str, str]
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "generated" / "v10" / "base"
REPORT_DIR = ROOT / "generated" / "v10" / "validation"


def _features(rows: Sequence[Row], *, training: bool = False) -> list[Row]:
    result = []
    for row in rows:
        if row.get("vertical") not in solution.VERTICALS:
            raise ValueError("Unknown vertical")
        clean = {key: row[key] for key in ("payload", "vertical")}
        if training:
            target = row.get("target")
            if not isinstance(target, str) or not target:
                raise ValueError("Training rows require nonempty string targets")
            clean["target"] = target
        result.append(clean)
    return result


def _no_oof_fit(*args, **kwargs):
    raise RuntimeError("Missing V10 singleton base cache; CLI forbids OOF fitting")


def _checked_predictions(values, groups, label: str) -> list[str]:
    if len(values) != len(groups):
        raise ValueError(f"{label}: prediction row alignment mismatch")
    for value, group in zip(values, groups):
        if (not isinstance(value, str) or not value
                or (value != "NONE" and not any(c.text == value for c in group))):
            raise ValueError(f"{label}: prediction is not exact candidate text or NONE")
    return list(values)


def _assert_nonservices(rows, hybrid, strong_hybrid) -> int:
    if len(rows) != len(hybrid) or len(rows) != len(strong_hybrid):
        raise ValueError("Paired prediction alignment mismatch")
    compared = 0
    for row, before, after in zip(rows, hybrid, strong_hybrid):
        if row["vertical"] != "Services":
            compared += 1
            if before != after:
                # Deliberately not an assert statement: enforce under python -O too.
                raise AssertionError("Non-Services prediction changed")
    return compared


def predict_pair(train_rows: Sequence[Row], rows: Sequence[Row], *,
                 cache_dir: Path | None) -> tuple[list[str], list[str]]:
    """Reproduce v6.predict(..., 'hybrid') and replace Services neural only.

    Only train_rows provide supervision; rows need no IDs or targets. Empty
    prediction input returns two empty lists without fitting. No input mutation.
    """
    return _predict_pair(train_rows, rows, cache_dir=cache_dir, oof_cache_only=False)


def _predict_pair(train_rows, rows, *, cache_dir, oof_cache_only):
    train_rows, rows = list(train_rows), list(rows)
    train = _features(train_rows, training=True)
    held = _features(rows)
    if not train:
        raise ValueError("Nonempty training rows required")
    if not held:
        return [], []
    # Original training IDs are needed ONLY by fold/cache orchestration. The
    # base OOF implementation strips them and held targets at every model call.
    folds = solution.fold_ids(train_rows)
    train_groups, groups = v6._groups(train), v6._groups(held)
    v6._validate_groups(train, train_groups, "train")
    v6._validate_groups(held, groups, "prediction")
    base, meta = v6._modules()
    from approaches.v10 import v10_model

    cache = None if cache_dir is None else Path(cache_dir)
    guard = patch.object(base, "fit_predict", _no_oof_fit) if oof_cache_only else nullcontext()
    with guard:
        train_scores = v6._checked_scores(
            train, train_groups,
            base.oof(train_rows, train_groups, folds, cache_dir=cache), "train OOF")
    # The guard is gone: exactly one all-training four-base inference fit.
    scores = v6._checked_scores(
        held, groups, base.fit_predict(train, held, train_groups, groups), "inference")
    gate = v6._predict_meta(meta, "gate", train, train_groups, train_scores,
                            held, groups, scores)
    v5 = v6._select(held, groups, v6._blend(scores, v6.V5_WEIGHTS))
    hybrid = _checked_predictions(v6._hybrid(held, gate, v5), groups, "hybrid")
    strong_hybrid = list(hybrid)
    services = [i for i, row in enumerate(held) if row["vertical"] == "Services"]
    if services:
        service_rows = [held[i] for i in services]
        service_groups = [groups[i] for i in services]
        service_scores = {name: [scores[name][i] for i in services]
                          for name in v6.BASE_NAMES}
        # Full train, NOT just Services train; inference is Services ONLY.
        neural = v10_model.fit_predict(train, service_rows, train_groups, service_groups)
        replacement = v6._checked_scores(
            service_rows, service_groups, {**service_scores, "neural": neural}, "strong")
        selected = _checked_predictions(v6._select(
            service_rows, service_groups, v6._blend(replacement, v6.V5_WEIGHTS)),
            service_groups, "strong Services")
        for index, value in zip(services, selected):
            strong_hybrid[index] = value
    _assert_nonservices(held, hybrid, strong_hybrid)
    return hybrid, _checked_predictions(strong_hybrid, groups, "strong_hybrid")


def _scope_report(rows, hybrid, strong_hybrid):
    compared = _assert_nonservices(rows, hybrid, strong_hybrid)
    methods = {"hybrid": solution.evaluate(rows, hybrid),
               "strong_hybrid": solution.evaluate(rows, strong_hybrid)}
    corrections = regressions = changed = both_wrong = services = 0
    for row, before, after in zip(rows, hybrid, strong_hybrid):
        if row["vertical"] != "Services":
            continue
        services += 1
        was_correct, now_correct = before == row["target"], after == row["target"]
        corrections += not was_correct and now_correct
        regressions += was_correct and not now_correct
        changed += before != after
        both_wrong += not was_correct and not now_correct
    return {"rows": len(rows),
            "vertical_rows": {v: sum(row["vertical"] == v for row in rows)
                              for v in solution.VERTICALS},
            "methods": methods,
            "delta_f1": {v: methods["strong_hybrid"]["scores"][v]
                         - methods["hybrid"]["scores"][v]
                         for v in (*solution.VERTICALS, "macro")},
            "services_paired": {"rows": services, "corrections": corrections,
                                "regressions": regressions, "changed": changed,
                                "both_wrong": both_wrong},
            "nonservices": {"compared": compared, "changed": 0, "unchanged": True}}


def _report(train_rows, rows, hybrid, strong_hybrid):
    ids = {row["chat_id"] for row in train_rows}
    payloads = {solution._normalized_payload(row) for row in train_rows}
    clean = [i for i, row in enumerate(rows) if row["chat_id"] not in ids
             and solution._normalized_payload(row) not in payloads]
    return {"schema": 1, "status": "complete", "train_rows": len(train_rows),
            "policy": {"baseline": "v6.predict hybrid", "replacement": "Services neural only",
                       "v5_weights": dict(v6.V5_WEIGHTS),
                       "selection_thresholds": dict(v3.THRESHOLDS),
                       "oof_cache_only": True, "post_hoc_tuning": False,
                       "prediction_persistence": False,
                       "validation_scope": "reused development validation; not independent",
                       "empty_vertical_f1": 0.0,
                       "paired_correctness": "exact text equality, including NONE",
                       "error_counts": "solution.evaluate: FP, FN, wrong_span disjoint"},
            "overlap": {"excluded": len(rows) - len(clean), "clean_rows": len(clean),
                        "rule": "exclude train ID OR normalized-payload overlap"},
            "full": _scope_report(rows, hybrid, strong_hybrid),
            "overlap_clean": _scope_report([rows[i] for i in clean],
                                           [hybrid[i] for i in clean],
                                           [strong_hybrid[i] for i in clean])}


def _guard_path(path: Path, *, directory: bool, missing: bool = False) -> Path:
    """Reject escaped paths, links/junctions/reparse points and hardlinked files."""
    relative = path.relative_to(ROOT)
    current = ROOT
    for part in (None, *relative.parts):
        if part is not None:
            current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if missing:
                continue
            raise
        is_directory = current != path or directory
        if (current.is_symlink() or current.resolve() != current
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not (stat.S_ISDIR(info.st_mode) if is_directory else stat.S_ISREG(info.st_mode))
                or (not is_directory and info.st_nlink != 1)):
            raise ValueError("Unsafe validation path")
    return path


def _write_report(report):
    directory = _guard_path(REPORT_DIR, directory=True, missing=True)
    directory.mkdir(parents=True, exist_ok=True)
    _guard_path(directory, directory=True)
    path = directory / ("validation-" + uuid4().hex + ".json")
    _guard_path(path, directory=False, missing=True)
    contents = json.dumps(report, ensure_ascii=True, sort_keys=True,
                          allow_nan=False, separators=(",", ":")) + "\n"
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(contents)
    return path


def _sources():
    from approaches.common.paths import source_hashes
    from approaches.v6 import v6_base

    return source_hashes((*v6_base.SOURCES, "v6.py", "v6_meta.py", "v10_validate.py",
                          "v10_model.py", "prepare_v10.py"), root=ROOT)


def main(argv: Sequence[str] | None = None) -> int:
    parser = solution._SafeArgumentParser(description=__doc__, allow_abbrev=False,
                                          add_help=False)
    parser.add_argument("--help", action="help", help="show this help message and exit")
    parser.parse_args(argv)
    if not sys.dont_write_bytecode:
        parser.error("Use Python -B to avoid incidental bytecode files")
    from approaches.v10 import prepare_v10

    sys.addaudithook(prepare_v10.deny_network)
    train_path = _guard_path(ROOT / "train.csv", directory=False)
    val_path = _guard_path(ROOT / "val.csv", directory=False)
    _guard_path(DEFAULT_CACHE, directory=True)
    _guard_path(REPORT_DIR, directory=True, missing=True)
    # Sources are pinned in the aggregate before reading any validation scores.
    hashes = _sources()
    with redirect_stdout(sys.stderr):
        train_rows, rows = solution.read_rows(train_path), solution.read_rows(val_path)
        if not rows or any(not isinstance(row.get("target"), str) or not row["target"]
                           for row in rows):
            raise ValueError("Validation requires nonempty labeled rows")
        hybrid, strong_hybrid = _predict_pair(
            train_rows, rows, cache_dir=DEFAULT_CACHE, oof_cache_only=True)
        report = _report(train_rows, rows, hybrid, strong_hybrid)
        if _sources() != hashes:
            raise RuntimeError("Sources changed during validation")
        report["provenance"] = {"sources_sha256": hashes, "python": sys.version,
                                "base_cache": DEFAULT_CACHE.relative_to(ROOT).as_posix(),
                                "base_cache_validation": "v6_base fingerprint and integrity"}
        path = _write_report(report)
    print(json.dumps({**report, "report_path": path.relative_to(ROOT).as_posix()},
                     ensure_ascii=True, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError, AssertionError, KeyError, TypeError) as exc:
        print(f"error: {type(exc).__name__}; validation failed; check local inputs/cache/dependencies",
              file=sys.stderr)
        raise SystemExit(2)
