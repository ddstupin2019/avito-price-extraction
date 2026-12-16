"""Offline, train-only, single-model Services OOF runner.

CLI: python -B -m approaches.v12.v12 evaluate --method {role,bce,choice,masked}
     [--seed {42,137}] [--cache-only]. Role supports seed 42 only.
Only main reads train.csv; evaluate returns aggregate-only JSON-compatible data.
scored_outcomes is the separate comparison-script interface: cache-only by
default, numeric aligned P/T/C/exact outcomes, folds and connected clusters,
never IDs, text, targets or predictions. Pair runs on alignment_sha256 (and
seed), resample the SAME clusters for both methods, and compute pooled F1 from
summed P/T/C. Compare each method against bce, never combine model scores.

Neural providers use the pinned prepare_v10 assets attested by v11._assets.
Publication assumes a private local workspace, as do the V11 checked helpers.
Importing this module does not read data, initialize hardware or train models.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

from approaches.common import solution
from approaches.v3 import v3
from approaches.v6 import v6
from approaches.v9 import v9
from approaches.v10 import v10
from approaches.v11 import v11
from approaches.v11 import v11_metrics

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "generated" / "v12"
METHODS = ("role", "bce", "choice", "masked")
SEEDS = (42, 137)
SCHEMA = 1
THRESHOLDS = {"role": 0.33, "bce": 0.25, "choice": 0.33, "masked": 0.25}
_json, _digest = v11._json, v11._digest


def split(rows):
    """Project full-train folds/components; extract candidates ONLY on Services."""
    full_folds = solution.fold_ids(rows)
    positions = [i for i, row in enumerate(rows) if row["vertical"] == "Services"]
    services = [rows[i] for i in positions]
    return (services, v6._groups(services), [full_folds[i] for i in positions],
            v10._clusters(rows, positions))


def views(rows, groups, folds, fold):
    """Ordered Services-only train/held whitelists; never inspect held labels/IDs."""
    if (len(rows) != len(groups) or len(rows) != len(folds)
            or type(fold) is not int or fold not in range(solution.FOLD_COUNT)
            or any(type(f) is not int or f not in range(solution.FOLD_COUNT) for f in folds)
            or any(row.get("vertical") != "Services" for row in rows)):
        raise ValueError("Unaligned Services rows/groups/folds or invalid fold")
    train = [i for i, assigned in enumerate(folds) if assigned != fold]
    held = [i for i, assigned in enumerate(folds) if assigned == fold]
    return ([{key: rows[i][key] for key in ("payload", "vertical", "target")} for i in train],
            [{key: rows[i][key] for key in ("payload", "vertical")} for i in held],
            [groups[i] for i in train], [groups[i] for i in held])


def _checked(groups, scores, *, choice=False):
    if not isinstance(scores, (list, tuple)) or len(groups) != len(scores):
        raise ValueError("Probability row alignment mismatch")
    result = []
    for group, values in zip(groups, scores):
        if not isinstance(values, (list, tuple)) or len(group) != len(values):
            raise ValueError("Probability candidate alignment mismatch")
        if any(type(p) not in (int, float) or not 0 <= p <= 1 or not math.isfinite(p)
               for p in values):
            raise ValueError("Probabilities must be finite numbers in [0,1]")
        if choice and math.fsum(values) > 1.0 + 1e-5:
            raise ValueError("Choice occurrence mass exceeds one; NONE is residual")
        result.append([float(p) for p in values])
    return result


def select(groups, scores, threshold):
    """Validated strict V3 occurrence selection, including its exact tiebreaks."""
    if (type(threshold) not in (int, float) or not 0 <= threshold <= 1
            or not math.isfinite(threshold)):
        raise ValueError("Threshold must be finite and in [0,1]")
    checked = _checked(groups, scores)
    return [v3._choose(group, values, threshold) for group, values in zip(groups, checked)]


def _predictions(groups, scores, method):
    values = _checked(groups, scores, choice=method == "choice")
    if method == "choice":
        # Actual V9 chooser name; it sums repeated exact texts WITHIN one model.
        return [v9.predict_text("Services", group, p) for group, p in zip(groups, values)]
    return select(groups, values, THRESHOLDS[method])


def _options(method, seed):
    if (method not in METHODS or type(seed) is not int or seed not in SEEDS
            or (method == "role" and seed != 42)):
        raise ValueError("Require one V12 method/seed; role supports only seed 42")


def _offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    v11._offline()


def _progress(info, *, stream=None):
    print(_json(info).decode("ascii"), file=stream or sys.stderr, flush=True)


def _directory(*, create=False):
    # V11's create/publish helpers are hard-scoped to V11: never patch its globals.
    if REPORT_DIR != ROOT / "generated" / "v12":
        raise ValueError("Outputs must stay directly under generated/v12")
    v11._directory(REPORT_DIR.parent)
    if not v11._directory(REPORT_DIR, missing_ok=True):
        if not create:
            return False
        REPORT_DIR.mkdir()
    return v11._directory(REPORT_DIR)


def _publish(path, contents):
    """Checked atomic V12-only publication; never repair or overwrite a cache."""
    if path.parent != REPORT_DIR or len(contents) > v11.MAX_CACHE_BYTES:
        raise ValueError("Invalid V12 output path or size")
    _directory(create=True)
    if v11._leaf(path, missing_ok=True) is not None:
        if v11._read_bytes(path) != contents:
            raise ValueError("Existing V12 output differs; refusing overwrite")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=REPORT_DIR, prefix=".v12-", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        _directory()
        v11._leaf(temporary)
        if v11._leaf(path, missing_ok=True) is not None:
            raise ValueError("Output appeared during publication")
        os.replace(temporary, path)
        if v11._read_bytes(path) != contents:
            raise ValueError("Published output verification failed")
    finally:
        if temporary is not None and os.path.lexists(temporary):
            _directory()
            v11._leaf(temporary)
            temporary.unlink()


def _sources(method):
    """Hash the local import closure, requiring only the selected V12 provider."""
    from approaches.common.paths import source_hashes

    provider = "v12_role.py" if method == "role" else "v12_neural.py"
    other = "v12_neural.py" if method == "role" else "v12_role.py"
    return source_hashes(("v12.py", provider), root=ROOT, exclude=(other,),
                         read_bytes=lambda path: v11._read_bytes(path, limit=8 * 1024 * 1024))


def _runtime(method):
    if method != "role":
        # Includes v11._device_runtime's logical-device UUID hash and driver check.
        return v11._runtime()
    packages = {}
    for package in importlib.metadata.distributions():
        name = package.metadata["Name"]
        if name in packages:
            raise ValueError("Ambiguous installed runtime distribution")
        packages[name] = {"version": package.version, "record_sha256": hashlib.sha256(
            (package.read_text("RECORD") or "").encode()).hexdigest()}
    return {"python": sys.version, "executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(), "packages": packages, "device": {"type": "cpu"},
            "threads": {name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}


def _assets(method):
    return {"kind": "none; role features only"} if method == "role" else v11._assets()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate cache JSON key")
        result[key] = value
    return result


def _read_cache(path, identity, groups):
    if path.parent != REPORT_DIR:
        raise ValueError("Cache must be directly under generated/v12")
    if not _directory() or v11._leaf(path, missing_ok=True) is None:
        return None
    try:
        saved = json.loads(v11._read_bytes(path), object_pairs_hook=_unique)
        checksum = saved.pop("sha256")
        if (set(saved) != {"schema", "identity", "fingerprint", "probabilities"}
                or type(saved["schema"]) is not int or saved["schema"] != SCHEMA
                or _json(saved["identity"]) != _json(identity)
                or saved["fingerprint"] != _digest(identity) or checksum != _digest(saved)):
            raise ValueError("V12 cache provenance/checksum mismatch")
        return _checked(groups, saved["probabilities"], choice=identity["method"] == "choice")
    except (AttributeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed V12 fold cache") from exc


def _fit(train, held, train_groups, groups, *, method, seed, fold):
    # Suppress arbitrary provider/library output; only numeric allowlisted progress
    # escapes. Labels and identifiers cannot reach the held provider boundary.
    log = sys.stderr

    def progress(info):
        if not isinstance(info, dict):
            raise ValueError("Model progress must be a dict")
        numeric = {key: value for key, value in info.items()
                   if key in {"epoch", "epochs", "loss", "seconds", "steps", "step", "batches"}
                   and type(value) in (int, float) and math.isfinite(value)}
        _progress({"event": "model_progress", "method": method, "seed": seed,
                   "fold": fold, **numeric}, stream=log)

    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        if method == "role":
            from approaches.v12 import v12_role

            return v12_role.fit_predict(train, held, train_groups, groups)
        from approaches.v12 import v12_neural

        return v12_neural.fit_predict(train, held, train_groups, groups,
                                      method=method, seed=seed, progress=progress)


def _fold_scores(rows, groups, folds, fold, run, *, cache_only):
    train, held, train_groups, held_groups = views(rows, groups, folds, fold)
    identity = {"run": run, "method": run["method"], "seed": run["seed"], "fold": fold,
                "train_positions": [i for i, f in enumerate(folds) if f != fold],
                "held_positions": [i for i, f in enumerate(folds) if f == fold]}
    fingerprint = _digest(identity)
    path = REPORT_DIR / f"{run['method']}-seed-{run['seed']}-fold-{fold}-{fingerprint}.json"
    values = _read_cache(path, identity, held_groups)
    if values is None:
        if cache_only:
            raise RuntimeError(f"V12 cache miss for fold {fold}; fitting disabled")
        _progress({"event": "fold_started", "method": run["method"], "seed": run["seed"],
                   "fold": fold, "train_rows": len(train), "held_rows": len(held)})
        raw = (_fit(train, held, train_groups, held_groups, method=run["method"],
                    seed=run["seed"], fold=fold) if held else [])
        values = _checked(held_groups, raw, choice=run["method"] == "choice")
        saved = {"schema": SCHEMA, "identity": identity, "fingerprint": fingerprint,
                 "probabilities": values}
        _publish(path, _json({**saved, "sha256": _digest(saved)}))
        if _read_cache(path, identity, held_groups) != values:
            raise RuntimeError("Persisted fold cache verification failed")
    _progress({"event": "fold_cache_verified", "method": run["method"],
               "seed": run["seed"], "fold": fold})
    return values


def _metrics(rows, predictions, positions):
    selected_rows = [rows[i] for i in positions]
    selected_predictions = [predictions[i] for i in positions]
    counts = v11_metrics._counts(selected_rows, selected_predictions)
    # Common score is authoritative, not a bespoke or old V4/V5 scoring path.
    counts["f1"] = solution.score(selected_rows, selected_predictions)["Services"]
    return {"rows": len(positions), **counts}


def _run(rows, *, method, seed, cache_only):
    _options(method, seed)
    if not rows or any(not isinstance(row.get("target"), str) or not row["target"] for row in rows):
        raise ValueError("Require nonempty labeled training rows")
    _offline()
    services, groups, folds, clusters = split(rows)
    if not services:
        raise ValueError("Require Services training rows")
    views(services, groups, folds, 0)  # Validate alignment and fold domain before provenance/fitting.
    v6._validate_groups(services, groups, "V12")
    layout = {"full_train_order_sha256": _digest([_digest(row) for row in rows]),
              "service_positions": [i for i, row in enumerate(rows) if row["vertical"] == "Services"],
              "groups_order_sha256": _digest([[asdict(c) for c in group] for group in groups]),
              "service_fold_ids": folds, "full_fold_ids": solution.fold_ids(rows),
              "clusters": clusters}
    alignment = _digest(layout)
    policy = {"training": "Services only; all other full-train-assigned folds",
              "fold_assignment": "solution.fold_ids on full train, then Services projection",
              "candidates": "v6._groups on Services only; ordered occurrences",
              "held": "payload/vertical only; no targets, identifiers or extra keys",
              "selection": "v9.predict_text; repeat-text sum; residual NONE" if method == "choice"
              else "v3._choose; strict occurrence threshold; no repeat-text sum",
              "threshold": THRESHOLDS[method], "ensemble": False,
              "validation_or_test_used": False, "post_hoc_tuning": False}
    run = {"schema": SCHEMA, "method": method, "seed": seed, "policy": policy,
           "layout": layout, "alignment_sha256": alignment, "sources_sha256": _sources(method),
           "runtime": _runtime(method), "prepared_assets": _assets(method)}
    scores = [None] * len(services)
    for fold in range(solution.FOLD_COUNT):
        values = _fold_scores(services, groups, folds, fold, run, cache_only=cache_only)
        positions = [i for i, assigned in enumerate(folds) if assigned == fold]
        if len(values) != len(positions):
            raise ValueError("Incomplete held fold coverage")
        for position, probabilities in zip(positions, values):
            scores[position] = probabilities
    predictions = _predictions(groups, scores, method)
    multi = [i for i, group in enumerate(groups) if len({c.text for c in group}) >= 2]
    all_positions = list(range(len(services)))
    report = {"schema": SCHEMA, "status": "complete", "scope": "Services only",
              "method": method, "seed": seed, "policy": policy,
              "provenance": {"fingerprint": _digest(run), "alignment_sha256": alignment,
                             "sources_sha256": run["sources_sha256"],
                             "runtime_sha256": _digest(run["runtime"]),
                             "assets_sha256": _digest(run["prepared_assets"]),
                             "full_train_rows": len(rows), "services_rows": len(services),
                             "clusters": len(clusters),
                             "fold_sizes": [folds.count(f) for f in range(solution.FOLD_COUNT)]},
              "metrics": {"all": _metrics(services, predictions, all_positions),
                          "multi_candidate": _metrics(services, predictions, multi)},
              "folds": [{"fold": f,
                         "all": _metrics(services, predictions, [i for i in all_positions if folds[i] == f]),
                         "multi_candidate": _metrics(services, predictions, [i for i in multi if folds[i] == f])}
                        for f in range(solution.FOLD_COUNT)]}
    multi_set = set(multi)
    outcomes = {"schema": SCHEMA, "method": method, "seed": seed,
                "fingerprint": _digest(run), "alignment_sha256": alignment,
                "fold_ids": list(folds), "clusters": clusters,
                "multi_candidate": [int(i in multi_set) for i in all_positions],
                "outcomes": [{"P": int(guess != "NONE"), "T": int(row["target"] != "NONE"),
                              "C": int(guess != "NONE" and guess == row["target"]),
                              "exact": int(guess == row["target"])}
                             for row, guess in zip(services, predictions)]}
    _json(report)
    _progress({"event": "run_complete", "method": method, "seed": seed})
    return report, outcomes


def evaluate(rows, *, method, seed=42, cache_only=False):
    """Single method/seed aggregate report; only V12 fold caches may be used."""
    return _run(list(rows), method=method, seed=seed, cache_only=cache_only)[0]


def scored_outcomes(rows, *, method, seed=42, cache_only=True):
    """Numeric paired-bootstrap input in original Services order (not a report).

    outcomes[i] contains P/T/C/exact integers. F1 = 2*sum(C)/(sum(P)+sum(T)),
    with zero for a zero denominator. Require equal alignment_sha256, fold_ids,
    clusters, multi_candidate and seed across measured/bce before pairing.
    This function never combines models or loads another method's cache.
    """
    return _run(list(rows), method=method, seed=seed, cache_only=cache_only)[1]


def _read_training():
    with v11._open_checked(ROOT / "train.csv") as stream:
        text = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        try:
            reader = csv.DictReader(text)
            if not {"chat_id", "vertical", "payload", "target"} <= set(reader.fieldnames or ()):
                raise ValueError("Require labeled training CSV fields")
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Malformed training CSV")
                solution._validate_row(row)
                rows.append(row)
            return rows
        finally:
            text.detach()  # V11 verifies the still-open original handle on exit.


def main(argv=None):
    parser = solution._SafeArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", allow_abbrev=False)
    evaluation.add_argument("--method", choices=METHODS, required=True)
    evaluation.add_argument("--seed", type=int, choices=SEEDS, default=42)
    evaluation.add_argument("--cache-only", action="store_true")
    args = parser.parse_args(argv)
    # argparse normally accepts repeated scalar options (last wins). Reject them.
    tokens = list(sys.argv[1:] if argv is None else argv)
    if any(sum(t == option or t.startswith(option + "=") for t in tokens) > 1
           for option in ("--method", "--seed")):
        parser.error("Require exactly one method and seed per run")
    if args.method == "role" and args.seed != 42:
        parser.error("role supports only seed 42")
    _offline()
    report = evaluate(_read_training(), method=args.method, seed=args.seed,
                      cache_only=args.cache_only)
    contents = _json(report) + b"\n"
    path = REPORT_DIR / f"report-{args.method}-seed-{args.seed}-{_digest(report)}.json"
    _publish(path, contents)
    print(_json({**report, "report_path": path.relative_to(ROOT).as_posix()}).decode("ascii"),
          flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError):
        print("error: evaluation failed; check local inputs/cache/dependencies",
              file=sys.stderr, flush=True)
        raise SystemExit(2)
