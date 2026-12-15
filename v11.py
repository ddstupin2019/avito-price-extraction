"""Offline train-only Services comparison, independently for seeds 42 and 137.

CLI: python -B v11.py evaluate [--cache-only]. The CLI alone reads train.csv.
Existing V10 singleton V6 caches are mandatory, read-only controls. Only V11
fold probabilities and aggregate reports are published under generated/v11/.
Path checks assume a trusted, private local workspace (not hostile concurrent
same-user writers). No trained weights, examples or predictions are reported.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import prepare_v10
import solution
import v3
import v6
import v6_base
import v10

ROOT = Path(__file__).absolute().parent
REPORT_DIR = ROOT / "generated" / "v11"
BASE_CACHE = ROOT / "generated" / "v10" / "base"
SEEDS = (42, 137)
VARIANTS = ("services_only", "general", "adapted")
SCHEMA = 1
MAX_CACHE_BYTES = 64 * 1024 * 1024
_network_guard_installed = False


def _json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("ascii")


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _progress(info):
    if not isinstance(info, dict):
        raise ValueError("Progress callback requires a dict")
    print(_json(info).decode("ascii"), file=sys.stderr, flush=True)


def _offline():
    global _network_guard_installed
    if not _network_guard_installed:
        sys.addaudithook(prepare_v10.deny_network)
        _network_guard_installed = True


def _directory(path, *, create=False, missing_ok=False):
    """Reject redirected ancestry, including junctions and UNC workspaces."""
    path = Path(path).absolute()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError("Path must stay within the local workspace")
    if path.drive.startswith("\\\\"):
        raise ValueError("Network workspaces are not supported")
    for current in (*reversed(path.parents), path):
        try:
            info = current.lstat()
        except FileNotFoundError:
            if create and (current == REPORT_DIR or REPORT_DIR in current.parents):
                current.mkdir()
                info = current.lstat()
            elif missing_ok and ROOT in current.parents:
                return False
            else:
                raise
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or current.resolve() != current):
            raise ValueError("Redirected/non-directory workspace path refused")
    return True


def _leaf(path, *, missing_ok=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or info.st_nlink != 1 or path.resolve() != path):
        raise ValueError("Linked/non-regular file refused")
    return info


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@contextmanager
def _open_checked(path):
    path = Path(path).absolute()
    _directory(path.parent)
    before = _leaf(path)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if _identity(before) != _identity(opened):
            raise ValueError("File changed while opening")
        yield stream
        _directory(path.parent)
        if (_identity(opened) != _identity(os.fstat(stream.fileno()))
                or _identity(opened) != _identity(_leaf(path))):
            raise ValueError("File changed while reading")


def _read_bytes(path, limit=MAX_CACHE_BYTES):
    with _open_checked(path) as stream:
        if os.fstat(stream.fileno()).st_size > limit:
            raise ValueError("Oversized local file")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Oversized local file")
    return data


def _file_hash(path, pin=None):
    digest = hashlib.sha256()
    with _open_checked(path) as stream:
        size = os.fstat(stream.fileno()).st_size
        if pin is not None and size != pin[0]:
            raise ValueError("Prepared asset size mismatch")
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    if pin is not None and value != pin[1]:
        raise ValueError("Prepared asset checksum mismatch")
    return value


def _publish(path, contents):
    """Atomic publication only in V11; never repair or overwrite existing files."""
    path = Path(path).absolute()
    if path.parent != REPORT_DIR:
        raise ValueError("Only direct generated/v11 outputs are allowed")
    if len(contents) > MAX_CACHE_BYTES:
        raise ValueError("Oversized V11 output")
    _directory(path.parent, create=True)
    if _leaf(path, missing_ok=True) is not None:
        if _read_bytes(path) != contents:
            raise ValueError("Existing V11 output differs; refusing overwrite")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".v11-", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        _directory(path.parent)
        _leaf(temporary)
        if _leaf(path, missing_ok=True) is not None:
            raise ValueError("Output appeared during publication")
        os.replace(temporary, path)
        if _read_bytes(path) != contents:
            raise ValueError("Published output verification failed")
    finally:
        if temporary is not None and os.path.lexists(temporary):
            _directory(temporary.parent)
            _leaf(temporary)
            temporary.unlink()


def _views(rows, groups, folds, fold):
    """Full other-fold training; held Services only, both in original order."""
    if (len(rows) != len(groups) or len(rows) != len(folds)
            or type(fold) is not int or fold not in range(5)
            or any(type(f) is not int or f not in range(5) for f in folds)):
        raise ValueError("Unaligned rows/groups/folds or invalid fold")
    train = [i for i, assigned in enumerate(folds) if assigned != fold]
    held = [i for i, assigned in enumerate(folds)
            if assigned == fold and rows[i]["vertical"] == "Services"]
    return (v10._features([rows[i] for i in train], training=True),
            v10._features([rows[i] for i in held]),
            [groups[i] for i in train], [groups[i] for i in held])


def _check(raw, groups):
    if not isinstance(raw, dict) or set(raw) != set(VARIANTS):
        raise ValueError("Expected exactly the three V11 variants")
    checked = {}
    for name in VARIANTS:
        values = raw[name]
        if not isinstance(values, list) or len(values) != len(groups):
            raise ValueError("Probability row count mismatch")
        checked[name] = []
        for probabilities, candidates in zip(values, groups):
            if not isinstance(probabilities, list) or len(probabilities) != len(candidates):
                raise ValueError("Probability candidate count mismatch")
            if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                   for p in probabilities):
                raise ValueError("Probability must be a finite number in [0,1]")
            checked[name].append([float(p) for p in probabilities])
    return checked


def _base_scores(rows, groups, folds):
    """Read only ordinary singleton caches; missing/invalid controls never fit."""
    _directory(BASE_CACHE)
    load = v6_base._load

    def checked_load(path, fingerprint, excluded, held_groups):
        if Path(path).absolute().parent != BASE_CACHE or len(excluded) != 1:
            raise ValueError("Only existing V10 singleton V6 caches are allowed")
        with _open_checked(path):
            return load(path, fingerprint, excluded, held_groups)

    # These process-local guards are intentionally not a concurrent fitting API.
    with patch.object(v6_base, "fit_predict", v10._no_fit), \
            patch.object(v6_base, "_atomic", v10._no_fit), \
            patch.object(v6_base, "_load", checked_load):
        raw = v6_base.oof(rows, groups, folds, cache_dir=BASE_CACHE)
    return v6._checked_scores(rows, groups, raw, "V11 frozen V5 OOF")


@contextmanager
def _base_identity():
    """Observe verified V6 loads without changing _base_scores' dict contract."""
    identity, fingerprints, verified_folds = {}, set(), set()
    load = v6_base._load

    def verified_load(path, fingerprint, excluded, held_groups):
        if (len(excluded) != 1 or type(excluded[0]) is not int
                or excluded[0] not in range(5) or excluded[0] in verified_folds):
            raise ValueError("Require five distinct singleton V6 folds")
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in fingerprint)):
            raise ValueError("Invalid V6 base fingerprint")
        values = load(path, fingerprint, excluded, held_groups)
        fingerprints.add(fingerprint)
        verified_folds.add(excluded[0])
        return values

    with patch.object(v6_base, "_load", verified_load):
        yield identity
    if len(fingerprints) != 1 or verified_folds != set(range(5)):
        raise ValueError("Require one verified V6 fingerprint across all five singletons")
    identity["fingerprint"] = fingerprints.pop()


def _sources():
    """Hash root-local source closure without importing the optional model."""
    pending = ["v11.py", "v11_model.py", "v11_metrics.py", "prepare_v10.py",
               "v10.py", "v6.py", *v6_base.SOURCES]
    result = {}
    while pending:
        name = pending.pop()
        if name in result:
            continue
        source = _read_bytes(ROOT / name, limit=8 * 1024 * 1024)
        result[name] = hashlib.sha256(source).hexdigest()
        if not name.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            pending.extend(n + ".py" for n in names if (ROOT / (n + ".py")).is_file())
    return result


def _device_runtime():
    """Attest the current logical CUDA device, not physical nvidia-smi index 0."""
    import torch

    # Mirror v6_base._environment, before any potentially initializing query.
    if (torch.cuda.is_initialized()
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8")):
        raise RuntimeError("CUDA was initialized without deterministic workspace")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device identity is required; no CPU fallback")

    def uuid_hex(value):
        # torch 2.7.1 returns a pybind _CUuuid, despite its str annotation.
        parsed = (UUID(bytes=bytes(value)) if isinstance(value, (bytes, bytearray))
                  else UUID(str(value).strip().removeprefix("GPU-")))
        if not parsed.int:
            raise ValueError("Missing CUDA UUID")
        return parsed.hex

    try:
        index = torch.cuda.current_device()
        if type(index) is not int or index < 0:
            raise ValueError("Invalid selected CUDA device")
        properties = torch.cuda.get_device_properties(index)
        selected_uuid = uuid_hex(properties.uuid)
        if (not isinstance(properties.name, str) or not properties.name.strip()
                or not isinstance(torch.version.cuda, str) or not torch.version.cuda.strip()):
            raise ValueError("Incomplete CUDA properties")
        # Same query as v10_strong._runtime; match UUID, never assume that CUDA
        # logical ordinals equal physical indices (CUDA_VISIBLE_DEVICES can remap).
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
            text=True, timeout=30, stderr=subprocess.DEVNULL)
        matches = []
        for record in csv.reader(output.splitlines()):
            if len(record) != 3:
                raise ValueError("Malformed device inventory")
            if uuid_hex(record[1]) == selected_uuid:
                matches.append(record[2].strip())
        if (len(matches) != 1 or not all(part.isdigit() for part in matches[0].split("."))
                or torch.cuda.current_device() != index):
            raise ValueError("Missing/ambiguous driver or selected device changed")
        return {"logical_device": index, "name": properties.name,
                "uuid_sha256": hashlib.sha256(selected_uuid.encode("ascii")).hexdigest(),
                "driver_version": matches[0], "cuda": torch.version.cuda}
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError,
            csv.Error, subprocess.SubprocessError):
        # Neither raw UUIDs nor nvidia-smi output enter reports, progress or errors.
        raise RuntimeError("Cannot verify selected CUDA device/driver identity") from None


def _runtime():
    device = _device_runtime()
    packages = {}
    for package in importlib.metadata.distributions():
        name = package.metadata["Name"]
        if name in packages:
            raise ValueError("Ambiguous installed runtime distribution")
        packages[name] = {"version": package.version, "record_sha256": hashlib.sha256(
            (package.read_text("RECORD") or "").encode()).hexdigest()}
    return {"python": sys.version, "executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(), "packages": packages, "device": device}


def _assets():
    prepare_v10.check_directory(offline=True)
    return {"checkpoint": prepare_v10.REPO, "revision": prepare_v10.REVISION,
            "files": {name: {"bytes": pin[0], "sha256": _file_hash(
                prepare_v10.DESTINATION / name, pin)} for name, pin in prepare_v10.FILES.items()},
            "preparation_sha256": _file_hash(prepare_v10.DESTINATION / prepare_v10.REPORT)}


def _read_cache(path, fingerprint, seed, fold, groups):
    if path.parent != REPORT_DIR:
        raise ValueError("Cache must be directly under generated/v11")
    if not _directory(path.parent, missing_ok=True) or _leaf(path, missing_ok=True) is None:
        return None
    try:
        saved = json.loads(_read_bytes(path), object_pairs_hook=v6_base._unique_json)
        checksum = saved.pop("sha256")
        if (set(saved) != {"schema", "fingerprint", "seed", "fold", "probabilities"}
                or type(saved["schema"]) is not int or saved["schema"] != SCHEMA
                or type(saved["seed"]) is not int or saved["seed"] != seed
                or type(saved["fold"]) is not int or saved["fold"] != fold
                or saved["fingerprint"] != fingerprint or checksum != _digest(saved)):
            raise ValueError("V11 cache fingerprint/checksum mismatch")
        return _check(saved["probabilities"], groups)
    except (AttributeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed V11 fold cache") from exc


def _fold_scores(rows, groups, folds, seed, fold, fingerprint, *, cache_only):
    train, held, train_groups, held_groups = _views(rows, groups, folds, fold)
    path = REPORT_DIR / f"seed-{seed}-fold-{fold}-{fingerprint}.json"
    values = _read_cache(path, fingerprint, seed, fold, held_groups)
    if values is None:
        if cache_only:
            raise RuntimeError(f"V11 cache miss for seed {seed}, fold {fold}; fitting disabled")
        import v11_model

        _progress({"event": "fold_started", "seed": seed, "fold": fold,
                   "train_rows": len(train), "held_services_rows": len(held)})

        def progress(info):
            if not isinstance(info, dict):
                raise ValueError("Model progress callback requires a dict")
            _progress({**info, "seed": seed, "fold": fold})

        values = _check(v11_model.fit_fold(
            train, held, train_groups, held_groups, seed=seed, progress=progress), held_groups)
        saved = {"schema": SCHEMA, "fingerprint": fingerprint, "seed": seed,
                 "fold": fold, "probabilities": values}
        _publish(path, _json({**saved, "sha256": _digest(saved)}))
        if _read_cache(path, fingerprint, seed, fold, held_groups) != values:
            raise RuntimeError("Persisted fold cache verification failed")
    _progress({"event": "fold_cache_verified", "seed": seed, "fold": fold})
    return values


def evaluate(rows, *, cache_only=False):
    """Return aggregate-only, independent-seed grouped OOF comparisons."""
    _offline()
    # Keep provider/library stdout away from the aggregate JSON, also for API use.
    with redirect_stdout(sys.stderr):
        return _evaluate(list(rows), cache_only=cache_only)


def _evaluate(rows, *, cache_only):
    import v11_metrics

    if not rows or any(not isinstance(row.get("target"), str) or not row["target"]
                       for row in rows):
        raise ValueError("evaluate requires nonempty labeled training rows")
    _directory(REPORT_DIR, missing_ok=True)
    folds = list(solution.fold_ids(rows))
    groups = v6._groups(v10._features(rows))
    v6._validate_groups(rows, groups, "V11")
    v6_base._validate(rows, groups, folds, None)
    services = [i for i, row in enumerate(rows) if row["vertical"] == "Services"]
    if not services:
        raise ValueError("evaluate requires Services rows")
    policy = {"folds": 5, "fold_assignment": "solution.fold_ids on all supplied train rows",
              "training": "all other folds, all verticals; provider owns variant filtering",
              "held": "Services only; payload and vertical; no identifiers or targets",
              "seeds": list(SEEDS), "seed_ensemble": False, "post_hoc_tuning": False,
              "validation_or_test_used": False, "v5_weights": dict(v6.V5_WEIGHTS),
              "selection_thresholds": dict(v3.THRESHOLDS), "replacement": "neural only",
              "base_cache": "generated/v10/base; existing verified singleton V6 only; no fitting"}
    provenance = {"rows": len(rows), "services_rows": len(services),
                  "fold_sizes": [folds.count(f) for f in range(5)],
                  "rows_sha256": _digest([_digest(row) for row in rows]),
                  "groups_sha256": _digest([_digest([asdict(c) for c in g]) for g in groups]),
                  "folds_sha256": _digest(folds), "sources_sha256": _sources(),
                  "runtime": _runtime(), "prepared_assets": _assets()}
    with _base_identity() as base_identity:
        ordinary = _base_scores(rows, groups, folds)
    provenance["v6_base_fingerprint"] = base_identity["fingerprint"]
    fingerprint = _digest({"schema": SCHEMA, "policy": policy, "provenance": provenance})
    service_rows = [rows[i] for i in services]
    service_groups = [groups[i] for i in services]
    service_folds = [folds[i] for i in services]
    features = v10._features(service_rows)
    scores = {name: [ordinary[name][i] for i in services] for name in v6.BASE_NAMES}
    baseline = v6._select(features, service_groups, v6._blend(scores, v6.V5_WEIGHTS))
    clusters = v10._clusters(rows, services)
    seeds = {}
    for seed in SEEDS:
        replacements = {name: [None] * len(services) for name in VARIANTS}
        for fold in range(5):
            fold_fingerprint = _digest({"run": fingerprint, "seed": seed, "fold": fold})
            values = _fold_scores(rows, groups, folds, seed, fold, fold_fingerprint,
                                  cache_only=cache_only)
            positions = [p for p, assigned in enumerate(service_folds) if assigned == fold]
            for name in VARIANTS:
                for position, probabilities in zip(positions, values[name]):
                    replacements[name][position] = probabilities
        replacements = _check(replacements, service_groups)
        predictions = {"v5": list(baseline)}
        for name in VARIANTS:
            predictions[name] = v6._select(features, service_groups, v6._blend(
                {**scores, "neural": replacements[name]}, v6.V5_WEIGHTS))
        stats = v11_metrics.summarize(service_rows, service_folds, predictions, clusters)
        if not isinstance(stats, dict):
            raise ValueError("Metrics summarize must return an aggregate dict")
        _json(stats)  # Reject non-JSON/nonfinite metric outputs before reporting.
        seeds[str(seed)] = stats
        _progress({"event": "seed_complete", "seed": seed})
    return {"schema": SCHEMA, "status": "complete", "scope": "Services; other V6 verticals frozen",
            "policy": policy, "provenance": {**provenance, "fingerprint": fingerprint},
            "seeds": seeds}


def _write_report(report):
    contents = _json(report) + b"\n"
    path = REPORT_DIR / ("report-" + hashlib.sha256(contents).hexdigest() + ".json")
    _publish(path, contents)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="fixed root train.csv only")
    evaluation.add_argument("--cache-only", action="store_true")
    args = parser.parse_args(argv)
    _offline()
    _directory(REPORT_DIR, missing_ok=True)
    with redirect_stdout(sys.stderr):
        # Check the fixed dataset path as well; no caller-supplied data paths.
        _directory(ROOT)
        _leaf(ROOT / "train.csv")
        report = evaluate(solution.read_rows(ROOT / "train.csv"), cache_only=args.cache_only)
        path = _write_report(report)
    print(_json({**report, "report_path": path.relative_to(ROOT).as_posix()}).decode("ascii"),
          flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {type(exc).__name__}; evaluation failed; check local inputs/cache/dependencies",
              file=sys.stderr, flush=True)
        raise SystemExit(2)
