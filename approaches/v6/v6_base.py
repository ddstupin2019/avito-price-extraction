"""Leakage-controlled V5 bases; no meta fitting, selection, or external data.

Offline CLI (the V5 interpreter): ``python -B -m approaches.v6.v6_base smoke``
or ``python -B -m approaches.v6.v6_base build``.
Only build reads train.csv. Caches contain probabilities and hashed provenance,
never rows, candidate text, identifiers, or supervision. None disables caching.
An outer OOF result has [] at outer rows: subset explicitly before meta training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import distribution
from itertools import combinations
from pathlib import Path

from approaches.common.paths import source_hashes, source_names
from approaches.v4 import focus
from approaches.v5 import neural
from approaches.common import solution
from approaches.v3 import v3
from approaches.v4 import v4

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "generated" / "v6" / "base"
MODELS = ("logistic", "boost", "focus", "neural")
SCHEMA = 1
SOURCES = source_names(("v6_base.py", "v3.py", "v4.py", "v5.py", "focus.py", "neural.py",
           "boost.py", "prices.py", "spans.py", "selector.py", "solution.py",
           "prepare_encoder.py", "requirements.txt", "requirements-boost.txt",
           "requirements-v5.txt"))
DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "threadpoolctl", "catboost",
                "torch", "transformers", "safetensors", "tokenizers",
                "huggingface-hub", "regex")
_observer = None


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing symlink output")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_json(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _emit(event: str, **values) -> None:
    if _observer is not None:
        _observer({"event": event, **values})


def _features(rows, *, training=False):
    # Whitelist, rather than blacklist, also removes unexpected ID/target aliases.
    result = []
    for row in rows:
        clean = {key: row[key] for key in ("payload", "vertical")}
        if training:
            target = row.get("target")
            if not isinstance(target, str) or not target:
                raise ValueError("Training rows need nonempty string targets")
            clean["target"] = target
        result.append(clean)
    return result


def _groups(rows, groups) -> None:
    if len(rows) != len(groups):
        raise ValueError("Rows and candidate groups must have equal lengths")
    for row, group in zip(rows, groups):
        messages = json.loads(row["payload"])
        seen = set()
        for candidate in group:
            key = (candidate.index, candidate.start, candidate.end)
            if key in seen:
                raise ValueError("Duplicate candidate span")
            seen.add(key)
            if (not 0 <= candidate.index < len(messages)
                    or not 0 <= candidate.start < candidate.end <= len(messages[candidate.index]["text"])
                    or messages[candidate.index]["text"][candidate.start:candidate.end] != candidate.text
                    or not math.isfinite(candidate.value)
                    or not math.isfinite(candidate.confidence)):
                raise ValueError("Invalid candidate metadata or offsets")


def _checked(probabilities, groups):
    if set(probabilities) != set(MODELS):
        raise ValueError("Expected exactly the four V5 bases")
    result = {}
    for name in MODELS:
        values = probabilities[name]
        if len(values) != len(groups):
            raise ValueError(f"{name}: row count mismatch")
        converted = []
        for group, values_row in zip(groups, values):
            if len(group) != len(values_row):
                raise ValueError(f"{name}: candidate count mismatch")
            numbers = [float(p) for p in values_row]
            if any(not math.isfinite(p) or not 0 <= p <= 1 for p in numbers):
                raise ValueError(f"{name}: probability outside finite [0,1]")
            converted.append(numbers)
        result[name] = converted
    return result


def fit_predict(train_rows, rows, train_candidates, candidates) -> dict[str, list[list[float]]]:
    """Fit four independent bases on full supplied train, infer in input order.

    Held rows passed to EVERY model contain only payload/vertical. Training IDs
    are also removed. Inputs/candidates are neither mutated nor persisted.
    Empty candidate groups stay empty; empty training uses existing constants.
    """
    _groups(train_rows, train_candidates)
    _groups(rows, candidates)
    train = _features(train_rows, training=True)
    held = _features(rows)
    result = {}
    started = time.perf_counter()
    raw = v3._fit_fold(train, held, train_candidates, candidates, True)
    result.update({name: raw[name] for name in ("logistic", "boost")})
    _emit("model_done", model="logistic+boost", seconds=time.perf_counter() - started)
    for name, predictor in (("focus", focus.fit_predict), ("neural", neural.fit_predict)):
        started = time.perf_counter()
        result[name] = predictor(train, held, train_candidates, candidates)
        _emit("model_done", model=name, seconds=time.perf_counter() - started)
    return _checked(result, candidates)


def _validate(rows, groups, folds, outer):
    _groups(rows, groups)
    if len(rows) != len(folds):
        raise ValueError("Rows, groups and folds must align")
    if (any(type(f) is not int for f in folds) or set(folds) != set(range(5))
            or (outer is not None and (type(outer) is not int or outer not in range(5)))):
        raise ValueError("Require five nonempty folds 0..4 and outer None or 0..4")
    _features(rows, training=True)
    # Check ID/payload connectivity, including transitive links, without using
    # targets as features or accepting duplicate groups across held/train folds.
    ids, payloads = {}, {}
    for row, fold in zip(rows, folds):
        for mapping, key in ((ids, row["chat_id"]),
                             (payloads, solution._normalized_payload(row))):
            if key in mapping and mapping[key] != fold:
                raise ValueError("ID/payload-connected rows cross folds")
            mapping[key] = fold


def _environment():
    import torch

    from approaches.v5 import prepare_encoder

    # Device identity lookup may initialize CUDA; establish the existing neural
    # workspace policy BEFORE that, also for callers using oof directly.
    if (torch.cuda.is_initialized()
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8")):
        raise RuntimeError("CUDA was initialized without deterministic workspace")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    prepare_encoder.check_directory(offline=True)
    encoder = {}
    for name, (size, digest) in prepare_encoder.FILES.items():
        prepare_encoder.verify_file(neural.ASSETS / name, size, digest)
        encoder[name] = digest
    prepare_encoder.validate_assets()
    dependencies = {}
    for name in DEPENDENCIES:
        package = distribution(name)
        dependencies[name] = {"version": package.version,
                              "record_sha256": hashlib.sha256(
                                  (package.read_text("RECORD") or "").encode()).hexdigest()}
    return {"python": sys.version, "platform": platform.platform(),
            "sources": source_hashes(SOURCES, root=ROOT),
            "dependencies": dependencies, "encoder": encoder,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "neural_settings": neural.SETTINGS}


def _fingerprint(rows, groups, folds, environment):
    # Hash each row/group separately to bound transient serialization memory.
    return _digest({"schema": SCHEMA, "environment": environment,
                    "rows": [_digest(row) for row in rows],
                    "groups": [_digest([asdict(c) for c in group]) for group in groups],
                    "folds": list(folds)})


def _cache_path(cache_dir: Path, fingerprint, excluded):
    return cache_dir / (fingerprint + "-held-" + "-".join(map(str, excluded)) + ".json")


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate cache JSON key")
        result[key] = value
    return result


def _load(path, fingerprint, excluded, held_groups):
    if path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Refusing unsafe/oversized cache")
    try:
        saved = json.loads(path.read_bytes(), object_pairs_hook=_unique_json)
        checksum = saved.pop("sha256")
        if (set(saved) != {"schema", "fingerprint", "excluded", "probabilities"}
                or saved["schema"] != SCHEMA or saved["fingerprint"] != fingerprint
                or saved["excluded"] != list(excluded) or checksum != _digest(saved)):
            raise ValueError("Cache fingerprint/integrity mismatch")
        return _checked(saved["probabilities"], held_groups)
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed probability cache") from exc


def _get_fit(rows, groups, folds, excluded, cache_dir, fingerprint):
    excluded = tuple(sorted(excluded))
    if len(set(excluded)) != len(excluded) or len(excluded) not in (1, 2):
        raise ValueError("Held folds must be a singleton or unique pair")
    train_idx = [i for i, f in enumerate(folds) if f not in excluded]
    held_idx = [i for i, f in enumerate(folds) if f in excluded]
    if (not train_idx or not held_idx or set(train_idx) & set(held_idx)
            or len(set(held_idx)) != len(held_idx)
            or len(train_idx) + len(held_idx) != len(rows)):
        raise ValueError("Invalid disjoint held/train coverage")
    held_groups = [groups[i] for i in held_idx]
    path = _cache_path(cache_dir, fingerprint, excluded) if cache_dir is not None else None
    if path is not None and path.exists():
        result = _load(path, fingerprint, excluded, held_groups)
        _emit("cache_verified", excluded=list(excluded))
    else:
        started = time.perf_counter()
        _emit("fit_started", excluded=list(excluded), train_rows=len(train_idx), held_rows=len(held_idx))
        result = fit_predict([rows[i] for i in train_idx], [rows[i] for i in held_idx],
                             [groups[i] for i in train_idx], held_groups)
        if path is not None:
            saved = {"schema": SCHEMA, "fingerprint": fingerprint,
                     "excluded": list(excluded), "probabilities": result}
            _atomic(path, {**saved, "sha256": _digest(saved)})
            _load(path, fingerprint, excluded, held_groups)
        _emit("fit_complete", excluded=list(excluded), seconds=time.perf_counter() - started)
    return held_idx, result


def _assemble(rows, groups, folds, outer, cache_dir, fingerprint):
    result = {name: [[] for _ in rows] for name in MODELS}
    covered = set()
    for inner in range(5):
        if inner == outer:
            continue
        excluded = (inner,) if outer is None else tuple(sorted((outer, inner)))
        indexes, predicted = _get_fit(rows, groups, folds, excluded, cache_dir, fingerprint)
        for position, index in enumerate(indexes):
            if folds[index] == outer:
                continue
            if index in covered or folds[index] != inner:
                raise ValueError("Nonunique or misaligned held coverage")
            covered.add(index)
            for name in MODELS:
                result[name][index] = predicted[name][position]
    wanted = {i for i, f in enumerate(folds) if f != outer}
    if covered != wanted:
        raise ValueError("Incomplete held coverage")
    _checked({name: [result[name][i] for i in sorted(wanted)] for name in MODELS},
             [groups[i] for i in sorted(wanted)])
    return result


def oof(rows, groups, folds, *, outer=None, cache_dir=None) -> dict[str, list[list[float]]]:
    """Dataset-order ordinary five-fold or outer-excluded inner OOF.

    Canonical unordered pairs predict BOTH excluded folds with one fit. Reversed
    pairs share disk cache when an explicit Path is supplied. No cache reads or
    writes (nor asset fingerprinting) occur with cache_dir=None.
    """
    if cache_dir is not None and not isinstance(cache_dir, Path):
        raise TypeError("cache_dir must be an explicit Path or None")
    _validate(rows, groups, folds, outer)
    fingerprint = (_fingerprint(rows, groups, folds, _environment())
                   if cache_dir is not None else None)
    return _assemble(rows, groups, folds, outer, cache_dir, fingerprint)


def _scores(rows, groups, probabilities):
    # Frozen V5 only, not a learned/selected meta model.
    combined = [[0.125 * a + 0.125 * b + 0.25 * c + 0.5 * d
                 for a, b, c, d in zip(*parts)]
                for parts in zip(*(probabilities[name] for name in MODELS))]
    scores = {name: solution.score(rows, v3._convert(rows, groups, values, v3.THRESHOLDS))
              for name, values in (*probabilities.items(), ("v5_frozen", combined))}
    return {"scores": scores, "known_v5_macro": 0.828840,
            "v5_delta": scores["v5_frozen"]["macro"] - 0.828840}


def build():
    """Resume verified singleton/pair caches; write aggregate evidence only."""
    global _observer
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
                 "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    BASE.mkdir(parents=True, exist_ok=True)
    lock = BASE / "build.lock"
    # Exclusive PID lock prevents accidental duplicate CUDA jobs, including on
    # timeout/resume. A crashed process leaves its lock for explicit inspection.
    with lock.open("x", encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    started = time.perf_counter()
    events = []
    completed = set()
    report = None

    def observe(event):
        event = {"elapsed_seconds": time.perf_counter() - started, **event}
        events.append(event)
        state = {"pid": os.getpid(), "events": events}
        _atomic(BASE / "progress.json", state)
        # Preserve timing evidence across later resumptions, not just live state.
        _atomic(BASE / f"progress-{os.getpid()}.json", state)
        if event["event"] in ("fit_complete", "cache_verified"):
            completed.add(tuple(event["excluded"]))
            if report is not None:
                report.update(complete_fits=len(completed), seconds=event["elapsed_seconds"])
                _atomic(BASE / "summary.json", report)
        print(json.dumps(event, sort_keys=True), flush=True)

    _observer = observe
    try:
        observe({"event": "build_started"})
        environment = _environment()
        if environment["gpu"] is None:
            raise RuntimeError("Real build requires CUDA")
        rows = solution.read_rows(ROOT / "train.csv")
        folds = solution.fold_ids(rows)
        groups = v4._prepare(_features(rows))
        _validate(rows, groups, folds, None)
        fingerprint = _fingerprint(rows, groups, folds, environment)
        report = {"fingerprint": fingerprint, "environment": environment,
                  "rows": len(rows), "candidates": sum(map(len, groups)),
                  "fold_sizes": [folds.count(f) for f in range(5)],
                  "status": "running", "complete_fits": 0}
        _atomic(BASE / "summary.json", report)
        ordinary = _assemble(rows, groups, folds, None, BASE, fingerprint)
        report.update(_scores(rows, groups, ordinary))
        report["complete_fits"] = 5
        _atomic(BASE / "summary.json", report)
        observe({"event": "ordinary_oof_scored", **report["scores"]["v5_frozen"],
                 "known_v5_macro": 0.828840, "delta": report["v5_delta"]})
        for pair in combinations(range(5), 2):
            _get_fit(rows, groups, folds, pair, BASE, fingerprint)
            report["seconds"] = time.perf_counter() - started
            _atomic(BASE / "summary.json", report)
        # Verify all 15 persisted fits and all five dataset-order inner views.
        for outer in range(5):
            inner = _assemble(rows, groups, folds, outer, BASE, fingerprint)
            if any(inner[name][i] for name in MODELS for i, f in enumerate(folds) if f == outer):
                raise ValueError("Outer rows must be empty placeholders")
        if _fingerprint(rows, groups, folds, _environment()) != fingerprint:
            raise ValueError("Sources/assets/runtime changed during build")
        report.update(status="verified_complete", seconds=time.perf_counter() - started,
                      verified_fits=15, verified_inner_views=5)
        _atomic(BASE / "summary.json", report)
        observe({"event": "build_complete", "seconds": report["seconds"], "verified_fits": 15})
        return 0
    except BaseException as exc:
        if report is not None:
            report.update(status="stopped", error_type=type(exc).__name__,
                          seconds=time.perf_counter() - started)
            _atomic(BASE / "summary.json", report)
        observe({"event": "build_stopped", "error_type": type(exc).__name__})
        raise
    finally:
        _observer = None
        lock.unlink(missing_ok=True)


def smoke():
    """CPU synthetic contract checks, including pair reuse and corrupt caches."""
    from dataclasses import replace
    from unittest.mock import patch

    rows = []
    for i in range(15):
        text = f"Готов купить за {1000 + i} рублей, пример {chr(1072 + i)}"
        if i >= 10:
            text = "Здравствуйте, пример " + chr(1072 + i)
        rows.append({"chat_id": f"synthetic-{i}", "payload": json.dumps([
            {"text": text, "side": False}], ensure_ascii=False), "vertical": "Goods",
            "target": str(1000 + i) if i < 5 else "NONE"})
    groups = v4._prepare(_features(rows))
    for i in range(5):
        assert groups[i]
        rows[i]["target"] = groups[i][0].text
    folds = [i % 5 for i in range(15)]
    _validate(rows, groups, folds, None)
    # Actual logistic/boost/focus mixed-class training on CPU; neural's actual
    # zero/one-class paths are tested separately without initializing CUDA.
    assert {int(c.text == r["target"]) for r, g in zip(rows[:8], groups[:8]) for c in g} == {0, 1}
    assert all(not g for g in groups[10:])
    with patch.object(neural, "fit_predict", return_value=[[0.0] * len(g) for g in groups[8:]]):
        actual = fit_predict(rows[:8], rows[8:], groups[:8], groups[8:])
        _checked(actual, groups[8:])
    constant = fit_predict(rows[5:], rows[:5], groups[5:], groups[:5])
    assert all(p == 0 for values in constant.values() for group in values for p in group)
    assert fit_predict([], [], [], []) == {name: [] for name in MODELS}

    calls = []
    lookup = {row["payload"]: i for i, row in enumerate(rows)}

    def stub(train, held, train_groups, held_groups):
        assert all(set(r) == {"payload", "vertical", "target"} for r in train)
        assert all(set(r) == {"payload", "vertical"} for r in held)
        train_idx = {lookup[r["payload"]] for r in train}
        held_idx = [lookup[r["payload"]] for r in held]
        excluded = tuple(sorted({folds[i] for i in held_idx}))
        assert train_idx == {i for i, f in enumerate(folds) if f not in excluded}
        assert held_idx == [i for i, f in enumerate(folds) if f in excluded]
        calls.append(excluded)
        value = (sum(excluded) + 1) / 10
        return [[value] * len(g) for g in held_groups]

    def v3_stub(*args):
        values = stub(*args[:4])
        return {"logistic": values, "boost": values, "blend": values}

    def rejected(function, *args, **kwargs):
        try:
            function(*args, **kwargs)
        except (ValueError, TypeError):
            return
        raise AssertionError("Expected invalid input/cache to be rejected")

    BASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BASE, prefix="smoke-") as temporary:
        cache = Path(temporary)
        # The synthetic environment avoids loading encoder/CUDA for CPU tests.
        with patch.object(v3, "_fit_fold", side_effect=v3_stub), \
                patch.object(focus, "fit_predict", side_effect=stub), \
                patch.object(neural, "fit_predict", side_effect=stub), \
                patch(__name__ + "._environment", return_value={"synthetic": 1}):
            original = _json(rows)
            ordinary = oof(rows, groups, folds, cache_dir=cache)
            for outer in range(5):
                result = oof(rows, groups, folds, outer=outer, cache_dir=cache)
                for name in MODELS:
                    for i, f in enumerate(folds):
                        expected = [] if f == outer else [(outer + f + 1) / 10] * len(groups[i])
                        assert result[name][i] == expected
            assert len(calls) == 45 and len(set(calls)) == 15
            assert len(list(cache.glob("*.json"))) == 15
            assert oof(rows, groups, folds, cache_dir=cache) == ordinary
            assert len(calls) == 45 and _json(rows) == original
            calls.clear()
            oof(rows, groups, folds)  # None really disables cache.
            assert len(calls) == 15
            fp = _fingerprint(rows, groups, folds, {"synthetic": 1})
            assert fp != _fingerprint(rows, groups, folds, {"synthetic": 2})
            for key, value in (("target", "changed"), ("payload", "changed"), ("chat_id", "changed")):
                altered = [dict(r) for r in rows]
                altered[0][key] = value
                assert fp != _fingerprint(altered, groups, folds, {"synthetic": 1})
            assert fp != _fingerprint(rows[::-1], groups[::-1], folds[::-1], {"synthetic": 1})
            assert fp != _fingerprint(rows, groups, folds[::-1], {"synthetic": 1})
            altered = [list(g) for g in groups]
            altered[0][0] = replace(groups[0][0], confidence=groups[0][0].confidence + 0.01)
            assert fp != _fingerprint(rows, altered, folds, {"synthetic": 1})
            path = _cache_path(cache, fp, (0,))
            saved = json.loads(path.read_bytes())
            saved["probabilities"]["logistic"][0][0] = 0.987
            _atomic(path, saved)
            rejected(oof, rows, groups, folds, cache_dir=cache)
            rejected(oof, rows, groups, folds[:-1])
            rejected(oof, rows, groups, [0] * 15)
            rejected(oof, rows, groups, folds, outer=True)
            rejected(oof, rows, groups, folds, cache_dir="implicit")
            rejected(_checked, {name: [[float("nan")]] for name in MODELS}, [[1]])
            rejected(_checked, {name: [[1.1]] for name in MODELS}, [[1]])
            rejected(_checked, {name: [] for name in MODELS}, [[1]])
            bad_rows = [dict(r) for r in rows]
            bad_rows[1]["chat_id"] = rows[0]["chat_id"]
            rejected(oof, bad_rows, groups, folds)
            bad_groups = [list(g) for g in groups]
            bad_groups[0].append(bad_groups[0][0])
            rejected(oof, rows, bad_groups, folds)
    result = {"status": "passed", "device": "CPU", "unique_exclusion_fits": 15,
              "pair_reuse": True, "held_fields_whitelisted": True,
              "actual_cpu_models": ["logistic", "boost", "focus"],
              "neural": "actual constant paths; nonconstant mocked (CUDA-only)",
              "integrity_and_alignment_rejection": True}
    _atomic(BASE / "smoke.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "build"))
    args = parser.parse_args(argv)
    if not sys.dont_write_bytecode:
        parser.error("Use Python -B to avoid incidental bytecode files")
    return smoke() if args.command == "smoke" else build()


if __name__ == "__main__":
    raise SystemExit(main())
