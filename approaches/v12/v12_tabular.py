"""One fixed CPU CatBoost Services classifier, evaluated once per full-train fold.

Run only after synthetic tests: python -B -m approaches.v12.v12_tabular evaluate
No score/model cache, validation set, early stopping, search, or other model.
Only main reads train.csv and writes aggregate JSON under generated/v12/tabular.
Imports are inert: even numerical libraries are imported only inside functions.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
import re
import stat
import sys
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "generated" / "v12" / "tabular"
SEED = 42
THREADS = 2
THRESHOLD = 0.33
# Predeclared before any dataset access. Not exposed as CLI tuning options.
PARAMETERS = {
    "iterations": 600, "depth": 6, "learning_rate": 0.05,
    "loss_function": "Logloss", "l2_leaf_reg": 5.0,
    "random_seed": SEED, "thread_count": THREADS, "task_type": "CPU",
    "allow_writing_files": False, "save_snapshot": False,
    "use_best_model": False, "verbose": False,
}
_ENV = {
    "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
    "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
}
_DIMENSION = re.compile(
    r"\d+(?:[.,]\d+)?\s*[xх×*]\s*\d+(?:[.,]\d+)?", re.I)
_CLOCK = re.compile(r"(?<!\d)\d{1,2}[:.]\d{2}(?!\d)")
_DATE = re.compile(r"(?<!\d)\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?(?!\d)")
_QUANTITIES = {
    "dimension": re.compile(r"^\s*(?:мм|см|км|кв\.?\s*м|м[²2³3]?|метр\w*)(?!\w)", re.I),
    "time": re.compile(r"^\s*(?:час\w*|ч\.?|мин\w*|сек\w*|день|дня|дней|сут\w*|недел\w*|месяц\w*|год\w*|лет)(?!\w)", re.I),
    "units": re.compile(r"^\s*(?:шт\.?|штук\w*|чел\.?|человек\w*|страниц\w*|лист\w*|точ\w*|окон|двер\w*|розет\w*|кг|литр\w*)(?!\w)", re.I),
    "percent": re.compile(r"^\s*(?:%|процент\w*)", re.I),
}
_CUES = {
    "budget": re.compile(r"бюджет\w*|рассчитыва\w*|улож\w*|потолок|максим\w*|не\s+(?:дороже|больше|выше)", re.I),
    "total": re.compile(r"итого|всего|общ\w*\s+(?:сумм|стоим|цен)|за\s+(?:вс[еёю]|работ\w*|заказ\w*)|под\s+ключ", re.I),
    "labor": re.compile(r"работ\w*|монтаж\w*|ремонт\w*|установ\w*|сдела\w*|услуг\w*", re.I),
    "materials": re.compile(r"материал\w*|расходник\w*|запчаст\w*", re.I),
    "deposit": re.compile(r"аванс\w*|предоплат\w*|залог\w*", re.I),
    "rate": re.compile(r"(?:/|\bза\s+|\bв\s+)(?:час\w*|день|сут\w*|м[²2]?\b|метр\w*|шт\w*|человек\w*|выезд\w*|сеанс\w*)", re.I),
    "schedule": re.compile(r"завтра|сегодня|приед\w*|начал\w*|врем\w*|срок\w*|к\s+\d|в\s+\d", re.I),
    "question": re.compile(r"сколько|стоим\w*|поч[её]м|стоит|цен\w*|\?", re.I),
}


@contextmanager
def cpu_runtime():
    """Set limits before lazy imports; never initialize an accelerator."""
    saved = {key: os.environ.get(key) for key in _ENV}
    try:
        os.environ.update(_ENV)
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=THREADS):
            yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _validate(rows, groups):
    if len(rows) != len(groups) or any(row.get("vertical") != "Services" for row in rows):
        raise ValueError("Require aligned Services rows and groups")
    from approaches.v6 import v6

    v6._validate_groups(rows, groups, "tabular")


def _signed_ratio(value, reference):
    return max(-10.0, min(10.0, math.log((max(value, 0) + 1) / (max(reference, 0) + 1))))


def _service_features(messages, group, candidate, seller_amounts):
    """Fixed, source-local numeric cues, without targets, IDs or learned scores."""
    text = messages[candidate.index]["text"]
    others = [c for c in group if c.index == candidate.index
              and (c.end <= candidate.start or c.start >= candidate.end)]
    lo = max([max(0, candidate.start - 75)] + [c.end for c in others if c.end <= candidate.start])
    hi = min([min(len(text), candidate.end + 75)] + [c.start for c in others if c.start >= candidate.end])
    left, right = text[lo:candidate.start], text[candidate.end:hi]
    near = left + " @ " + right
    result = {}
    for name, pattern in _QUANTITIES.items():
        result["service:quantity_" + name] = float(bool(pattern.match(right)))
    for name, pattern in (("dimension", _DIMENSION), ("clock", _CLOCK), ("date", _DATE)):
        result["service:inside_" + name] = float(any(
            match.start() < candidate.end and candidate.start < match.end()
            for match in pattern.finditer(text)))
    for name, pattern in _CUES.items():
        result["service:" + name + "_left"] = float(bool(pattern.search(left)))
        result["service:" + name + "_right"] = float(bool(pattern.search(right)))
    result["service:buyer_messages"] = math.log1p(sum(m["side"] is False for m in messages))
    result["service:seller_messages"] = math.log1p(sum(m["side"] is True for m in messages))
    result["service:distinct_texts"] = math.log1p(len({c.text for c in group}))
    result["service:repeats"] = math.log1p(sum(c.text == candidate.text for c in group))
    previous = next((i for i in range(candidate.index - 1, -1, -1)
                     if messages[i]["side"] is True), None)
    following = next((i for i in range(candidate.index + 1, len(messages))
                      if messages[i]["side"] is True), None)
    for role, index in (("previous", previous), ("next", following)):
        seller_text = messages[index]["text"] if index is not None else ""
        values = seller_amounts.get(index, ())
        nearest = min(values, key=lambda c: abs(_signed_ratio(candidate.value, c.value))) if values else None
        prefix = "service:seller_" + role + "_"
        result[prefix + "distance"] = min(abs(index - candidate.index), 50) if index is not None else 51
        result[prefix + "amount_count"] = math.log1p(len(values))
        result[prefix + "nearest_log_ratio"] = _signed_ratio(candidate.value, nearest.value) if nearest else 0.0
        result[prefix + "lower"] = float(nearest is not None and candidate.value < nearest.value)
        for name in ("rate", "total", "materials", "labor", "question"):
            result[prefix + name] = float(bool(_CUES[name].search(seller_text)))
    result["service:budget_without_quantity"] = float(bool(_CUES["budget"].search(near))
        and not any(result["service:quantity_" + name] for name in _QUANTITIES))
    return result


def _features(rows, groups):
    _validate(rows, groups)
    from approaches.v1 import prices
    from approaches.v12 import v12_role

    # Keep only item[2]: no sparse lexical model and no role-model predictions.
    role = v12_role._prepare(rows, groups)
    result = []
    for row, group in zip(rows, groups):
        if not group:
            continue
        messages = json.loads(row["payload"])
        seller_amounts = {i: prices.candidates([{"side": False, "text": m["text"]}], "Services")
                          for i, m in enumerate(messages) if m["side"] is True}
        for candidate in group:
            features = dict(role[len(result)][2])
            features.update(_service_features(messages, group, candidate, seller_amounts))
            if any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in features.values()):
                raise ValueError("Numeric finite features required")
            result.append(features)
    if len(result) != len(role):
        raise ValueError("Feature alignment mismatch")
    return result


def _labels(rows, groups):
    _validate(rows, groups)
    labels = []
    for row, group in zip(rows, groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("Training targets must be nonempty strings")
        labels.extend(int(candidate.text == target) for candidate in group)
    if set(labels) != {0, 1}:
        raise ValueError("Require both training occurrence classes; no fallback fit")
    return labels


def _matrix(features, names):
    import numpy as np

    return np.asarray([[item.get(name, 0.0) for name in names] for item in features], dtype=np.float32)


def fit_predict(train_rows, rows, train_groups, groups):
    """Exactly one fit; held features use a training-only numeric column schema."""
    _validate(rows, groups)  # Deliberately never check/access held labels or IDs.
    labels = _labels(train_rows, train_groups)
    with cpu_runtime(), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from catboost import CatBoostClassifier

        train = _features(train_rows, train_groups)
        names = sorted({name for item in train for name in item})
        model = CatBoostClassifier(**PARAMETERS)
        model.fit(_matrix(train, names), labels)  # No eval_set or fit-time overrides.
        held = _features(rows, groups)
        flat = ([float(p) for p in model.predict_proba(_matrix(held, names), thread_count=THREADS)[:, 1]]
                if held else [])
    result, offset = [], 0
    for group in groups:
        result.append(flat[offset:offset + len(group)])
        offset += len(group)
    from approaches.v12 import v12

    return v12._checked(groups, result)


def _metrics(rows, predictions, positions):
    from approaches.common import solution
    from approaches.v11 import v11_metrics

    selected = [rows[i] for i in positions]
    guesses = [predictions[i] for i in positions]
    counts = v11_metrics._counts(selected, guesses)
    if counts["f1"] != solution.score(selected, guesses)["Services"]:
        raise ValueError("Exact-text metric mismatch")
    exact = sum(row["target"] == guess for row, guess in zip(selected, guesses))
    return {"rows": len(positions), **counts, "exact": exact,
            "exact_accuracy": exact / len(positions) if positions else 0.0,
            "TN": len(positions) - counts["T"] - counts["FP"]}


def evaluate(rows, *, progress=None):
    """Fresh five-fold evaluation, returning aggregate metrics only (no caches)."""
    with cpu_runtime():
        from approaches.common import solution
        from approaches.v12 import v12

        services, groups, folds, _clusters = v12.split(rows)
        if solution.FOLD_COUNT != 5 or not services:
            raise ValueError("Require Services and exactly five folds")
        # Validate all folds before starting the first irreversible fit.
        for fold in range(5):
            train, held, train_groups, held_groups = v12.views(services, groups, folds, fold)
            if not held:
                raise ValueError("Every fold must have held Services rows")
            _labels(train, train_groups)
            _validate(held, held_groups)
        predictions = [None] * len(services)
        fold_reports = []
        multi = [i for i, group in enumerate(groups) if len({c.text for c in group}) >= 2]
        for fold in range(5):
            train, held, train_groups, held_groups = v12.views(services, groups, folds, fold)
            started = time.monotonic()
            if progress:
                progress({"event": "fold_started", "fold": fold, "fit_calls": 0,
                          "train_rows": len(train), "held_rows": len(held)})
            scores = fit_predict(train, held, train_groups, held_groups)
            guesses = v12.select(held_groups, scores, THRESHOLD)
            positions = [i for i, assigned in enumerate(folds) if assigned == fold]
            if len(guesses) != len(positions):
                raise ValueError("Incomplete held predictions")
            for i, guess in zip(positions, guesses):
                predictions[i] = guess
            item = {"fold": fold, "fit_calls": 1, "train_rows": len(train),
                    "train_candidates": sum(map(len, train_groups)),
                    "held_candidates": sum(map(len, held_groups)),
                    "seconds": time.monotonic() - started,
                    "all": _metrics(services, predictions, positions),
                    "multi_candidate": _metrics(services, predictions, [i for i in multi if folds[i] == fold])}
            fold_reports.append(item)
            if progress:
                progress({"event": "fold_complete", **item})
        if any(guess is None for guess in predictions):
            raise ValueError("Incomplete OOF coverage")
        return {"schema": 1, "status": "complete", "method": "catboost_tabular",
                "scope": "Services only", "seed": SEED, "threshold": THRESHOLD,
                "parameters": dict(PARAMETERS), "fit_calls": 5,
                "policy": {"folds": "v12.split on full train.csv; v12.views whitelists",
                           "selection": "v12.select; strict probability > 0.33; no text summation",
                           "features": "v12_role._prepare numeric item[2] + fixed service/seller cues",
                           "held": "payload and vertical only; no target or identifier",
                           "multi_candidate": ">=2 distinct exact candidate texts",
                           "cache": False, "model_writes": False, "tuning": False,
                           "other_models_or_seeds": False, "validation_or_test_used": False},
                "full_train_rows": len(rows), "services_rows": len(services),
                "metrics": {"all": _metrics(services, predictions, list(range(len(services)))),
                            "multi_candidate": _metrics(services, predictions, multi)},
                "folds": fold_reports}


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def _output_directory():
    if OUTPUT != ROOT / "generated" / "v12" / "tabular":
        raise ValueError("Output scope changed")
    for path in (ROOT / "generated", ROOT / "generated" / "v12"):
        if not path.is_dir() or path.resolve() != path:
            raise ValueError("Require unredirected existing generated/v12 parent")
    if not OUTPUT.exists():
        OUTPUT.mkdir()
    info = OUTPUT.lstat()
    if (not stat.S_ISDIR(info.st_mode) or OUTPUT.resolve() != OUTPUT
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("Redirected output refused")


def _audit(event, args):
    """CLI-only guard: no networking, subprocesses, private data or other writes."""
    if event.startswith("socket.") and event not in {"socket.__new__"}:
        raise PermissionError("Network disabled")
    if event in {"subprocess.Popen", "os.system"}:
        raise PermissionError("Child processes disabled")
    if event != "open" or isinstance(args[0], int):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    mode, flags = args[1:3]
    writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
        isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    if writing and (path.parent != OUTPUT or path.name not in {"started.json", "progress.jsonl", "report.json"}):
        raise PermissionError("Write outside aggregate output scope")
    if not writing:
        if path.suffix.casefold() == ".csv" and path != ROOT / "train.csv":
            raise PermissionError("Only train.csv is permitted")
        if ROOT / "generated" in path.parents:
            raise PermissionError("Generated data/cache reads disabled")


def _sources():
    from approaches.common.paths import source_hashes

    return source_hashes(("v12_tabular.py", "tests/test_v12_tabular.py", "v12.py", "v12_role.py",
                          "solution.py", "v6.py", "spans.py", "prices.py", "v7_features.py", "focus.py"),
                          root=ROOT, exclude=("v12_neural.py",))


def _load_dependencies():
    """Preload runtime code/metadata before denying all generated-file reads.

    The active interpreter's site-packages may live in a generated directory. Keep
    _audit strict rather than granting an exception to generated directories.
    This runs only inside main's CPU limits, before any dataset or output IO.
    """
    for name in ("catboost", "numpy", "approaches.v12.v12",
                 "approaches.v12.v12_role", "approaches.common.paths"):
        importlib.import_module(name)
    return {name: importlib.metadata.version(name)
            for name in ("catboost", "numpy", "threadpoolctl")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("evaluate",))
    parser.parse_args(argv)
    sys.dont_write_bytecode = True
    with cpu_runtime():
        packages = _load_dependencies()
        sys.addaudithook(_audit)
        from approaches.v12 import v12

        _output_directory()
        # Exclusive marker: a partial or completed real-data run cannot silently refit.
        with (OUTPUT / "started.json").open("x", encoding="ascii") as stream:
            stream.write(_json({"schema": 1, "parameters": PARAMETERS, "threshold": THRESHOLD,
                                "policy": "one fresh run; never resume/refit or load scores"}) + "\n")
        with (OUTPUT / "progress.jsonl").open("x", encoding="ascii") as log:
            def progress(info):
                line = _json(info)
                log.write(line + "\n")
                log.flush()
                print(line, file=sys.stderr, flush=True)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rows = v12._read_training()  # The only dataset read in this module.
            report = evaluate(rows, progress=progress)
        report["provenance"] = {
            "sources_sha256": _sources(),
            "training_sha256": hashlib.sha256(_json(rows).encode("ascii")).hexdigest(),
            "packages": packages,
        }
        with (OUTPUT / "report.json").open("x", encoding="ascii") as stream:
            stream.write(_json(report) + "\n")
        print(_json(report), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("error: tabular run failed; no automatic retry/refit; inspect aggregate progress", file=sys.stderr)
        raise SystemExit(2)
