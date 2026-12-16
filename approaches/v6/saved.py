"""Persist and apply the V6 Hybrid recipe to trusted local bundles only.

Checksums detect accidental corruption, not malicious bundles. Never load a
bundle obtained from an untrusted source. Training data and OOF scores are not
stored; fitted text vocabularies can nevertheless contain training-derived text.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path


_PACKAGES = ("numpy", "scipy", "scikit-learn", "threadpoolctl", "catboost",
             "torch", "transformers", "safetensors", "tokenizers", "huggingface-hub", "regex")
_RECIPE = "v6-hybrid-v5-weighted-services-gate-elsewhere-5fold-v1"
_ARTIFACTS = {"state.json.gz", "boost.cbm", "neural.safetensors"}


def _environment():
    return {"python": platform.python_version(),
            "packages": {name: version(name) for name in _PACKAGES}}


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _json(data):
    return json.dumps(data, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _load_json(data):
    return json.loads(data, object_pairs_hook=_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("invalid JSON number")))


def _features(rows, *, training=False):
    result = []
    for row in rows:
        clean = {key: row[key] for key in ("payload", "vertical")}
        if training:
            target = row.get("target")
            if not isinstance(target, str) or not target.strip():
                raise ValueError("training rows require nonblank targets")
            clean["target"] = target
        result.append(clean)
    return result


def _check_artifacts(state, names):
    expected = {"state.json.gz"}
    for key, name in (("boost", "boost.cbm"), ("neural", "neural.safetensors")):
        value = state.get(key)
        if type(value) is not dict or value.get("kind") not in ("constant", "trained"):
            raise ValueError("invalid component state")
        if value["kind"] == "trained":
            expected.add(name)
    if names != expected:
        raise ValueError("component artifacts do not match model state")


def train(train_rows, model_dir):
    """Fit once and publish a fresh bundle on Windows without replacing a path."""
    from approaches.common import solution
    from approaches.v2 import selector
    from approaches.v3 import boost, v3
    from approaches.v4 import focus
    from approaches.v5 import neural
    from approaches.v6 import linear_state, v6, v6_base, v6_meta

    destination = Path(model_dir)
    if os.name != "nt":
        raise RuntimeError("atomic no-replace directory publication is supported on Windows only")
    if os.path.lexists(destination):
        raise FileExistsError("model destination already exists")
    rows = list(train_rows)
    if not rows:
        raise ValueError("training rows must not be empty")
    features = _features(rows, training=True)
    groups = v6._groups(features)
    v6._validate_groups(features, groups, "train")
    environment = _environment()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".v6-stage-") as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        print("V6: computing grouped five-fold OOF scores", file=sys.stderr, flush=True)
        scores = v6._checked_scores(rows, groups,
            v6_base.oof(rows, groups, solution.fold_ids(rows), cache_dir=None), "train OOF")
        gate, gate_selector = v6_meta.fit_gate(features, groups, scores)
        print("V6: fitting full-data base models", file=sys.stderr, flush=True)
        logistic = selector._fit(features, v3._logistic_prepare(features, groups))
        boosted = boost.fit_model(features, groups)
        focused = focus.fit_model(features, groups)
        state = {"logistic": linear_state.dump_linear(logistic),
                 "boost": boost.save_model(boosted, stage / "boost.cbm"),
                 "focus": linear_state.dump_focus(focused),
                 "neural": neural.train_checkpoint(features, groups, stage / "neural.safetensors"),
                 "gate": linear_state.dump_linear(gate),
                 "selector": linear_state.dump_linear(gate_selector)}
        with gzip.open(stage / "state.json.gz", "wb") as handle:
            handle.write(_json(state))
        names = {path.name for path in stage.iterdir()}
        if not names <= _ARTIFACTS or "state.json.gz" not in names:
            raise ValueError("unexpected model artifacts")
        _check_artifacts(state, names)
        inventory = {name: {"bytes": (stage / name).stat().st_size,
                            "sha256": _hash(stage / name)} for name in sorted(names)}
        manifest = {"schema": 1, "recipe": _RECIPE, "environment": environment,
                    "inventory": inventory}
        (stage / "manifest.json").write_bytes(_json(manifest))
        # Windows MoveFile semantics, unlike POSIX rename, refuse an existing destination.
        os.rename(stage, destination)


def _verified(model_dir):
    root = Path(model_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("bundle must be a trusted local directory")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file() or manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError("invalid manifest")
    manifest = _load_json(manifest_path.read_bytes())
    if (type(manifest) is not dict or set(manifest) != {"schema", "recipe", "environment", "inventory"}
            or type(manifest["schema"]) is not int or manifest["schema"] != 1
            or manifest["recipe"] != _RECIPE or manifest["environment"] != _environment()):
        raise ValueError("unsupported bundle recipe, schema or runtime")
    inventory = manifest["inventory"]
    if (type(inventory) is not dict or not set(inventory) <= _ARTIFACTS
            or "state.json.gz" not in inventory
            or {p.name for p in root.iterdir()} != set(inventory) | {"manifest.json"}):
        raise ValueError("bundle inventory mismatch")
    for name, info in inventory.items():
        path = root / name
        if (type(info) is not dict or set(info) != {"bytes", "sha256"}
                or type(info["bytes"]) is not int or info["bytes"] < 0
                or type(info["sha256"]) is not str or path.is_symlink() or not path.is_file()
                or path.stat().st_size != info["bytes"] or _hash(path) != info["sha256"]):
            raise ValueError("bundle artifact integrity mismatch")
    with gzip.open(root / "state.json.gz", "rb") as handle:
        data = handle.read(512 * 1024 * 1024 + 1)
    if len(data) > 512 * 1024 * 1024:
        raise ValueError("model state exceeds size limit")
    state = _load_json(data)
    if type(state) is not dict or set(state) != {"logistic", "boost", "focus", "neural", "gate", "selector"}:
        raise ValueError("invalid model state")
    _check_artifacts(state, set(inventory))
    return root, state


def predict(prediction_rows, model_dir) -> list[str]:
    """Apply a user-created trusted bundle; no training rows are required."""
    from approaches.v3 import boost, v3
    from approaches.v4 import focus
    from approaches.v5 import neural
    from approaches.v6 import linear_state, v6, v6_meta

    rows = _features(prediction_rows)
    root, state = _verified(model_dir)
    groups = v6._groups(rows)
    v6._validate_groups(rows, groups, "prediction")
    scores = v6._checked_scores(rows, groups, {
        "logistic": v3._probabilities(linear_state.load_linear(state["logistic"]),
                                      v3._logistic_prepare(rows, groups)),
        "boost": boost.predict_model(boost.load_model(root / "boost.cbm", state["boost"]), rows, groups),
        "focus": focus.predict_model(linear_state.load_focus(state["focus"]), rows, groups),
        "neural": neural.predict_checkpoint(rows, groups, root / "neural.safetensors", state["neural"]),
    }, "inference")
    gate = v6_meta.apply_gate((linear_state.load_linear(state["gate"]),
                               linear_state.load_linear(state["selector"])), rows, groups, scores)
    baseline = v6._select(rows, groups, v6._blend(scores, v6.V5_WEIGHTS))
    result = v6._hybrid(rows, gate, baseline)
    if len(result) != len(rows) or any(not isinstance(value, str) or not value for value in result):
        raise ValueError("invalid prediction result")
    return result
