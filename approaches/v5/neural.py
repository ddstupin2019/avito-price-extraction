"""Offline, deterministic CUDA candidate exact-match classifier.

Only train_rows targets supervise learning. Prediction features read payload and
vertical only; neither identifiers nor targets are features. Every nonconstant
call verifies and reloads the pinned local safetensors base. Checkpoint APIs
persist fine-tuned model state, never training samples.
Reproducibility is scoped to identical inputs/settings/software on the same GPU.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Callable, Sequence

from approaches.v1.prices import Candidate


SEED = 42
EPOCHS = 3
MAX_TOKENS = 160
BATCH_SIZE = 48
ENCODER_LR = 2e-5
HEAD_LR = 2e-4
WARMUP = 0.10
WEIGHT_DECAY = 0.01
VERTICALS = ("Goods", "Realty", "Transport", "Services")
REASONS = ("offer", "budget", "currency", "scale", "negative", "history",
           "discount", "delivery", "exchange", "unit")
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "generated" / "v5_encoder"
SETTINGS = {
    "seed": SEED, "epochs": EPOCHS, "max_tokens": MAX_TOKENS,
    "batch_size": BATCH_SIZE, "encoder_lr": ENCODER_LR, "head_lr": HEAD_LR,
    "warmup_fraction": WARMUP, "weight_decay": WEIGHT_DECAY,
    "gradient_clip": 1.0, "precision": "float32; TF32 disabled",
    "attention": "eager", "loss": "unweighted BCEWithLogitsLoss",
    "head": "CLS + span mean + sequence mean + fixed metadata -> 64 -> 1",
    "markers": "existing [MASK] at both exact span boundaries; no new tokens",
    "optimizer": "AdamW; no decay on biases/LayerNorm; linear warmup/decay",
    "threads": 4, "workers": 0, "deterministic_algorithms": True,
    "base": "cointegrated/rubert-tiny2", "local_files_only": True,
    "use_safetensors": True, "trust_remote_code": False,
    "selection": "not part of fit_predict; no validation or early stopping",
}


def _runtime():
    # Must precede any CUDA BLAS operation. Fail closed if a caller initialized
    # CUDA with an incompatible workspace setting instead of claiming determinism.
    import torch

    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if torch.cuda.is_initialized() and workspace not in (":4096:8", ":16:8"):
        raise RuntimeError("Initialize neural before CUDA, or set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
                 "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(SEED)
    import numpy as np

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("neural requires local CUDA; no CPU/network fallback")
    return torch


def _load_base(torch):
    from approaches.v5 import prepare_encoder
    from safetensors import safe_open
    from transformers import BertModel, BertTokenizerFast

    prepare_encoder.check_directory(offline=True)
    for name, (size, digest) in prepare_encoder.FILES.items():
        prepare_encoder.verify_file(ASSETS / name, size, digest)
    asset_checks = prepare_encoder.validate_assets()
    tokenizer = BertTokenizerFast.from_pretrained(
        str(ASSETS), local_files_only=True, trust_remote_code=False, token=False)
    encoder, loading = BertModel.from_pretrained(
        str(ASSETS), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, token=False, add_pooling_layer=False,
        attn_implementation="eager", output_loading_info=True)
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise RuntimeError("Incomplete pretrained encoder load")
    allowed = ("cls.", "bert.pooler.", "pooler.", "bert.embeddings.position_ids")
    unexpected = [key for key in loading.get("unexpected_keys", []) if not key.startswith(allowed)]
    if unexpected:
        raise RuntimeError("Unexpected non-head pretrained weights: " + repr(unexpected))
    # Check EVERY loaded parameter, not just loading warnings or a few probes.
    checked = 0
    with safe_open(str(ASSETS / "model.safetensors"), framework="pt", device="cpu") as saved:
        for name, parameter in encoder.named_parameters():
            if not torch.equal(parameter.detach(), saved.get_tensor("bert." + name)):
                raise RuntimeError("Pretrained parameter equality check failed: " + name)
            checked += 1
    return tokenizer, encoder, {
        "asset_checks": asset_checks, "all_asset_hashes_verified": True,
        "missing_keys": loading.get("missing_keys", []),
        "mismatched_keys": loading.get("mismatched_keys", []),
        "unused_pretraining_keys": loading.get("unexpected_keys", []),
        "encoder_tensors_exactly_equal_to_safe_base": checked,
        "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
    }


def _log(value: float, cap: float) -> float:
    return min(math.log1p(max(value, 0.0)) / math.log1p(cap), 1.0)


def _prepare(rows, groups, tokenizer, *, v7=False):
    """Fixed, label-free features; protect the entire span BEFORE context cropping."""
    if len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    if v7:
        from approaches.v7.v7_features import flags

    prepared = []

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False, truncation=False)

    for row, group in zip(rows, groups):
        if not group:
            continue
        messages = json.loads(row["payload"])
        vertical = row["vertical"]
        maximum = max(c.value for c in group)
        offer_max = max((c.value for c in group if {"offer", "budget"}.intersection(c.reasons)),
                        default=maximum)
        near_cache = {}
        for c in group:
            message = messages[c.index]
            text = message["text"]
            if not (0 <= c.start < c.end <= len(text)) or text[c.start:c.end] != c.text:
                raise ValueError("Candidate offsets must match the original text exactly")
            role = "продавец" if message["side"] else "покупатель"
            header = tokens(f"категория {vertical}; сейчас {role}:")[:14]
            span = tokens(c.text)
            # Never silently cut the current span. Extremely long external
            # candidates fail explicitly; normal v4 candidates are very short.
            if not span or len(span) > MAX_TOKENS - len(header) - 48:
                raise ValueError("Candidate span cannot fit the protected token budget")
            context_budget = MAX_TOKENS - len(header) - len(span) - 7
            near_budget = min(40, context_budget // 3)
            local_budget = context_budget - near_budget
            left = tokens(text[max(0, c.start - 600):c.start])
            right = tokens(text[c.end:c.end + 600])
            left_size = min(len(left), local_budget // 2)
            right_size = min(len(right), local_budget - left_size)
            left_size = min(len(left), local_budget - right_size)
            left = left[-left_size:] if left_size else []
            right = right[:right_size]
            # Each adjacent message keeps its own role even when its text is cut.
            near = []
            for offset in (-1, 1):
                index = c.index + offset
                if 0 <= index < len(messages):
                    key = (index, offset, near_budget)
                    if key not in near_cache:
                        other = messages[index]
                        other_role = "продавец" if other["side"] else "покупатель"
                        label = tokens(("до " if offset < 0 else "после ") + other_role + ":")
                        content = tokens(other["text"][-400:] if offset < 0 else other["text"][:400])
                        budget = near_budget // 2 - len(label) - 1
                        content = (content[-budget:] if offset < 0 else content[:budget]) if budget > 0 else []
                        near_cache[key] = label + content + [tokenizer.sep_token_id]
                    near.extend(near_cache[key])
            ids = [tokenizer.cls_token_id] + header + [tokenizer.sep_token_id] + left
            ids.append(tokenizer.mask_token_id)
            span_start = len(ids)
            ids.extend(span)
            span_end = len(ids)
            ids.extend([tokenizer.mask_token_id] + right + [tokenizer.sep_token_id])
            segment_start = len(ids)
            ids.extend(near[:near_budget])
            ids.append(tokenizer.sep_token_id)
            if len(ids) > MAX_TOKENS:
                raise AssertionError("Protected token budget violated")
            same = [other for other in group if other.index == c.index]
            overlap = [other for other in same if other is not c
                       and other.start < c.end and other.end > c.start]
            numeric = [float(vertical == name) for name in VERTICALS] + [
                _log(c.value, 1e9), c.value / max(maximum, 1.0),
                min(c.value / max(offer_max, 1.0), 2.0) / 2.0,
                float(c.value == maximum), float(c.value == offer_max),
                min(max(c.confidence, -2.0), 2.0) / 2.0,
                _log(len(group), 30), _log(len(same), 10),
                sum(other.value > c.value for other in group) / len(group),
                c.index / max(len(messages) - 1, 1), _log(len(messages), 100),
                c.start / max(len(text), 1), c.end / max(len(text), 1),
                _log(len(c.text), 50), float(message["side"]),
                float(c.text.endswith(".")), _log(len(overlap), 5),
                float(any(o.start <= c.start and o.end >= c.end for o in overlap)),
                float(any(o.start >= c.start and o.end <= c.end for o in overlap)),
                float(any(o.value > c.value and o.index > c.index for o in group)),
                float(any(o.value > c.value and o.index < c.index for o in group)),
            ] + [float(reason in c.reasons) for reason in REASONS]
            if v7:
                for reason, value in flags(messages, group, c, vertical).items():
                    numeric[-len(REASONS) + REASONS.index(reason)] = float(value)
            prepared.append((ids, segment_start, span_start, span_end, numeric))
    return prepared


def _model(torch, encoder, metadata_size):
    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.head = torch.nn.Sequential(
                torch.nn.Dropout(0.1),
                torch.nn.Linear(encoder.config.hidden_size * 3 + metadata_size, 64),
                torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(64, 1))

        def forward(self, batch):
            ids, attention, segments, span, metadata = batch
            hidden = self.encoder(input_ids=ids, attention_mask=attention,
                                  token_type_ids=segments).last_hidden_state
            span_weight = span.unsqueeze(-1).float()
            span_mean = (hidden * span_weight).sum(1) / span_weight.sum(1).clamp_min(1)
            all_weight = attention.unsqueeze(-1).float()
            mean = (hidden * all_weight).sum(1) / all_weight.sum(1).clamp_min(1)
            return self.head(torch.cat((hidden[:, 0], span_mean, mean, metadata), dim=1)).squeeze(-1)

    return Classifier()


def _batch(torch, prepared, indexes):
    selected = [prepared[i] for i in indexes]
    longest = max(len(item[0]) for item in selected)
    if longest > 384:
        raise ValueError("prepared sequences must not exceed 384 tokens")
    width = ((longest + 7) // 8) * 8
    ids, attention, segments, spans, numeric = [], [], [], [], []
    for tokens, segment_start, start, end, metadata in selected:
        pad = width - len(tokens)
        ids.append(tokens + [0] * pad)
        attention.append([1] * len(tokens) + [0] * pad)
        segments.append([0] * segment_start + [1] * (len(tokens) - segment_start) + [0] * pad)
        spans.append([0] * start + [1] * (end - start) + [0] * (width - end))
        numeric.append(metadata)
    return tuple(torch.tensor(values, dtype=dtype, device="cuda") for values, dtype in (
        (ids, torch.long), (attention, torch.long), (segments, torch.long),
        (spans, torch.float32), (numeric, torch.float32)))


def _regroup(flat, groups):
    result, offset = [], 0
    for group in groups:
        result.append(flat[offset:offset + len(group)])
        offset += len(group)
    if offset != len(flat):
        raise AssertionError("Flat prediction count mismatch")
    return result


def _validate_sample_weights(sample_weights, count):
    """Validate even constant/empty calls; accept only flat positive real weights."""
    if sample_weights is None:
        return None
    if (isinstance(sample_weights, (str, bytes, bytearray, Mapping))
            or not hasattr(sample_weights, "__len__")
            or not hasattr(sample_weights, "__getitem__")):
        raise ValueError("sample_weights must be a flat sequence of positive finite numbers")
    if len(sample_weights) != count:
        raise ValueError("sample_weights must align with flattened training candidates")
    result = []
    for weight in sample_weights:
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError("sample_weights must contain positive finite real numbers")
        try:
            value = float(weight)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("sample_weights must contain positive finite real numbers") from error
        if not math.isfinite(value) or value <= 0:
            raise ValueError("sample_weights must contain positive finite real numbers")
        result.append(value)
    if len(result) != count:
        raise ValueError("sample_weights must align with flattened training candidates")
    return result


def _weighted_bce(torch, logits, targets, weights):
    """Batch BCE / batch weight sum; validated tensor weights, CPU-testable.

    Scaling cancels algebraically and avoids overflow in the sum of large finite
    weights. Float64 weights also avoid float32 underflow for tiny valid inputs.
    The unweighted path deliberately does NOT use this helper.
    """
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    scaled = weights / weights.max()
    return (losses * scaled).sum() / scaled.sum()


def _fit_predict(train_rows, rows, train_candidates, candidates,
                 progress: Callable[[dict], None] | None = None, *, v7=False, sample_weights=None,
                 prepare_fn=None, checkpoint_path=None):
    started = time.perf_counter()
    if v7 and prepare_fn is not None:
        raise ValueError("v7 cannot be combined with prepare_fn")
    if len(train_rows) != len(train_candidates) or len(rows) != len(candidates):
        raise ValueError("rows and candidate groups must have equal lengths")
    labels = []
    for row, group in zip(train_rows, train_candidates):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    weights = _validate_sample_weights(sample_weights, len(labels))
    count = sum(map(len, candidates))
    if (not count and checkpoint_path is None) or len(set(labels)) < 2:
        value = float(labels[0]) if labels else 0.0
        return _regroup([value] * count, candidates), {
            "constant": value, "train_candidates": len(labels),
            "seconds": time.perf_counter() - started, "peak_allocated_bytes": 0}
    torch = _runtime()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tokenizer, encoder, load_checks = _load_base(torch)
    if prepare_fn is None:
        train = _prepare(train_rows, train_candidates, tokenizer, v7=v7)
        held = _prepare(rows, candidates, tokenizer, v7=v7)
    else:
        train = prepare_fn(train_rows, train_candidates, tokenizer)
        held = prepare_fn(rows, candidates, tokenizer)
    metadata_size = len(train[0][4])
    if checkpoint_path is not None and metadata_size != len(VERTICALS) + 21 + len(REASONS):
        raise ValueError("unexpected v5 metadata size")
    model = _model(torch, encoder, metadata_size).cuda()
    del encoder
    groups = []
    for head in (False, True):
        for decay in (False, True):
            parameters = [p for name, p in model.named_parameters()
                          if name.startswith("head.") == head
                          and (not (name.endswith("bias") or "LayerNorm" in name)) == decay]
            if parameters:
                groups.append({"params": parameters, "lr": HEAD_LR if head else ENCODER_LR,
                               "weight_decay": WEIGHT_DECAY if decay else 0.0})
    optimizer = torch.optim.AdamW(groups, foreach=False, fused=False)
    base_lrs = [group["lr"] for group in groups]
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    warmup_steps = max(1, math.ceil(total_steps * WARMUP))
    generator = torch.Generator().manual_seed(SEED)
    criterion = torch.nn.BCEWithLogitsLoss()
    y = torch.tensor(labels, dtype=torch.float32, device="cuda")
    w = None if weights is None else torch.tensor(weights, dtype=torch.float64, device="cuda")
    probe_name = "encoder.layer.0.attention.self.query.weight"
    before = model.encoder.get_parameter(probe_name).detach().clone()
    losses, step = [], 0
    try:
        for epoch in range(EPOCHS):
            epoch_started = time.perf_counter()
            model.train()
            order = torch.randperm(len(train), generator=generator).tolist()
            total_loss = 0.0
            for start in range(0, len(order), BATCH_SIZE):
                indexes = order[start:start + BATCH_SIZE]
                step += 1
                scale = (step / warmup_steps if step <= warmup_steps else
                         (total_steps - step + 1) / max(total_steps - warmup_steps, 1))
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * scale
                optimizer.zero_grad(set_to_none=True)
                logits = model(_batch(torch, train, indexes))
                loss = (criterion(logits, y[indexes]) if w is None else
                        _weighted_bce(torch, logits, y[indexes], w[indexes]))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach()) * len(indexes)
            torch.cuda.synchronize()
            losses.append(total_loss / len(train))
            if progress is not None:
                progress({"epoch": epoch + 1, "train_bce": losses[-1],
                          "epoch_seconds": time.perf_counter() - epoch_started})
        delta = float((model.encoder.get_parameter(probe_name).detach() - before).abs().max())
        if not math.isfinite(delta) or delta <= 0:
            raise RuntimeError("Encoder fine-tuning weight-change check failed")
        if checkpoint_path is not None:
            _save_checkpoint(torch, model, checkpoint_path)
        model.eval()
        flat = []
        with torch.inference_mode():
            for start in range(0, len(held), BATCH_SIZE):
                logits = model(_batch(torch, held, range(start, min(start + BATCH_SIZE, len(held)))))
                flat.extend(float(value) for value in logits.sigmoid().cpu().tolist())
        if len(flat) != count or any(not math.isfinite(p) or not 0 <= p <= 1 for p in flat):
            raise RuntimeError("Invalid candidate probabilities")
        torch.cuda.synchronize()
        stats = {"load_checks": load_checks, "train_candidates": len(train),
                 "train_positive_candidates": sum(labels), "held_candidates": len(held),
                 "epoch_train_bce": losses, "steps": step, "warmup_steps": warmup_steps,
                 "encoder_probe_max_abs_update": delta,
                 "seconds": time.perf_counter() - started,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                 "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
        if checkpoint_path is not None:
            stats["metadata_size"] = metadata_size
        return _regroup(flat, candidates), stats
    finally:
        del optimizer, model, y, w, before, groups
        gc.collect()
        torch.cuda.empty_cache()


def fit_predict(train_rows: Sequence[dict], rows: Sequence[dict],
                train_candidates: Sequence[Sequence[Candidate]],
                candidates: Sequence[Sequence[Candidate]], *,
                v7=False, sample_weights=None) -> list[list[float]]:
    """One probability per candidate in original row/candidate order.

    Empty prediction groups remain empty. Empty training returns zero; one-class
    training returns that class, without loading assets or initializing CUDA.
    Targets in prediction rows and all row identifiers are never inspected.
    v7 opts into five source-local metadata repairs, retaining the fixed layout.
    Independently, explicit sample_weights opt into per-batch weighted BCE; they
    must be positive finite reals in flattened training-candidate order. None
    retains the original unweighted loss arithmetic. Weights never enter features.
    """
    return _fit_predict(train_rows, rows, train_candidates, candidates,
                        v7=v7, sample_weights=sample_weights)[0]


def _checkpoint_path(path):
    if not isinstance(path, Path) or path.name != "neural.safetensors":
        raise ValueError("checkpoint path must be a Path named neural.safetensors")
    if not path.parent.is_dir():
        raise ValueError("checkpoint parent directory must already exist")
    return path


def _save_checkpoint(torch, model, path):
    from safetensors.torch import save

    tensors = {name: tensor.detach().cpu().contiguous().clone()
               for name, tensor in model.state_dict().items()}
    for name, tensor in tensors.items():
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
            raise ValueError("Non-finite checkpoint tensor: " + name)
    data = save(tensors)
    # Exclusive creation refuses existing files, including symlinks.
    with _checkpoint_path(path).open("xb") as output:
        output.write(data)


def train_checkpoint(train_rows, train_groups, path: Path) -> dict:
    """Train the default v5 recipe and exclusively create its checkpoint if needed."""
    _checkpoint_path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    _, stats = _fit_predict(train_rows, [], train_groups, [], checkpoint_path=path)
    if "constant" in stats:
        return {"kind": "constant", "value": stats["constant"]}
    return {"kind": "trained", "metadata_size": stats["metadata_size"]}


def predict_checkpoint(rows, groups, path: Path, state: dict) -> list[list[float]]:
    """Predict in candidate order without fitting or consulting training data."""
    _checkpoint_path(path)
    if len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    if not isinstance(state, dict):
        raise ValueError("invalid checkpoint state")
    if state.get("kind") == "constant" and set(state) == {"kind", "value"}:
        value = state["value"]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid constant probability")
        return [[float(value)] * len(group) for group in groups]
    size = state.get("metadata_size")
    if (state.get("kind") != "trained" or set(state) != {"kind", "metadata_size"}
            or type(size) is not int or size != len(VERTICALS) + 21 + len(REASONS)):
        raise ValueError("invalid trained checkpoint state")

    from safetensors.torch import load_file

    torch = _runtime()
    tokenizer, encoder, _ = _load_base(torch)
    model = _model(torch, encoder, size)
    tensors = load_file(str(path), device="cpu")
    expected = model.state_dict()
    if set(tensors) != set(expected):
        raise ValueError("checkpoint tensor names do not match model")
    for name, tensor in tensors.items():
        reference = expected[name]
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            raise ValueError("checkpoint tensor shape or dtype mismatch: " + name)
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
            raise ValueError("Non-finite checkpoint tensor: " + name)
    model.load_state_dict(tensors, strict=True)
    model = model.cuda().eval()
    prepared = _prepare(rows, groups, tokenizer)
    if any(len(item[4]) != size for item in prepared):
        raise ValueError("prepared metadata size mismatch")
    flat = []
    with torch.inference_mode():
        for start in range(0, len(prepared), BATCH_SIZE):
            logits = model(_batch(torch, prepared, range(start, min(start + BATCH_SIZE, len(prepared)))))
            flat.extend(float(value) for value in logits.sigmoid().cpu().tolist())
    if len(flat) != sum(map(len, groups)) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in flat):
        raise RuntimeError("Invalid candidate probabilities")
    return _regroup(flat, groups)
