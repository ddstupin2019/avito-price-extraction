"""Fold-local V10 training, Services specialization and in-memory scoring."""
from __future__ import annotations

import gc
import math
import random
import time

from approaches.v5 import neural
from approaches.v10 import prepare_v10

MICROBATCH = 8
EFFECTIVE_BATCH = 32


def _seed(torch, seed):
    # _runtime resets these to V10's seed; restore the requested fold seed.
    import numpy as np

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed % 2**64)


def _fit(torch, model, train, labels, *, epochs, seed, stage, lr_scale, progress):
    parameter_groups = []
    for head in (False, True):
        for decay in (False, True):
            parameters = [p for name, p in model.named_parameters()
                          if p.requires_grad and name.startswith("head.") == head
                          and (not (name.endswith("bias") or "LayerNorm" in name)) == decay]
            if parameters:
                parameter_groups.append({"params": parameters,
                                         "lr": (neural.HEAD_LR if head else neural.ENCODER_LR) * lr_scale,
                                         "weight_decay": neural.WEIGHT_DECAY if decay else 0.0})
    optimizer = torch.optim.AdamW(parameter_groups, foreach=False, fused=False)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    total_steps = epochs * math.ceil(len(train) / EFFECTIVE_BATCH)
    warmup_steps = max(1, math.ceil(total_steps * neural.WARMUP))
    generator = torch.Generator().manual_seed(seed % 2**64)
    criterion = torch.nn.BCEWithLogitsLoss()
    y = torch.tensor(labels, dtype=torch.float32, device="cuda")
    probe_name = "encoder.layer.0.attention.self.query.weight"
    before = (model.encoder.get_parameter(probe_name).detach().clone()
              if stage != "adapted" else None)
    step = 0
    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(train), generator=generator).tolist()
        total_loss = 0.0
        for start in range(0, len(order), EFFECTIVE_BATCH):
            unit = order[start:start + EFFECTIVE_BATCH]
            step += 1
            scale = (step / warmup_steps if step <= warmup_steps else
                     (total_steps - step + 1) / max(total_steps - warmup_steps, 1))
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * scale
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(unit), MICROBATCH):
                indexes = unit[offset:offset + MICROBATCH]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(neural._batch(torch, train, indexes))
                    loss = criterion(logits.float(), y[indexes])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("nonfinite training loss")
                (loss * (len(indexes) / len(unit))).backward()
                total_loss += float(loss.detach()) * len(indexes)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        if progress is not None:
            progress({"stage": stage, "seed": seed, "epoch": epoch + 1,
                      "loss": total_loss / len(train), "seconds": time.perf_counter() - started,
                      "steps": step})
    if before is not None:
        delta = float((model.encoder.get_parameter(probe_name).detach() - before).abs().max())
        if not math.isfinite(delta) or delta <= 0:
            raise RuntimeError("encoder fine-tuning weight-change check failed")


def _score(torch, model, held, groups):
    model.eval()
    flat = []
    with torch.inference_mode():
        for start in range(0, len(held), MICROBATCH):
            indexes = range(start, min(start + MICROBATCH, len(held)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(neural._batch(torch, held, indexes))
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError("nonfinite prediction logits")
            flat.extend(float(value) for value in logits.float().sigmoid().cpu().tolist())
    if len(flat) != sum(map(len, groups)) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in flat):
        raise RuntimeError("invalid candidate probabilities")
    return neural._regroup(flat, groups)


def fit_fold(train_rows, rows, train_groups, groups, *, seed, progress=None):
    """Train fresh general and Services-only models; adapt the general model in place."""
    if type(seed) is not int or seed <= 0:
        raise ValueError("seed must be a positive integer")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable")
    if len(train_rows) != len(train_groups) or len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    if any(row["vertical"] != "Services" for row in rows):
        raise ValueError("prediction rows must be Services")
    labels, service_labels, service_rows, service_groups = [], [], [], []
    for row, group in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        current = [int(candidate.text == target) for candidate in group]
        labels.extend(current)
        if row["vertical"] == "Services":
            service_rows.append(row)
            service_groups.append(group)
            service_labels.extend(current)
    if not service_labels:
        raise ValueError("training requires Services candidates")
    if not sum(map(len, groups)):
        return {key: [[] for _ in groups] for key in ("services_only", "general", "adapted")}

    # Restrict inference input even if the caller supplied targets or identifiers.
    held_rows = [{"payload": row["payload"], "vertical": row["vertical"]} for row in rows]
    torch = neural._runtime()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("V10 requires CUDA bfloat16 support")
    result = {}
    for stage in ("general", "services_only"):
        _seed(torch, seed)
        tokenizer, encoder = prepare_v10.load_base(torch)
        source_rows, source_groups, source_labels = (
            (train_rows, train_groups, labels) if stage == "general" else
            (service_rows, service_groups, service_labels))
        train = neural._prepare(source_rows, source_groups, tokenizer)
        held = neural._prepare(held_rows, groups, tokenizer)
        if len(train) != len(source_labels) or len(held) != sum(map(len, groups)):
            raise RuntimeError("prepared candidate count mismatch")
        if any(len(item[0]) > 160 for item in train + held):
            raise RuntimeError("prepared sequence exceeds 160 tokens")
        for parameter in encoder.embeddings.parameters():
            parameter.requires_grad_(False)
        model = neural._model(torch, encoder, len(train[0][4])).cuda()
        del encoder
        try:
            _fit(torch, model, train, source_labels, epochs=2, seed=seed,
                 stage=stage, lr_scale=1.0, progress=progress)
            result[stage] = _score(torch, model, held, groups)
            if stage == "general":
                service_train = neural._prepare(service_rows, service_groups, tokenizer)
                if len(service_train) != len(service_labels):
                    raise RuntimeError("prepared candidate count mismatch")
                if any(len(item[0]) > 160 for item in service_train):
                    raise RuntimeError("prepared sequence exceeds 160 tokens")
                _fit(torch, model, service_train, service_labels, epochs=1, seed=seed,
                     stage="adapted", lr_scale=0.25, progress=progress)
                result["adapted"] = _score(torch, model, held, groups)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    return result
