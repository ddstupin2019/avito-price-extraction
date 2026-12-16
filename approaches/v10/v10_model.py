"""V10 candidate BCE: all training verticals, Services-only inference.

Only training targets are read. Inference uses only payload and vertical, never
IDs or targets. Empty/one-class inputs use the same constant fallback as V5.
Nonconstant calls require the locally prepared base and deterministic CUDA.
"""
from __future__ import annotations

import gc
import math
import time

from approaches.v5 import neural
from approaches.v10 import prepare_v10

EPOCHS = 2
MICROBATCH = 8
EFFECTIVE_BATCH = 32


def fit_predict(train_rows, rows, train_groups, groups, *, progress=None) -> list[list[float]]:
    """Return independent occurrence probabilities in the original group order.

    ``progress``, if supplied, receives aggregate epoch statistics only. Training
    labels are exact candidate-text equality, including repeated occurrences.
    No files or devices are accessed for empty or single-class predictions.
    """
    if len(train_rows) != len(train_groups) or len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable")
    if any(row["vertical"] != "Services" for row in rows):
        raise ValueError("prediction rows must be Services")
    labels = []
    for row, group in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    count = sum(map(len, groups))
    if not count or len(set(labels)) < 2:
        value = float(labels[0]) if labels else 0.0
        return neural._regroup([value] * count, groups)

    torch = neural._runtime()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("V10 requires CUDA bfloat16 support")
    tokenizer, encoder = prepare_v10.load_base(torch)
    train = neural._prepare(train_rows, train_groups, tokenizer)
    held = neural._prepare(rows, groups, tokenizer)
    if len(train) != len(labels) or len(held) != count:
        raise RuntimeError("prepared candidate count mismatch")
    if any(len(item[0]) > 160 for item in train + held):
        raise RuntimeError("prepared sequence exceeds 160 tokens")
    for parameter in encoder.embeddings.parameters():
        parameter.requires_grad_(False)
    model = neural._model(torch, encoder, len(train[0][4])).cuda()
    del encoder
    parameter_groups = []
    for head in (False, True):
        for decay in (False, True):
            parameters = [p for name, p in model.named_parameters()
                          if p.requires_grad and name.startswith("head.") == head
                          and (not (name.endswith("bias") or "LayerNorm" in name)) == decay]
            if parameters:
                parameter_groups.append({"params": parameters,
                                         "lr": neural.HEAD_LR if head else neural.ENCODER_LR,
                                         "weight_decay": neural.WEIGHT_DECAY if decay else 0.0})
    optimizer = torch.optim.AdamW(parameter_groups, foreach=False, fused=False)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    total_steps = EPOCHS * math.ceil(len(train) / EFFECTIVE_BATCH)
    warmup_steps = max(1, math.ceil(total_steps * neural.WARMUP))
    generator = torch.Generator().manual_seed(neural.SEED)
    criterion = torch.nn.BCEWithLogitsLoss()
    y = torch.tensor(labels, dtype=torch.float32, device="cuda")
    probe_name = "encoder.layer.0.attention.self.query.weight"
    before = model.encoder.get_parameter(probe_name).detach().clone()
    step = 0
    try:
        for epoch in range(EPOCHS):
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
                progress({"epoch": epoch + 1, "train_bce": total_loss / len(train),
                          "epoch_seconds": time.perf_counter() - started,
                          "steps": step})
        delta = float((model.encoder.get_parameter(probe_name).detach() - before).abs().max())
        if not math.isfinite(delta) or delta <= 0:
            raise RuntimeError("encoder fine-tuning weight-change check failed")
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
        if len(flat) != count or any(not math.isfinite(p) or not 0 <= p <= 1 for p in flat):
            raise RuntimeError("invalid candidate probabilities")
        return neural._regroup(flat, groups)
    finally:
        del optimizer, model, y, before, parameter_groups
        gc.collect()
        torch.cuda.empty_cache()
