"""Independent Services-only V12 neural probability models.

Each call fits exactly one method from a fresh pinned ruBert-base encoder. No
identifiers or prediction targets are read; outputs remain occurrence-aligned.
"""

from __future__ import annotations

import json
import math
import random
import re

from approaches.v5 import neural
from approaches.v10 import prepare_v10
from approaches.v9 import v9_model
from approaches.v11 import v11_model

METHODS = ("bce", "masked", "choice")
EPOCHS = 2
OCCURRENCE_BATCH = 8
_DIGITS = re.compile(r"\d")


def _validate(train_rows, rows, train_groups, groups, method, seed, progress):
    if method not in METHODS:
        raise ValueError("method must be one of " + repr(METHODS))
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable")
    if len(train_rows) != len(train_groups) or len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    if any(row["vertical"] != "Services" for row in train_rows):
        raise ValueError("training rows must be Services")
    if any(row["vertical"] != "Services" for row in rows):
        raise ValueError("prediction rows must be Services")


def _masked_view(rows, groups):
    """Mask textual digits, keeping source offsets and candidate metadata intact."""
    from dataclasses import replace

    changed_rows, changed_groups = [], []
    for row, group in zip(rows, groups):
        messages = json.loads(row["payload"])
        for message in messages:
            message["text"] = _DIGITS.sub("0", message["text"])
        changed_rows.append(
            {
                "payload": json.dumps(messages, ensure_ascii=False),
                "vertical": row["vertical"],
            }
        )
        changed_groups.append(
            [
                replace(candidate, text=_DIGITS.sub("0", candidate.text))
                for candidate in group
            ]
        )
    return changed_rows, changed_groups


def _check_output(result, groups):
    if not isinstance(result, list) or len(result) != len(groups):
        raise RuntimeError("prediction row count mismatch")
    checked = []
    for probabilities, candidates in zip(result, groups):
        if not isinstance(probabilities, list) or len(probabilities) != len(candidates):
            raise RuntimeError("prediction occurrence count mismatch")
        if any(
            type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
            for p in probabilities
        ):
            raise RuntimeError("invalid occurrence probability")
        checked.append([float(p) for p in probabilities])
    return checked


def _choice_forward(torch, model, prepared, offsets, sizes, indexes):
    logits_by_dialogue = []
    if model.training and any(sizes[i] > OCCURRENCE_BATCH for i in indexes):
        from torch.utils.checkpoint import checkpoint

    def occurrence_scores(*batch):
        return model.occurrence(model.encode(*batch)).squeeze(-1)

    for i in indexes:
        occurrences = []
        start = offsets[i]
        end = start + sizes[i]
        for chunk_start in range(start, end, OCCURRENCE_BATCH):
            chunk = range(chunk_start, min(chunk_start + OCCURRENCE_BATCH, end))
            batch = neural._batch(torch, prepared, chunk)
            if model.training and sizes[i] > OCCURRENCE_BATCH:
                scores = checkpoint(occurrence_scores, *batch, use_reentrant=False)
            else:
                scores = occurrence_scores(*batch)
            occurrences.append(scores)
        values = torch.cat(occurrences)
        logits_by_dialogue.append(torch.cat((model.none_logit.reshape(1), values)))
    return torch.cat(logits_by_dialogue)


def _bce_labels(train_rows, train_groups):
    labels = []
    for row, candidates in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in candidates)
    return labels


def _bce_fit(
    torch, train_rows, rows, train_groups, groups, *, seed, progress, labels=None
):
    """The unblended V11 Services-only seed branch, without its other branches."""
    if labels is None:
        labels = _bce_labels(train_rows, train_groups)
    if not any(map(len, groups)):
        return [[] for _ in groups]
    v11_model._seed(torch, seed)
    tokenizer, encoder = prepare_v10.load_base(torch)
    train = neural._prepare(train_rows, train_groups, tokenizer)
    held_rows = [
        {"payload": row["payload"], "vertical": row["vertical"]} for row in rows
    ]
    held = neural._prepare(held_rows, groups, tokenizer)
    if len(train) != len(labels) or len(held) != sum(map(len, groups)):
        raise RuntimeError("prepared candidate count mismatch")
    for parameter in encoder.embeddings.parameters():
        parameter.requires_grad_(False)
    model = neural._model(torch, encoder, len(train[0][4])).cuda()
    try:
        v11_model._fit(
            torch,
            model,
            train,
            labels,
            epochs=EPOCHS,
            seed=seed,
            stage="services_only",
            lr_scale=1.0,
            progress=progress,
        )
        return _check_output(v11_model._score(torch, model, held, groups), groups)
    finally:
        import gc

        del model
        gc.collect()
        torch.cuda.empty_cache()


def _choice_fit(torch, train_rows, rows, train_groups, groups, *, seed, progress):
    """V9 listwise choice objective with a learned NONE class."""
    train_sizes = list(map(len, train_groups))
    gold = [
        v9_model._gold(group, row["target"])
        for row, group in zip(train_rows, train_groups)
    ]
    if not any(map(len, groups)):
        return [[] for _ in groups]
    # Remove empty groups and unrepresentable positives before epoch unit creation.
    train_indexes = [
        i
        for i, (size, targets) in enumerate(zip(train_sizes, gold))
        if size and targets
    ]
    if not train_indexes:
        raise ValueError("choice requires a reachable positive training target")
    held_indexes = [i for i, group in enumerate(groups) if group]
    clean_train = [
        {"payload": train_rows[i]["payload"], "vertical": "Services"}
        for i in train_indexes
    ]
    clean_held = [
        {"payload": rows[i]["payload"], "vertical": "Services"} for i in held_indexes
    ]
    source_groups = [train_groups[i] for i in train_indexes]
    held_groups = [groups[i] for i in held_indexes]

    v11_model._seed(torch, seed)
    tokenizer, encoder = prepare_v10.load_base(torch)
    train = neural._prepare(clean_train, source_groups, tokenizer)
    held = neural._prepare(clean_held, held_groups, tokenizer)
    sizes, held_sizes = list(map(len, source_groups)), list(map(len, held_groups))
    if len(train) != sum(sizes) or len(held) != sum(held_sizes):
        raise RuntimeError("prepared occurrence count mismatch")
    offsets, held_offsets = v9_model._offsets(sizes), v9_model._offsets(held_sizes)
    for parameter in encoder.embeddings.parameters():
        parameter.requires_grad_(False)
    model = v9_model._model(torch, encoder, len(train[0][4]), method="listwise").cuda()
    parameter_groups = []
    for head in (False, True):
        for decay in (False, True):
            params = [
                p
                for name, p in model.named_parameters()
                if (not name.startswith("encoder.")) == head
                and (not (name.endswith("bias") or "LayerNorm" in name)) == decay
            ]
            if params:
                parameter_groups.append(
                    {
                        "params": params,
                        "lr": neural.HEAD_LR if head else neural.ENCODER_LR,
                        "weight_decay": neural.WEIGHT_DECAY if decay else 0.0,
                    }
                )
    optimizer = torch.optim.AdamW(parameter_groups, foreach=False, fused=False)
    base_lrs = [group["lr"] for group in parameter_groups]
    rng = random.Random(seed)
    epoch_units = []
    for _ in range(EPOCHS):
        order = list(range(len(source_groups)))
        rng.shuffle(order)
        epoch_units.append(v9_model._units(order))
    total_steps = sum(map(len, epoch_units))
    warmup = max(1, math.ceil(total_steps * neural.WARMUP))
    step = 0
    local_gold = [gold[i] for i in train_indexes]
    try:
        for epoch, units in enumerate(epoch_units, 1):
            model.train()
            for unit in units:
                if not unit:
                    continue
                step += 1
                scale = (
                    step / warmup
                    if step <= warmup
                    else (total_steps - step + 1) / max(total_steps - warmup, 1)
                )
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * scale
                optimizer.zero_grad(set_to_none=True)
                for indexes in v9_model._batches(unit, sizes, OCCURRENCE_BATCH):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = _choice_forward(
                            torch, model, train, offsets, sizes, indexes
                        )
                    loss = v9_model._loss(
                        torch,
                        logits.float(),
                        [sizes[i] for i in indexes],
                        [local_gold[i] for i in indexes],
                        method="listwise",
                    )
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError("nonfinite training loss")
                    (loss * (len(indexes) / len(unit))).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
            if progress is not None:
                progress(
                    {"stage": "choice", "seed": seed, "epoch": epoch, "steps": step}
                )
        model.eval()
        flat_groups = []
        with torch.inference_mode():
            for indexes in v9_model._batches(
                range(len(held_groups)), held_sizes, OCCURRENCE_BATCH
            ):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = _choice_forward(
                        torch, model, held, held_offsets, held_sizes, indexes
                    )
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("nonfinite prediction logits")
                dense, mask = v9_model._padded(
                    torch, logits, [held_sizes[i] + 1 for i in indexes]
                )
                probs = dense.float().masked_fill(~mask, float("-inf")).softmax(dim=1)
                if not bool(torch.isfinite(probs).all()):
                    raise RuntimeError("nonfinite choice probabilities")
                flat = probs[:, 1:][mask[:, 1:]].cpu().tolist()
                offset = 0
                for i in indexes:
                    size = held_sizes[i]
                    flat_groups.append((i, flat[offset : offset + size]))
                    offset += size
        result = [[] for _ in groups]
        for local_index, values in flat_groups:
            result[held_indexes[local_index]] = values
        return _check_output(result, groups)
    finally:
        import gc

        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()


def fit_predict(train_rows, rows, train_groups, groups, *, method, seed, progress=None):
    """Fit one independent Services model and return per-occurrence probabilities."""
    _validate(train_rows, rows, train_groups, groups, method, seed, progress)
    if not any(map(len, train_groups)):
        raise ValueError("training requires at least one Services candidate")
    if not any(map(len, groups)):
        return [[] for _ in groups]
    if method == "masked":
        # Freeze the original exact-text supervision before touching encoder text.
        labels = _bce_labels(train_rows, train_groups)
        masked_train_rows, masked_train_groups = _masked_view(train_rows, train_groups)
        masked_rows, masked_groups = _masked_view(rows, groups)
        torch = neural._runtime()
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("V12 requires CUDA bfloat16 support")
        return _bce_fit(
            torch,
            masked_train_rows,
            masked_rows,
            masked_train_groups,
            masked_groups,
            seed=seed,
            progress=progress,
            labels=labels,
        )
    torch = neural._runtime()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("V12 requires CUDA bfloat16 support")
    if method == "choice":
        return _choice_fit(
            torch, train_rows, rows, train_groups, groups, seed=seed, progress=progress
        )
    return _bce_fit(
        torch, train_rows, rows, train_groups, groups, seed=seed, progress=progress
    )
