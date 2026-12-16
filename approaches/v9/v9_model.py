"""Standalone V9.0: occurrence-level choice with an explicit learned NONE.

Only training targets supervise the model. The returned occurrence probabilities
are NOT renormalized after dropping NONE; its probability is the residual.
Exact-text repeats share a marginal training event, not an inference slot.
Production uses neural's verified offline CUDA encoder and V5 context unchanged.
"""
from __future__ import annotations

import math
import random

from approaches.v5 import neural

METHODS = ("listwise", "aux", "interaction")
SEED = 42
EPOCHS = 3
BATCH_SIZE = neural.BATCH_SIZE  # occurrence cap, not a dialogue-count cap
DIALOGUES_PER_UNIT = 16
SETTINGS = {
    **neural.SETTINGS,
    "version": "V9.0", "seed": SEED, "epochs": EPOCHS,
    "methods": METHODS, "batch_size": BATCH_SIZE,
    "batch_unit": "whole dialogues; oversized groups use checkpointed encoder chunks",
    "optimization_unit": "up to 16 shuffled dialogues; remainder balanced across units",
    "gradient_accumulation": "equal-dialogue unit mean; clip/AdamW once per unit",
    "loss": "equal-dialogue exact-occurrence marginal softmax NLL",
    "aux": "NLL + 0.25 * equal-dialogue mean per-logit multi-hot BCE including NONE",
    "head": "CLS + span mean + sequence mean + V5 metadata -> 64 -> occurrence",
    "none": "learned scalar; interaction additionally learns from pooled mean/max",
    "interaction": "permutation-equivariant neural comparison with mean/max context",
    "normalization": "one softmax per dialogue over [NONE, all occurrences]",
    "skips": "empty groups and unavailable positive targets (training loss only)",
}


def _gold(group, target):
    """Local logit indices: 0 is NONE, 1..n are exact, unnormalized texts."""
    if not group:
        return []
    if not isinstance(target, str) or not target:
        raise ValueError("training rows require non-empty string targets")
    if target == "NONE":
        return [0]
    return [i for i, candidate in enumerate(group, 1) if candidate.text == target]


def _padded(torch, values, sizes):
    """Device gather from flat segments; all layout decisions use host counts."""
    width = max(sizes)
    indices, masks, offset = [], [], 0
    for size in sizes:
        indices.append(list(range(offset, offset + size)) + [0] * (width - size))
        masks.append([True] * size + [False] * (width - size))
        offset += size
    if offset != values.shape[0]:
        raise ValueError("flat values do not match group sizes")
    index = torch.tensor(indices, dtype=torch.long, device=values.device)
    mask = torch.tensor(masks, dtype=torch.bool, device=values.device)
    return values[index], mask


def _loss(torch, logits, sizes, gold, *, method):
    """Scalar equal-dialogue marginal NLL, optionally plus multi-hot BCE.

    ``logits`` concatenates [NONE, occ1, ...] for each occurrence count in
    ``sizes``. Empty groups and [] gold are excluded from BOTH means. Distinct
    matching indices are marginalized once each. No tensor scalar is read on CPU.
    """
    if method not in METHODS:
        raise ValueError("unknown V9 method")
    if (logits.ndim != 1 or len(sizes) != len(gold)
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in sizes)
            or logits.numel() != sum(n + 1 for n in sizes)):
        raise ValueError("invalid flat logits / occurrence sizes / gold layout")
    matches = []
    for size, indices in zip(sizes, gold):
        unique = list(dict.fromkeys(indices))
        if (any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i <= size
                for i in unique) or (0 in unique and len(unique) != 1)):
            raise ValueError("invalid gold indices; NONE cannot mix with occurrences")
        matches.append(unique)
    active = [i for i, (n, indices) in enumerate(zip(sizes, matches)) if n and indices]
    if not active:
        return logits[:0].sum()  # differentiable zero, including all-skipped calls
    # Normalize before marginalizing: no exp(logits), overflow, or subtraction
    # of two huge logsumexp values. Keep float64 test inputs at their precision.
    scores = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    dense, mask = _padded(torch, scores, [n + 1 for n in sizes])
    active_index = torch.tensor(active, dtype=torch.long, device=logits.device)
    dense, mask = dense[active_index], mask[active_index]
    width = dense.shape[1]
    labels = [[j in matches[i] for j in range(width)] for i in active]
    positive = torch.tensor(labels, dtype=torch.bool, device=logits.device)
    log_probs = torch.log_softmax(dense.masked_fill(~mask, float("-inf")), dim=1)
    nll = -torch.logsumexp(log_probs.masked_fill(~positive, float("-inf")), dim=1)
    if method == "aux":
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            dense, positive.to(dense.dtype), reduction="none")
        nll = nll + 0.25 * (bce * mask).sum(1) / mask.sum(1)
    return nll.mean()


def _model(torch, encoder, metadata_size, *, method):
    if method not in METHODS:
        raise ValueError("unknown V9 method")

    class ChoiceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.head = torch.nn.Sequential(
                torch.nn.Dropout(0.1),
                torch.nn.Linear(encoder.config.hidden_size * 3 + metadata_size, 64),
                torch.nn.GELU(), torch.nn.Dropout(0.1))
            self.occurrence = torch.nn.Linear(64, 1)
            self.none_logit = torch.nn.Parameter(torch.zeros(()))
            self.compare = (torch.nn.Sequential(torch.nn.Linear(64 * 3, 64),
                            torch.nn.GELU(), torch.nn.Linear(64, 1))
                            if method == "interaction" else None)
            self.none_context = (torch.nn.Sequential(torch.nn.Linear(64 * 2, 64),
                                 torch.nn.GELU(), torch.nn.Linear(64, 1))
                                 if method == "interaction" else None)

        def encode(self, ids, attention, segments, span, metadata):
            hidden = self.encoder(input_ids=ids, attention_mask=attention,
                                  token_type_ids=segments).last_hidden_state
            span_weight = span.unsqueeze(-1).float()
            span_mean = (hidden * span_weight).sum(1) / span_weight.sum(1).clamp_min(1)
            all_weight = attention.unsqueeze(-1).float()
            mean = (hidden * all_weight).sum(1) / all_weight.sum(1).clamp_min(1)
            return self.head(torch.cat((hidden[:, 0], span_mean, mean, metadata), dim=1))

        def score(self, features, sizes):
            if not sizes or any(n <= 0 for n in sizes) or sum(sizes) != features.shape[0]:
                raise ValueError("model requires complete, nonempty occurrence groups")
            occurrence = self.occurrence(features).squeeze(-1)
            none = self.none_logit.expand(len(sizes))
            if self.compare is not None:
                padded, mask = _padded(torch, features, sizes)
                mean = (padded * mask.unsqueeze(-1)).sum(1) / mask.sum(1).unsqueeze(-1)
                maximum = padded.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(1)
                counts = torch.tensor(sizes, dtype=torch.long, device=features.device)
                # output_size avoids a repeat_interleave output-shape device sync.
                context = torch.cat((mean, maximum), dim=1)
                expanded = torch.repeat_interleave(context, counts, dim=0,
                                                  output_size=features.shape[0])
                occurrence = occurrence + self.compare(
                    torch.cat((features, expanded), dim=1)).squeeze(-1)
                none = none + self.none_context(context).squeeze(-1)
            chunks = torch.split(occurrence, sizes)
            return torch.cat([torch.cat((none[i:i + 1], chunk))
                              for i, chunk in enumerate(chunks)])

        def forward(self, batch, sizes):
            return self.score(self.encode(*batch), sizes)

    return ChoiceModel()


def _batches(order, sizes, cap):
    """Pack whole groups by occurrences; keep an oversized group alone, intact."""
    if cap <= 0:
        raise ValueError("occurrence cap must be positive")
    batches, current, count = [], [], 0
    for index in order:
        size = sizes[index]
        if not size:
            continue
        if current and count + size > cap:
            batches.append(current)
            current, count = [], 0
        current.append(index)
        count += size
        if count >= cap:
            batches.append(current)
            current, count = [], 0
    if current:
        batches.append(current)
    return batches


def _forward(torch, model, prepared, offsets, sizes, indices):
    """Bound encoder batches even for huge groups; never split their softmax."""
    flat = [j for i in indices for j in range(offsets[i], offsets[i] + sizes[i])]
    features = []
    oversized = len(flat) > BATCH_SIZE
    for start in range(0, len(flat), BATCH_SIZE):
        batch = neural._batch(torch, prepared, flat[start:start + BATCH_SIZE])
        if model.training and oversized:
            from torch.utils.checkpoint import checkpoint

            # Recompute encoder activations on backward instead of retaining a
            # whole oversized dialogue's token activations. RNG is preserved.
            features.append(checkpoint(model.encode, *batch, use_reentrant=False))
        else:
            features.append(model.encode(*batch))
    return model.score(torch.cat(features), [sizes[i] for i in indices])


def _offsets(sizes):
    offsets, offset = [], 0
    for size in sizes:
        offsets.append(offset)
        offset += size
    return offsets


def _units(order):
    """Split shuffled dialogues evenly into ceil(N/16) candidate-count-free units.

    Units differ by at most one dialogue. For N > 16 each has 8..16 dialogues,
    avoiding a small tail (e.g. 17 -> 9 + 8, not 16 + 1). N <= 16 is one unit.
    """
    if not order:
        return []
    count = math.ceil(len(order) / DIALOGUES_PER_UNIT)
    size, remainder = divmod(len(order), count)
    units, start = [], 0
    for i in range(count):
        end = start + size + int(i < remainder)
        units.append(order[start:end])
        start = end
    return units


def _accumulate(torch, model, prepared, offsets, sizes, gold, unit, *, method) -> None:
    """Backward the eligible-dialogue mean of an already-zeroed unit, without steps.

    Filter empty groups and unavailable gold before packing and normalization.
    An all-ineligible unit returns without any forward or backward operation.
    Occurrence-capped microbatches keep whole groups, including oversized groups.
    Weight each microbatch mean by its dialogue fraction, not its occurrence count.
    The caller clips and steps only after every microbatch has contributed.
    """
    unit = [i for i in unit if sizes[i] > 0 and gold[i]]
    if not unit:
        return
    for indices in _batches(unit, sizes, BATCH_SIZE):
        logits = _forward(torch, model, prepared, offsets, sizes, indices)
        loss = _loss(torch, logits, [sizes[i] for i in indices],
                     [gold[i] for i in indices], method=method)
        (loss * (len(indices) / len(unit))).backward()


def fit_predict(train_rows, rows, train_candidates, candidates, *, method, seed=SEED):
    """Train afresh for three epochs, return ordered per-occurrence probabilities.

    No ID or held-out target is read (even by copying/enumerating row keys).
    No usable training dialogues raises ValueError rather than inventing a prior.
    Empty prediction groups remain []; all-empty inference needs no runtime.
    Each optimization step averages a balanced unit of up to 16 dialogues;
    occurrence microbatches affect memory use, never clip/step frequency.
    """
    if method not in METHODS:
        raise ValueError("method must be one of " + repr(METHODS))
    if len(train_rows) != len(train_candidates) or len(rows) != len(candidates):
        raise ValueError("rows and candidate groups must have equal lengths")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    result = [[] for _ in rows]
    if not any(candidates):
        return result
    clean_train, groups, gold = [], [], []
    for row, group in zip(train_rows, train_candidates):
        if not group:
            continue
        matching = _gold(group, row["target"])
        if matching:
            clean_train.append({key: row[key] for key in ("payload", "vertical")})
            groups.append(group)
            gold.append(matching)
    if not groups:
        raise ValueError("no usable training dialogues")
    held_indices = [i for i, group in enumerate(candidates) if group]
    clean_held = [{key: rows[i][key] for key in ("payload", "vertical")}
                  for i in held_indices]
    held_groups = [candidates[i] for i in held_indices]

    torch = neural._runtime()
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tokenizer, encoder, _ = neural._load_base(torch)
    train = neural._prepare(clean_train, groups, tokenizer, v7=False)
    held = neural._prepare(clean_held, held_groups, tokenizer, v7=False)
    sizes, held_sizes = list(map(len, groups)), list(map(len, held_groups))
    if len(train) != sum(sizes) or len(held) != sum(held_sizes):
        raise RuntimeError("prepared occurrence count mismatch")
    offsets, held_offsets = _offsets(sizes), _offsets(held_sizes)
    model = _model(torch, encoder, len(train[0][4]), method=method).to("cuda")
    parameter_groups = []
    for head in (False, True):
        for decay in (False, True):
            parameters = [p for name, p in model.named_parameters()
                          if (not name.startswith("encoder.")) == head
                          and (not (name.endswith("bias") or "LayerNorm" in name
                                    or name == "none_logit")) == decay]
            if parameters:
                parameter_groups.append({
                    "params": parameters,
                    "lr": neural.HEAD_LR if head else neural.ENCODER_LR,
                    "weight_decay": neural.WEIGHT_DECAY if decay else 0.0})
    optimizer = torch.optim.AdamW(parameter_groups, foreach=False, fused=False)
    base_lrs = [group["lr"] for group in parameter_groups]
    rng = random.Random(seed)
    epochs = []
    for _ in range(EPOCHS):
        order = list(range(len(groups)))
        rng.shuffle(order)
        epochs.append(_units(order))
    total_steps = sum(map(len, epochs))
    warmup = max(1, math.ceil(total_steps * neural.WARMUP))
    step = 0
    for units in epochs:
        model.train()
        for unit in units:
            step += 1
            scale = (step / warmup if step <= warmup else
                     (total_steps - step + 1) / max(total_steps - warmup, 1))
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * scale
            optimizer.zero_grad(set_to_none=True)
            _accumulate(torch, model, train, offsets, sizes, gold, unit, method=method)
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           neural.SETTINGS["gradient_clip"],
                                           error_if_nonfinite=True)
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        for indices in _batches(range(len(held_groups)), held_sizes, BATCH_SIZE):
            logits = _forward(torch, model, held, held_offsets, held_sizes, indices)
            dense, mask = _padded(torch, logits, [held_sizes[i] + 1 for i in indices])
            probabilities = dense.masked_fill(~mask, float("-inf")).softmax(dim=1)
            # One device-to-host transfer per packed batch, never per dialogue.
            flat = probabilities[:, 1:][mask[:, 1:]].cpu().tolist()
            if any(not math.isfinite(p) or not 0 <= p <= 1 for p in flat):
                raise RuntimeError("invalid occurrence probabilities")
            position = 0
            for i in indices:
                size = held_sizes[i]
                result[held_indices[i]] = flat[position:position + size]
                position += size
    return result
