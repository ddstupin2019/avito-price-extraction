"""Offline extractive QA, trained afresh on the verified local encoder.

Windows and gold alignment are supplied by v8_data. Scores are uncalibrated
logit margins; a caller, not this module, chooses any abstention threshold.
"""
from __future__ import annotations

import math
import random

from approaches.v5 import neural

EPOCHS = 3
BATCH_SIZE = 24
ENCODER_LR = 2e-5
HEAD_LR = 2e-4
SEED = 42


def decode(window, start_logits, end_logits, presence_logit=None):
    """Return the best legal inclusive token pair and its same-window margin.

    Only contiguous buyer tokens from the same message may form a span. Even a
    negative margin is returned; None means the window has no legal buyer span.
    """
    from approaches.v8 import v8_data

    offsets = window.offsets
    if len(start_logits) < len(offsets) or len(end_logits) < len(offsets) or not offsets:
        raise ValueError("logits must cover the entire window including CLS")
    start = [float(x) for x in start_logits[:len(offsets)]]
    end = [float(x) for x in end_logits[:len(offsets)]]
    presence = None if presence_logit is None else float(presence_logit)
    if (not all(math.isfinite(x) for x in start + end)
            or (presence is not None and not math.isfinite(presence))):
        raise ValueError("logits must be finite")
    best = None
    for i in range(1, len(offsets)):
        first = offsets[i]
        if first is None:
            continue
        previous_end = first[1]
        for j in range(i, min(len(offsets), i + v8_data.MAX_SPAN)):
            current = offsets[j]
            if (current is None or current[0] != first[0]
                    or current[1] < previous_end or current[2] <= current[1]):
                break
            previous_end = current[2]
            a, b = start[i] - start[0], end[j] - end[0]
            margin = a + b if presence is None else 0.4 * a + 0.4 * b + 0.2 * presence
            if not math.isfinite(margin):
                raise ValueError("non-finite span margin")
            if best is None or margin > best[2]:
                best = (i, j, margin)
    return best


def _model(torch, encoder, method):
    class ExtractiveQA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.qa_head = torch.nn.Linear(encoder.config.hidden_size, 2)
            self.presence_head = (torch.nn.Linear(encoder.config.hidden_size, 1)
                                  if method == "joint" else None)

        def forward(self, ids, attention, segments):
            hidden = self.encoder(input_ids=ids, attention_mask=attention,
                                  token_type_ids=segments).last_hidden_state
            logits = self.qa_head(hidden)
            presence = None if self.presence_head is None else self.presence_head(hidden[:, 0]).squeeze(-1)
            return logits[:, :, 0], logits[:, :, 1], presence

    return ExtractiveQA()


def _batch(torch, windows, pad_id, device):
    width = max(len(w.ids) for w in windows)
    ids, attention, segments, legal = [], [], [], []
    for w in windows:
        n = len(w.ids)
        if not n or len(w.segments) != n or len(w.offsets) != n or w.offsets[0] is not None:
            raise ValueError("invalid window layout")
        padding = width - n
        ids.append(list(w.ids) + [pad_id] * padding)
        attention.append([1] * n + [0] * padding)
        segments.append(list(w.segments) + [0] * padding)
        legal.append([True] + [offset is not None for offset in w.offsets[1:]]
                     + [False] * padding)
    return tuple(torch.tensor(x, dtype=dtype, device=device) for x, dtype in (
        (ids, torch.long), (attention, torch.long), (segments, torch.long), (legal, torch.bool)))


def _loss(torch, starts, ends, presence, legal, windows, method):
    """Per-window marginal NLL over paired occurrences, including CLS null."""
    from approaches.v8 import v8_data

    start_lp = torch.log_softmax(starts.masked_fill(~legal, float("-inf")), dim=1)
    end_lp = torch.log_softmax(ends.masked_fill(~legal, float("-inf")), dim=1)
    all_pairs = []
    for w in windows:
        pairs = list(dict.fromkeys(tuple(pair) for pair in w.gold)) or [(0, 0)]
        for i, j in pairs:
            if (i, j) == (0, 0):
                if w.gold:
                    raise ValueError("CLS cannot be an explicit gold span")
                continue
            if not (1 <= i <= j < len(w.offsets) and j - i + 1 <= v8_data.MAX_SPAN):
                raise ValueError("invalid gold token span")
            offsets = w.offsets[i:j + 1]
            if (any(x is None or x[0] != offsets[0][0] for x in offsets)
                    or any(a[2] > b[1] for a, b in zip(offsets, offsets[1:]))):
                raise ValueError("gold span crosses a non-buyer token or message")
        all_pairs.append(pairs)
    # Each row has at least one valid pair: empty-gold windows use (CLS, CLS).
    # Padding gathers CLS, then is masked before logsumexp; no row is all -inf.
    width = max(map(len, all_pairs))
    pair_starts = [([i for i, _ in pairs] + [0] * (width - len(pairs)))
                   for pairs in all_pairs]
    pair_ends = [([j for _, j in pairs] + [0] * (width - len(pairs)))
                 for pairs in all_pairs]
    pair_mask = [([True] * len(pairs) + [False] * (width - len(pairs)))
                 for pairs in all_pairs]
    start_indices = torch.tensor(pair_starts, dtype=torch.long, device=starts.device)
    end_indices = torch.tensor(pair_ends, dtype=torch.long, device=starts.device)
    mask = torch.tensor(pair_mask, dtype=torch.bool, device=starts.device)
    pair_scores = start_lp.gather(1, start_indices) + end_lp.gather(1, end_indices)
    nll = -torch.logsumexp(pair_scores.masked_fill(~mask, float("-inf")), dim=1)
    if method == "joint":
        labels = presence.new_tensor([float(bool(w.gold)) for w in windows])
        nll = 0.4 * nll + 0.2 * torch.nn.functional.binary_cross_entropy_with_logits(
            presence, labels, reduction="none")
    return nll


def fit_predict(train_rows, rows, *, method, progress=None):
    """Fit QA and return one (message, start, exclusive end, margin) per row.

    Prediction rows are copied using only payload and vertical. Unrepresentable
    training dialogues (no windows) are excluded. Fails if no training windows
    remain; never silently substitutes an unfitted or constant model.
    """
    if method not in ("qa", "joint"):
        raise ValueError("method must be 'qa' or 'joint'")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable")
    if not rows:
        return []
    from approaches.v8 import v8_data

    torch = neural._runtime()
    tokenizer, encoder, _ = neural._load_base(torch)
    train = []
    dialogue_count = 0
    for row in train_rows:
        clean = {key: row[key] for key in ("payload", "vertical", "target")}
        windows = v8_data.build_windows(clean, tokenizer, labeled=True)
        if windows:
            dialogue_count += 1
            train.extend((w, 1.0 / len(windows)) for w in windows)
    if not train:
        raise ValueError("no representable training windows")
    held = []
    for index, row in enumerate(rows):
        clean = {key: row[key] for key in ("payload", "vertical")}
        held.extend((index, w) for w in v8_data.build_windows(clean, tokenizer, labeled=False))

    model = _model(torch, encoder, method).to("cuda")
    groups = []
    for head in (False, True):
        for decay in (False, True):
            params = [p for name, p in model.named_parameters()
                      if (not name.startswith("encoder.")) == head
                      and (not (name.endswith("bias") or "LayerNorm" in name)) == decay]
            if params:
                groups.append({"params": params, "lr": HEAD_LR if head else ENCODER_LR,
                               "weight_decay": 0.01 if decay else 0.0})
    optimizer = torch.optim.AdamW(groups, foreach=False, fused=False)
    rng = random.Random(SEED)
    # Shuffle, then sort small pools by length to limit padding without fixed
    # length-order bias. Each window appears exactly once per epoch.
    for epoch in range(EPOCHS):
        order = list(range(len(train)))
        rng.shuffle(order)
        batches = []
        for pos in range(0, len(order), BATCH_SIZE * 32):
            pool = sorted(order[pos:pos + BATCH_SIZE * 32], key=lambda k: len(train[k][0].ids))
            batches.extend(pool[i:i + BATCH_SIZE] for i in range(0, len(pool), BATCH_SIZE))
        rng.shuffle(batches)
        model.train()
        epoch_loss = 0.0
        for indices in batches:
            windows = [train[i][0] for i in indices]
            ids, attention, segments, legal = _batch(torch, windows, tokenizer.pad_token_id, "cuda")
            optimizer.zero_grad(set_to_none=True)
            starts, ends, presence = model(ids, attention, segments)
            losses = _loss(torch, starts, ends, presence, legal, windows, method)
            weights = losses.new_tensor([train[i][1] for i in indices])
            # Fixed global normalization, not per-batch weight normalization:
            # the full-epoch objective is the mean of dialogue means.
            loss = (losses * weights).sum() * (len(train) / (dialogue_count * BATCH_SIZE))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_loss += float((losses.detach() * weights).sum())
        if progress is not None:
            progress({"epoch": epoch + 1, "epochs": EPOCHS,
                      "train_loss": epoch_loss / dialogue_count})

    result = [None] * len(rows)
    model.eval()
    with torch.inference_mode():
        order = sorted(range(len(held)), key=lambda k: len(held[k][1].ids))
        for pos in range(0, len(order), BATCH_SIZE):
            items = [held[k] for k in order[pos:pos + BATCH_SIZE]]
            windows = [w for _, w in items]
            ids, attention, segments, _ = _batch(torch, windows, tokenizer.pad_token_id, "cuda")
            starts, ends, presence = model(ids, attention, segments)
            starts, ends = starts.cpu().tolist(), ends.cpu().tolist()
            presences = [None] * len(items) if presence is None else presence.cpu().tolist()
            for (row_index, window), s, e, p in zip(items, starts, ends, presences):
                span = decode(window, s, e, p)
                if span is None:
                    continue
                i, j, margin = span
                first, last = window.offsets[i], window.offsets[j]
                candidate = (first[0], first[1], last[2], margin)
                if result[row_index] is None or margin > result[row_index][3]:
                    result[row_index] = candidate
    return result
