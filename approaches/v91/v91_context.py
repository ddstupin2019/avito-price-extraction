"""Label-free V91 context ablations; V5 owns alignment and numeric features."""

import json
import re

from approaches.v5 import neural

METHODS = ("wide", "three", "long", "marked", "priority")
_NUMBERS = re.compile(
    r"\d{1,3}(?:\.\d{3}(?!\d))+(?:,\d+)?|"
    r"\d{1,3}(?:,\d{3}(?!\d))+(?:\.\d+)?|"
    r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3}(?!\d))+|\d+)(?:[.,]\d+)?")
_PRICE_CUE = re.compile(
    r"цен|стоим|руб|₽|\$|€|доллар|евро|бюджет|торг|скид|уступ|"
    r"предлага|запла|отдам|продам|куплю|заберу|\bза\s*\d", re.IGNORECASE)


def _validate(method):
    if method not in METHODS:
        raise ValueError(f"Unknown context method: {method!r}")


def _units(text, encode, marked):
    """Keep textual number markers atomic when cropping context."""
    if not marked:
        return [[token] for token in encode(text)]
    result, end = [], 0
    for match in _NUMBERS.finditer(text):
        result.extend([token] for token in encode(text[end:match.start()]))
        result.append(encode("<num>" + match.group() + "</num>"))
        end = match.end()
    result.extend([token] for token in encode(text[end:]))
    return result


def _crop(units, budget, *, tail=False):
    chosen, used = [], 0
    for unit in reversed(units) if tail else units:
        if used + len(unit) > budget:
            break
        chosen.append(unit)
        used += len(unit)
    if tail:
        chosen.reverse()
    return [token for unit in chosen for token in unit]


def _local(left, right, budget):
    before = _crop(left, budget // 2, tail=True)
    after = _crop(right, budget - len(before))
    before = _crop(left, budget - len(after), tail=True)
    return before, after


def _shares(lengths, budget):
    """Max-min fair content budgets, redistributing short messages' slack."""
    result = [0] * len(lengths)
    for position, index in enumerate(sorted(range(len(lengths)), key=lengths.__getitem__)):
        result[index] = min(lengths[index], budget // (len(lengths) - position))
        budget -= result[index]
    return result


def prepare(rows, groups, tokenizer, *, method):
    """Return flat neural tuples in V5 order, changing only context tokens.

    Reserve up to 48 short/64 long tokens for the current turn before admitting
    neighbors. Wide spends at most 80 tokens on adjacent turns; three shares its
    budget across +/-3. Long variants admit nearest turns in bounded chunks.
    Priority changes admission order, never chronological neighbor rendering.
    """
    _validate(method)
    baseline = iter(neural._prepare(rows, groups, tokenizer, v7=False))
    limit = 160 if method in ("wide", "three") else 384
    marked = method == "marked"

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, truncation=False)

    labels = {(past, side): encode(("до " if past else "после ")
                                   + ("продавец" if side else "покупатель") + ":")
              for past in (False, True) for side in (False, True)}
    minimum = min(map(len, labels.values())) + 2
    prepared = []
    for row, group in zip(rows, groups):
        if not group:
            continue
        messages = json.loads(row["payload"])
        cache = {}
        cues = {i: match for i, message in enumerate(messages)
                if (match := _PRICE_CUE.search(message["text"]))} if method == "priority" else {}

        def content(index, budget, past, focused=False, *,
                    cache=cache, messages=messages, cues=cues):
            if budget <= 0:
                return []
            key = (index, past, focused)
            if key not in cache:
                text = messages[index]["text"]
                if focused:
                    cue = cues[index]
                    number = _NUMBERS.search(text, max(0, cue.start() - 120),
                                             min(len(text), cue.end() + 120))
                    anchor = number or cue
                    left = _units(text[max(0, anchor.start() - 600):anchor.start()],
                                  encode, False)
                    core = encode(anchor.group())
                    right = _units(text[anchor.end():anchor.end() + 600], encode, False)
                else:
                    edge = text[-1200:] if past else text[:1200]
                    units = _units(edge, encode, marked)
                    left, core, right = (units, [], []) if past else ([], [], units)
                cache[key] = left, core, right
            left, core, right = cache[key]
            if len(core) >= budget:
                return core[:budget]
            before, after = _local(left, right, budget - len(core))
            return before + core + after

        for candidate in group:
            metadata = next(baseline)[4]
            current = messages[candidate.index]
            text = current["text"]
            role = "продавец" if current["side"] else "покупатель"
            header = encode(f"категория {row['vertical']}; сейчас {role}:")[:14]
            span = encode(candidate.text)
            left = _units(text[max(0, candidate.start - 600):candidate.start], encode, marked)
            right = _units(text[candidate.end:candidate.end + 600], encode, marked)
            budget = limit - len(header) - len(span) - 7
            reserve = min(48 if limit == 160 else 64, budget)
            before, after = _local(left, right, reserve)
            near_budget = budget - len(before) - len(after)
            if method == "wide":
                near_budget = min(80, near_budget)
            radius = 1 if method == "wide" else 3 if method == "three" else len(messages)
            indexes = [i for i in range(max(0, candidate.index - radius),
                                       min(len(messages), candidate.index + radius + 1))
                       if i != candidate.index]
            indexes.sort(key=lambda i: (abs(i - candidate.index), i))
            remaining, neighbors = near_budget, []
            costs = [i for i in indexes if i in cues]
            if costs:
                admitted, overhead = [], 0
                for index in costs:
                    label = labels[index < candidate.index, bool(messages[index]["side"])]
                    if overhead + len(label) + 1 + len(admitted) + 1 > remaining:
                        break
                    admitted.append((index, label))
                    overhead += len(label) + 1
                pool = remaining - overhead
                lengths = [len(content(i, pool, i < candidate.index, True))
                           for i, _ in admitted]
                for (index, label), share in zip(admitted, _shares(lengths, pool)):
                    part = content(index, share, index < candidate.index, True)
                    neighbors.append((index, label, part))
                    remaining -= len(label) + len(part) + 1
                indexes = [i for i in indexes if i not in cues]
            chunk = min(80, remaining // 2) if len(indexes) > 1 else remaining
            ordinary = []
            for position, index in enumerate(indexes):
                if remaining < minimum:
                    break
                past = index < candidate.index
                label = labels[past, bool(messages[index]["side"])]
                allowance = (remaining // (len(indexes) - position)
                             if method in ("wide", "three") else min(chunk, remaining))
                if allowance <= len(label) + 1:
                    continue
                part = content(index, allowance - len(label) - 1, past)
                if messages[index]["text"] and not part:
                    continue
                ordinary.append((index, label, part))
                remaining -= len(label) + len(part) + 1
            # Reuse slack from short turns rather than imposing a per-turn cap.
            for position, (index, label, part) in enumerate(ordinary):
                if not remaining:
                    break
                expanded = content(index, len(part) + remaining, index < candidate.index)
                remaining -= len(expanded) - len(part)
                ordinary[position] = (index, label, expanded)
            neighbors.extend(ordinary)
            near = [token for _, label, content in sorted(neighbors)
                    for token in label + content + [tokenizer.sep_token_id]]
            before, after = _local(left, right, budget - len(near))
            ids = [tokenizer.cls_token_id] + header + [tokenizer.sep_token_id] + before
            ids.append(tokenizer.mask_token_id)
            start = len(ids)
            ids.extend(span)
            end = len(ids)
            ids.extend([tokenizer.mask_token_id] + after + [tokenizer.sep_token_id])
            segment_start = len(ids)
            ids.extend(near + [tokenizer.sep_token_id])
            if len(ids) > limit:
                raise AssertionError("Protected context budget violated")
            prepared.append((ids, segment_start, start, end, metadata))
    return prepared


def fit_predict(train_rows, rows, train_candidates, candidates, *, method):
    """Use exactly the same context method for training and inference."""
    _validate(method)

    def callback(rows, groups, tokenizer):
        return prepare(rows, groups, tokenizer, method=method)

    return neural._fit_predict(train_rows, rows, train_candidates, candidates,
                               prepare_fn=callback)[0]
