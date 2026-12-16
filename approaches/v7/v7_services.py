"""Opt-in V7 Services features and training weights; no selection or I/O."""
from __future__ import annotations

import json
import re

from approaches.v1 import prices
from approaches.v2 import selector
from approaches.v3 import v3
from approaches.v7 import v7_features


# These are independent evidence features, not rules for rejecting a candidate.
_CUES = {
    "time": r"(?<!\w)(?:час\w*|минут\w*|дн(?:я|ей|и)\b|день\b|недел\w*|месяц\w*|лет\b|год\w*|сут\w*|врем\w*|срок\w*|\d{1,2}:\d{2})(?!\w)",
    "quantity": r"(?<!\w)(?:шт\.?|штук\w*|количеств\w*|размер\w*|длин\w*|ширин\w*|высот\w*|площад\w*|метр\w*|кв\.?\s*м|м[²2³3]|см|мм|кг|литр\w*|точек|розеток)(?!\w)",
    "estimate": r"(?<!\w)(?:смет\w*|оцен\w*|расч[её]т\w*|примерн\w*|ориентировочн\w*|прайс\w*|цитат\w*|quote\w*|estimate\w*)(?!\w)",
    "quotation": r"[«»\"“”„]",
    "third_party": r"(?<!\w)(?:материал\w*|запчаст\w*|достав\w*|аренд\w*|друг(?:ой|ого|ие)\s+мастер\w*|подрядчик\w*|конкурент\w*)(?!\w)",
    "question": r"\?|(?<!\w)(?:сколько|какая|каков\w*|подскаж\w*|стоимост\w*|цен\w*|стоит\s+ли)(?!\w)",
    "offer": r"(?<!\w)(?:бюджет\w*|предлага\w*|предлож\w*|готов\w*|могу\s+(?:дать|заплатить|предложить)|дам|заплачу|рассчитыва\w*|потолок)(?!\w)",
}
_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in _CUES.items()}


def _context_features(messages, candidate, group=None):
    text = messages[candidate.index]["text"]
    left = text[max(0, candidate.start - 48):candidate.start]
    right = text[candidate.end:candidate.end + 48]
    span = text[candidate.start:candidate.end]
    features = {"v7:services:rate:adjacent": float(v7_features.flags(
        messages, [candidate] if group is None else group, candidate, "Services")["unit"])}
    for name, pattern in _PATTERNS.items():
        for side, part in (("left", left), ("span", span), ("right", right)):
            features[f"v7:services:{name}:{side}"] = float(bool(pattern.search(part)))
    # Short directional contexts supplement selector's wider lexical windows.
    selector._words(features, "v7:services:left_short", left[-24:])
    selector._words(features, "v7:services:right_short", right[:24])
    return features


def _prepare(rows, groups, context):
    if len(rows) != len(groups):
        raise ValueError("Rows and candidate groups must have equal lengths")
    prepared = []
    for row, group in zip(rows, groups):
        messages = json.loads(row["payload"])
        feature_rows = []
        for candidate in group:
            features = selector._features(messages, row["vertical"], group, candidate, v7=True)
            if context and row["vertical"] == "Services":
                features.update(_context_features(messages, candidate, group))
            feature_rows.append(features)
        prepared.append((group, feature_rows))
    return prepared


def logistic(train_rows, rows, train_groups, groups, *, context=False):
    """Fit selector's unchanged logistic model and return aligned probabilities."""
    training = _prepare(train_rows, train_groups, context)
    inference = _prepare(rows, groups, context)
    return v3._probabilities(selector._fit(train_rows, training), inference)


def _plausible_amount(messages, candidate, group=None):
    # Match the amount at its original offset, including a suffix outside an
    # alternative span. Do not treat an unrelated nearby amount as evidence.
    group = [candidate] if group is None else group
    flags = v7_features.flags(messages, group, candidate, "Services")
    if flags["currency"] or flags["scale"]:
        return True
    text = messages[candidate.index]["text"]
    match = prices._AMOUNT.match(text, candidate.start)
    return bool(match and match.end() >= candidate.end
                and (match.group("prefix") or match.group("currency") or match.group("scale"))
                and not any(other.index == candidate.index
                            and candidate.end <= other.start < match.end()
                            for other in group))


def weights(train_rows, train_groups, mode):
    """Return flat per-candidate weights in supplied row and candidate order."""
    if mode not in ("positive", "hard"):
        raise ValueError("mode must be 'positive' or 'hard'")
    if len(train_rows) != len(train_groups):
        raise ValueError("Rows and candidate groups must have equal lengths")
    result = []
    for row, group in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("Training rows require non-empty targets")
        gold = [c for c in group if c.text == target] if target != "NONE" else []
        messages = json.loads(row["payload"]) if mode == "hard" and row["vertical"] == "Services" else None
        for candidate in group:
            weight = 1.0
            if row["vertical"] == "Services":
                if gold and candidate.text == target:
                    weight = 1.5
                elif mode == "hard" and (target == "NONE" or (gold and all(
                        candidate.index != other.index or candidate.end <= other.start
                        or candidate.start >= other.end for other in gold))):
                    if ("offer" in candidate.reasons or "budget" in candidate.reasons
                            or _plausible_amount(messages, candidate, group)):
                        weight = 1.5
            result.append(weight)
    return result
