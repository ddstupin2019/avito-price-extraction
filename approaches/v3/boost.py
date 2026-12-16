"""V3 CPU candidate classifier. No selection threshold or persisted model.

Candidates are caller-supplied, including any overlapping alternatives. Training
labels use exact text equality; only training rows' target fields are accessed.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Sequence

from catboost import CatBoostClassifier

from approaches.v1.prices import Candidate

SEED = 42
ITERATIONS = 300
THREADS = 2
VERTICALS = ("Goods", "Realty", "Transport", "Services")
REASONS = ("offer", "budget", "standalone", "inclusive_offer", "small_bare_number",
           "delivery", "exchange", "discount", "rejected", "historical", "price_query",
           "lower_bound", "inherited_scale", "range_upper")
PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"бюджет|максим|потолок|не\s+(?:дороже|больше|выше)",
    r"купл|покуп|забер|возьм|беру|берем|берём",
    r"готов|могу|предлага|предлож|дам\b|даю|заплачу|устро|соглас",
    r"цен[аыуеы]?|стоим|стоит|сколько|дорог",
    r"скид|скин|сброс|уступ|торг|подвин",
    r"достав|пересыл|курьер|отправ",
    r"обмен|доплат",
    r"не\s+(?:готов|купл|возьм|забер|могу|буду|дам|потян|устраива)",
    r"раньше|купил|покупал|продал|магазин|объявлен",
    r"руб|₽|\bр\.?\b|доллар|евро|\$|€",
    r"тыс|тысяч|млн|миллион|лям|\d\s*[кk]\b",
    r"%|процент|км\b|кг\b|метр|м[²2³3]|шт\b|штук|лет\b|год|час|дней|этаж",
    r"\?|\b(?:ли|можно)\b",
))


def _flags(text: str) -> list[float]:
    return [float(bool(pattern.search(text))) for pattern in PATTERNS]


def _features(messages: list[dict], vertical: str, candidates: Sequence[Candidate],
              candidate: Candidate) -> list[float]:
    text = messages[candidate.index]["text"]
    left = text[max(0, candidate.start - 80):candidate.start]
    right = text[candidate.end:candidate.end + 80]
    same = [c for c in candidates if c.index == candidate.index]
    overlaps = [c for c in same if c is not candidate and c.start < candidate.end
                and c.end > candidate.start]
    values = [max(0.0, c.value) for c in candidates]
    value = max(0.0, candidate.value)
    maximum = max(values, default=0.0)
    offers = [c.value for c in candidates if {"offer", "budget"}.intersection(c.reasons)]
    offer_max = max(offers, default=0.0)
    counts = Counter(c.text for c in candidates)
    neighbors = []
    for offset in (-2, -1, 1, 2):
        index = candidate.index + offset
        if 0 <= index < len(messages):
            message = messages[index]
            context = message["text"][-160:] if offset < 0 else message["text"][:160]
            neighbors.extend([1.0, float(message["side"]), *_flags(context)])
        else:
            neighbors.extend([0.0] * (2 + len(PATTERNS)))
    return [
        *(float(vertical == item) for item in VERTICALS),
        candidate.confidence, math.log1p(value), value / max(maximum, 1.0),
        value / max(offer_max, value, 1.0),
        sum(v > value for v in values) / len(values),
        sum(c.value > value for c in same) / len(same),
        sum(v > value for v in offers) / max(len(offers), 1),
        float(value == maximum), float(value == offer_max and bool(offers)),
        len(candidates), len(same), len(overlaps), counts[candidate.text],
        sum(c.start <= candidate.start and c.end >= candidate.end for c in overlaps),
        sum(c.start >= candidate.start and c.end <= candidate.end for c in overlaps),
        max((c.confidence for c in overlaps), default=0.0),
        candidate.index / max(len(messages) - 1, 1), len(messages),
        candidate.start / max(len(text), 1), candidate.end / max(len(text), 1),
        len(candidate.text), len(text), float("?" in text),
        float(any(ch.isdigit() for ch in candidate.text)),
        float(any(ch.isalpha() for ch in candidate.text)),
        *(float(reason in candidate.reasons) for reason in REASONS),
        *_flags(candidate.text), *_flags(left), *_flags(right), *_flags(text),
        *neighbors,
    ]


def _prepare(rows: Sequence[dict], groups: Sequence[Sequence[Candidate]]) -> list[list[float]]:
    if len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    features = []
    for row, candidates in zip(rows, groups):
        messages = json.loads(row["payload"])
        features.extend(_features(messages, row["vertical"], candidates, candidate)
                        for candidate in candidates)
    return features


def fit_model(train_rows: Sequence[dict], train_groups: Sequence[Sequence[Candidate]]):
    """Fit the V3 candidate classifier, or return its constant probability."""
    train_features = _prepare(train_rows, train_groups)
    labels = []
    for row, group in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    if len(set(labels)) < 2:
        return float(labels[0]) if labels else 0.0
    model = CatBoostClassifier(iterations=ITERATIONS, depth=6, learning_rate=0.05,
                               random_seed=SEED, thread_count=THREADS,
                               task_type="CPU", verbose=False, allow_writing_files=False)
    model.fit(train_features, labels)
    return model


def predict_model(model, rows: Sequence[dict], groups: Sequence[Sequence[Candidate]]) -> list[list[float]]:
    """Return nested candidate probabilities, preserving row and group order."""
    features = _prepare(rows, groups)
    if isinstance(model, (int, float)):
        probabilities = [float(model)] * len(features)
    elif not features:
        probabilities = []
    else:
        positive = list(model.classes_).index(1)
        probabilities = [float(p[positive]) for p in
                         model.predict_proba(features, thread_count=THREADS)]
    result = []
    offset = 0
    for group in groups:
        result.append(probabilities[offset:offset + len(group)])
        offset += len(group)
    return result


def save_model(model, path):
    """Save a trained model as native CBM at path; return JSON-serializable state."""
    if isinstance(model, (int, float)):
        return {"kind": "constant", "value": float(model)}
    model.save_model(str(path), format="cbm")
    return {"kind": "trained"}


def load_model(path, state):
    """Restore either a scalar constant or a native CatBoost model (never pickle)."""
    if state.get("kind") == "constant":
        return float(state["value"])
    if state.get("kind") != "trained":
        raise ValueError("unknown boost model state")
    model = CatBoostClassifier()
    model.load_model(str(path), format="cbm")
    return model


def fit_predict(train_rows: Sequence[dict], rows: Sequence[dict],
                train_candidates: Sequence[Sequence[Candidate]],
                candidates: Sequence[Sequence[Candidate]]) -> list[list[float]]:
    """Fit on training candidates and return candidate probabilities in input order.

    Empty or one-class training candidates yield constant 0 or the sole label.
    Prediction rows are read exclusively for payload and vertical.
    """
    train_features = _prepare(train_rows, train_candidates)
    prediction_features = _prepare(rows, candidates)
    labels = []
    for row, group in zip(train_rows, train_candidates):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    if not prediction_features:
        return [[] for _ in rows]
    if len(set(labels)) < 2:
        probabilities = [float(labels[0]) if labels else 0.0] * len(prediction_features)
    else:
        model = CatBoostClassifier(iterations=ITERATIONS, depth=6, learning_rate=0.05,
                                   random_seed=SEED, thread_count=THREADS,
                                   task_type="CPU", verbose=False, allow_writing_files=False)
        model.fit(train_features, labels)
        positive = list(model.classes_).index(1)
        probabilities = [float(p[positive]) for p in
                         model.predict_proba(prediction_features, thread_count=THREADS)]
    result = []
    offset = 0
    for group in candidates:
        result.append(probabilities[offset:offset + len(group)])
        offset += len(group)
    return result
