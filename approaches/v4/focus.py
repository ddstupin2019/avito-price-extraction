"""CPU sparse, cue-centred candidate probabilities complementary to V3.

Only the supplied training targets supervise the model. Vocabulary/IDF and the
regularized classifier are local to each call; candidate extraction, selection
thresholds, file access and persisted/global data state are deliberately absent.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from typing import Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from approaches.v1.prices import Candidate


SEED = 42
REGULARIZATION = 12.0
CHAR_WEIGHT = 2.0
WORD_WEIGHT = 2.0
CHAR_FEATURES = 65000
WORD_FEATURES = 45000
CHAR_RANGE = (3, 5)
MIN_DF = 2
MAX_ITER = 400
_TOKEN = re.compile(r"[а-яa-z]+|#|[?!%₽$€]", re.I)
_LATIN = str.maketrans("aceopxyABCEHKMOPTXY", "асеорхуАВСЕНКМОРТХУ")
_CUES = tuple(re.compile(pattern) for pattern in (
    r"купл|покуп|забер|возьм|беру|берем",
    r"бюджет|максим|потолок|не\s+(?:дороже|больше|выше)",
    r"готов|могу|предлага|предлож|дам\b|даю|заплачу|устро|соглас",
    r"скид|скин|сброс|уступ|торг|подвин",
    r"достав|пересыл|курьер|отправ",
    r"обмен|доплат",
    r"стоит|стоим|сколько|цен[аыуе]|дорог",
    r"не\s+(?:готов|купл|возьм|забер|могу|буду|дам|потян|устраива)",
    r"раньше|купил|покупал|продал|магазин|объявлен",
    r"процент|%|час|день|дня|дней|месяц|метр|штук|кг\b|км\b",
))


def _normalize(text: str) -> str:
    """Normalize features only, never the source span returned by the caller."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"https?://\S+|www\.\S+|<[^>]*>|\[[^\]]*\]|\{[^}]*\}", " ~ ", text)
    text = re.sub(r"[а-яa-z]+", lambda m: m[0].translate(_LATIN)
                  if re.search(r"[а-я]", m[0]) else m[0], text)
    text = re.sub(r"\d+(?:[.,]\d+)*", "#", text)
    text = re.sub(r"([а-яa-z!?.,])\1{2,}", r"\1\1", text)
    return " ".join(text.split())


def _log(value: float, cap: float) -> float:
    return min(math.log1p(max(value, 0.0)) / math.log1p(cap), 1.0)


def _lexical(prefix: str, text: str, limit: int = 18) -> list[str]:
    words = _TOKEN.findall(text)[:limit]
    result = [f"{prefix}:w:{word}" for word in words]
    result.extend(f"{prefix}:p:{word[:5]}" for word in words if len(word) > 5)
    result.extend(f"{prefix}:b:{a[:5]}_{b[:5]}" for a, b in zip(words, words[1:]))
    return result


def _char_ngrams(document: tuple[str, str, str]):
    left, shape, right = document
    yield "bias"
    for scope, text in (("all", f"{left} @{shape}@ {right}"),
                        ("left", left[-32:] + " @"),
                        ("right", "@ " + right[:32])):
        for width in range(CHAR_RANGE[0], CHAR_RANGE[1] + 1):
            for start in range(len(text) - width + 1):
                yield f"{scope}:{text[start:start + width]}"


def _prepare(rows: Sequence[dict], groups: Sequence[Sequence[Candidate]]) -> list[tuple]:
    if len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    prepared = []
    for row, group in zip(rows, groups):
        if not group:
            continue
        messages = json.loads(row["payload"])
        vertical = row["vertical"]
        normalized = [_normalize(message["text"]) for message in messages]
        by_message: dict[int, list[Candidate]] = {}
        for candidate in group:
            by_message.setdefault(candidate.index, []).append(candidate)
        maximum = max(c.value for c in group)
        offer_max = max((c.value for c in group if {"offer", "budget"}.intersection(c.reasons)),
                        default=maximum)
        frequencies = Counter(c.text for c in group)
        for candidate in group:
            text = messages[candidate.index]["text"]
            left = _normalize(text[max(0, candidate.start - 180):candidate.start])[-100:]
            right = _normalize(text[candidate.end:candidate.end + 180])[:100]
            shape = _normalize(candidate.text)
            same = by_message[candidate.index]
            others = [c for c in same if c.start != candidate.start or c.end != candidate.end]
            overlaps = [c for c in others if c.start < candidate.end and c.end > candidate.start]
            numbers = {
                "confidence": candidate.confidence,
                "value": _log(candidate.value, 1e9),
                "relative_max": candidate.value / max(maximum, 1.0),
                "relative_offer": min(candidate.value / max(offer_max, 1.0), 1.0),
                "highest": float(candidate.value == maximum),
                "highest_offer": float(candidate.value == offer_max),
                "higher": sum(c.value > candidate.value for c in group) / len(group),
                "higher_here": sum(c.value > candidate.value for c in same) / len(same),
                "count": _log(len(group), 30),
                "count_here": _log(len(same), 10),
                "repeated": frequencies[candidate.text] / len(group),
                "message_position": candidate.index / max(len(messages) - 1, 1),
                "message_count": _log(len(messages), 100),
                "start": candidate.start / max(len(text), 1),
                "end": candidate.end / max(len(text), 1),
                "length": _log(len(candidate.text), 50),
                "message_length": _log(len(text), 2000),
                "left_length": _log(candidate.start, 1000),
                "right_length": _log(len(text) - candidate.end, 1000),
                "dot": float(candidate.text.endswith(".")),
                "digits": float(any(ch.isdigit() for ch in candidate.text)),
                "letters": float(any(ch.isalpha() for ch in candidate.text)),
                "overlaps": _log(len(overlaps), 5),
                "contained": float(any(c.start <= candidate.start and c.end >= candidate.end
                                       for c in overlaps)),
                "contains": float(any(c.start >= candidate.start and c.end <= candidate.end
                                      for c in overlaps)),
                "same_value_variant": float(any(c.value == candidate.value for c in overlaps)),
                "higher_later": float(any(c.value > candidate.value and c.index > candidate.index
                                          for c in group)),
                "higher_earlier": float(any(c.value > candidate.value and c.index < candidate.index
                                            for c in group)),
                "q_left": float("?" in left[-25:]),
                "q_right": float("?" in right[:25]),
            }
            for name, context in (("l", left[-50:]), ("r", right[:50])):
                for i, pattern in enumerate(_CUES):
                    numbers[f"{name}:cue{i}"] = float(bool(pattern.search(context)))
            features = {"vertical": vertical, "shape": shape,
                        "value_bin": str(int(math.log10(max(candidate.value, 1.0)))),
                        f"{vertical}:value_bin": str(int(math.log10(max(candidate.value, 1.0))))}
            features.update(numbers)
            features.update({f"{vertical}:{key}": value for key, value in numbers.items()})
            for reason in candidate.reasons:
                features[f"reason:{reason}"] = 1.0
                features[f"{vertical}:reason:{reason}"] = 1.0
            words = _lexical("l", left) + _lexical("r", right)
            words.extend(f"{vertical}:{word}" for word in list(words) if ":b:" not in word)
            words.append("bias")
            left_words = _TOKEN.findall(left)
            right_words = _TOKEN.findall(right)
            for side, tokens in (("l", left_words[::-1]), ("r", right_words)):
                for distance, word in enumerate(tokens[:4]):
                    for stem in (word, word[:4]):
                        key = f"adj:{side}{distance}:{stem}"
                        words.extend((key, f"{vertical}:{key}"))
                if tokens:
                    words.append(f"edge:{side}:{'_'.join(w[:5] for w in tokens[:3])}")
            if left_words and right_words:
                words.append(f"bridge:{left_words[-1][:5]}_{right_words[0][:5]}")
            for offset in (-2, -1, 1, 2):
                index = candidate.index + offset
                if 0 <= index < len(messages):
                    role = "seller" if messages[index]["side"] else "buyer"
                    context = normalized[index][-180:] if offset < 0 else normalized[index][:180]
                    prefix = f"near{offset}:{role}"
                    words.extend(_lexical(prefix, context))
                    features[prefix] = 1.0
                    for i, pattern in enumerate(_CUES):
                        features[f"{prefix}:cue{i}"] = float(bool(pattern.search(context)))
            # Mark BOTH boundaries so denomination/dot variants remain distinguishable.
            local = (left[-64:], shape, right[:64])
            prepared.append((local, " ".join(words), features))
    return prepared


def _fit_prepared(prepared: Sequence[tuple], labels: Sequence[int]):
    """Private split for bounded experiments; all learned transforms fit here."""
    numeric = DictVectorizer(dtype=np.float32)
    chars = TfidfVectorizer(analyzer=_char_ngrams,
                           min_df=min(MIN_DF, len(prepared)), max_features=CHAR_FEATURES,
                           sublinear_tf=True, dtype=np.float32, lowercase=False)
    words = TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False,
                           min_df=min(MIN_DF, len(prepared)), max_features=WORD_FEATURES,
                           sublinear_tf=True, dtype=np.float32)
    matrix = hstack((numeric.fit_transform(item[2] for item in prepared),
                     CHAR_WEIGHT * chars.fit_transform(item[0] for item in prepared),
                     WORD_WEIGHT * words.fit_transform(item[1] for item in prepared)), format="csr")
    classifier = LogisticRegression(C=REGULARIZATION, solver="liblinear", penalty="l2",
                                    max_iter=MAX_ITER, tol=1e-4, random_state=SEED)
    with threadpool_limits(limits=1):
        classifier.fit(matrix, labels)
    return numeric, chars, words, classifier


def _predict_prepared(model, prepared: Sequence[tuple]) -> list[float]:
    numeric, chars, words, classifier = model
    result = []
    # Bound transient memory even for large caller prediction collections.
    for start in range(0, len(prepared), 4096):
        batch = prepared[start:start + 4096]
        matrix = hstack((numeric.transform(item[2] for item in batch),
                         CHAR_WEIGHT * chars.transform(item[0] for item in batch),
                         WORD_WEIGHT * words.transform(item[1] for item in batch)), format="csr")
        with threadpool_limits(limits=1):
            result.extend(float(value) for value in classifier.predict_proba(matrix)[:, 1])
    return result


def fit_model(train_rows: Sequence[dict], train_groups: Sequence[Sequence[Candidate]]):
    """Fit the V4 sparse candidate model, or return its constant probability."""
    if len(train_rows) != len(train_groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    labels = []
    for row, group in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    if len(set(labels)) < 2:
        return float(labels[0]) if labels else 0.0
    return _fit_prepared(_prepare(train_rows, train_groups), labels)


def predict_model(model, rows: Sequence[dict], groups: Sequence[Sequence[Candidate]]) -> list[list[float]]:
    """Return nested candidate probabilities, preserving row and group order."""
    if len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    count = sum(map(len, groups))
    if isinstance(model, (int, float)):
        flat = [float(model)] * count
    elif not count:
        flat = []
    else:
        flat = _predict_prepared(model, _prepare(rows, groups))
    result = []
    offset = 0
    for group in groups:
        result.append(flat[offset:offset + len(group)])
        offset += len(group)
    return result


def fit_predict(train_rows: Sequence[dict], rows: Sequence[dict],
                train_candidates: Sequence[Sequence[Candidate]],
                candidates: Sequence[Sequence[Candidate]]) -> list[list[float]]:
    """Return one probability per supplied candidate, preserving both input orders.

    Prediction rows need only payload/vertical; identifiers and prediction targets
    are never accessed. Empty/one-class training yields the constant sole label
    (zero if there are no training candidates), just like boost.fit_predict.
    """
    if len(train_rows) != len(train_candidates) or len(rows) != len(candidates):
        raise ValueError("rows and candidate groups must have equal lengths")
    labels = []
    for row, group in zip(train_rows, train_candidates):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    count = sum(map(len, candidates))
    if not count:
        return [[] for _ in rows]
    if len(set(labels)) < 2:
        flat = [float(labels[0]) if labels else 0.0] * count
    else:
        model = _fit_prepared(_prepare(train_rows, train_candidates), labels)
        flat = _predict_prepared(model, _prepare(rows, candidates))
    result = []
    offset = 0
    for group in candidates:
        result.append(flat[offset:offset + len(group)])
        offset += len(group)
    return result
