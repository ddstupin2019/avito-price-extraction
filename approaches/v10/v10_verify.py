"""Services-only, rejection-only verifier for caller-supplied V5 OOF scores.

No extraction, base-model fitting, threshold search, data access or persistence.
The caller must supply inner OOF training and outer OOF held probabilities;
their provenance cannot be inferred from these arrays. Held target/ID fields
are never read. Labels concern the exact V5 winner, not candidate reachability.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from numbers import Real
from typing import Sequence

from approaches.v1 import prices
from approaches.v3 import v3
from approaches.v5 import v5


KEEP_THRESHOLD = 0.30  # Predeclared; keep strictly above this, never tune.
_RADIUS = 80
_NGRAM_RANGE = range(2, 6)
_OFFER = re.compile(
    r"предлага|предлож|готов|бюджет|максимум|потолок|рассчитыва|"
    r"могу\s+(?:дать|заплат)|куплю|заберу|возьму|\bдам\b", re.I)
_QUANTITY = re.compile(
    r"количеств|комплект|единиц|штук|\bшт\b|час|день|дня|дней|сут|"
    r"недел|месяц|метр|\b(?:см|кг)\b|за\s+(?:все|всё|кажд)", re.I)
_PRICE_QUERY = re.compile(
    prices._PRICE_QUERY.pattern + r"|сколько|какая\s+цена|какова\s+стоимость|"
    r"(?:цен\w*|стоим\w*|стоит).{0,30}\?|"
    r"\?.{0,30}(?:цен|стоим|стоит)", re.I)
_NUMBER = re.compile(prices._NUMBER)


def _validate(rows, groups, scores, name):
    """Validate all alignment/spans, even on rows not selected or on fallback."""
    try:
        probabilities = v5._check_alignment(rows, groups, scores, name)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: invalid aligned probability groups") from exc
    messages_by_row = []
    for i, (row, group) in enumerate(zip(rows, groups)):
        if not isinstance(row, Mapping) or row.get("vertical") != "Services":
            raise ValueError(f"{name}: Services-only rows required at row {i}")
        try:
            payload = row["payload"]
            if not isinstance(payload, str):
                raise ValueError("payload must be JSON text")
            messages = json.loads(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name}: invalid payload at row {i}") from exc
        if not isinstance(messages, list) or any(
                not isinstance(m, dict) or type(m.get("side")) is not bool
                or not isinstance(m.get("text"), str) for m in messages):
            raise ValueError(f"{name}: invalid speaker/text messages at row {i}")
        for candidate in group:
            try:
                valid = (
                    type(candidate.index) is int and type(candidate.start) is int
                    and type(candidate.end) is int
                    and 0 <= candidate.index < len(messages)
                    and messages[candidate.index]["side"] is False
                    and 0 <= candidate.start < candidate.end
                    <= len(messages[candidate.index]["text"])
                    and isinstance(candidate.text, str) and candidate.text != "NONE"
                    and messages[candidate.index]["text"][candidate.start:candidate.end]
                    == candidate.text
                    and all(isinstance(value, Real) and not isinstance(value, bool)
                            and math.isfinite(value)
                            for value in (candidate.value, candidate.confidence)))
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name}: invalid candidate at row {i}") from exc
            if not valid:
                raise ValueError(f"{name}: invalid buyer candidate/span at row {i}")
        messages_by_row.append(messages)
    return probabilities, messages_by_row


def _winner(group, probabilities):
    """Return (V5 answer, occurrence index), retaining first on a full key tie."""
    threshold = v3.THRESHOLDS["Services"]
    answer = v3._choose(group, probabilities, threshold)
    if answer == "NONE":
        return answer, None
    selected = max(
        (i for i, probability in enumerate(probabilities) if probability > threshold),
        key=lambda i: (probabilities[i], group[i].value, group[i].confidence,
                       group[i].index, group[i].start))
    if group[selected].text != answer:
        raise ValueError("V5 winning occurrence reconstruction mismatch")
    return answer, selected


def _seller_repeat(messages, candidate):
    """Prior seller literal repeat, never a piece of a larger numeric token.

    Thus 500 does not repeat 1500, 5000, 1 500 or 500.5. This is a literal
    signal, not an assertion that different spellings/units have equal values.
    """
    before = r"(?<!\w)" if candidate.text[0].isalpha() else r"(?<!\d)"
    after = r"(?!\w)" if candidate.text[-1].isalpha() else r"(?!\d)"
    literal = re.compile(before + re.escape(candidate.text) + after, re.I)
    for message in messages[:candidate.index]:
        if not message["side"]:
            continue
        text = message["text"]
        tokens = list(_NUMBER.finditer(text))
        for match in literal.finditer(text):
            if not any(token.start() < match.end() and match.start() < token.end()
                       and (token.start() < match.start() or token.end() > match.end())
                       for token in tokens):
                return True
    return False


def _char_features(features, channel, text):
    """Binary 2--5 character ngrams, L2-normalized separately per channel."""
    text = " ".join(text.lower().split())
    grams = {text[i:i + n] for n in _NGRAM_RANGE
             for i in range(len(text) - n + 1)}
    weight = 1.0 / math.sqrt(len(grams)) if grams else 0.0
    features.update((f"char:{channel}:{gram}", weight) for gram in grams)


def _features(messages, group, probabilities, selected):
    """Only message content/roles, candidate metadata and supplied scores."""
    candidate = group[selected]
    text = messages[candidate.index]["text"]
    left = text[max(0, candidate.start - _RADIUS):candidate.start]
    right = text[candidate.end:candidate.end + _RADIUS]
    local = left + " " + candidate.text[:_RADIUS] + " " + right
    features = {
        "score": probabilities[selected],
        # Competing occurrences, including another occurrence of the same text.
        "margin": probabilities[selected] - max(
            (p for j, p in enumerate(probabilities) if j != selected), default=0.0),
        "seller_prior_whole_number_repeat": float(_seller_repeat(messages, candidate)),
        "role:buyer": 1.0,
    }
    _char_features(features, "buyer_local",
                   left + " <price> " + candidate.text[:_RADIUS] + " </price> " + right)
    contexts = [("buyer_local", local)]
    for name, index in (("previous", candidate.index - 1),
                        ("next", candidate.index + 1)):
        exists = 0 <= index < len(messages)
        features[f"{name}:exists"] = float(exists)
        if not exists:
            continue
        message = messages[index]
        role = "seller" if message["side"] else "buyer"
        features[f"{name}:role:{role}"] = 1.0
        snippet = (message["text"][-2 * _RADIUS:] if name == "previous"
                   else message["text"][:2 * _RADIUS])
        channel = f"{name}:{role}"
        _char_features(features, channel, snippet)
        contexts.append((channel, snippet))
    for channel, context in contexts:
        for name, pattern in (("offer", _OFFER), ("quantity", _QUANTITY),
                              ("price_query", _PRICE_QUERY)):
            features[f"{channel}:{name}"] = float(bool(pattern.search(context)))
        features[f"{channel}:question"] = float("?" in context)
    return features


def verify(
    train_rows: Sequence[dict[str, str]],
    train_groups: Sequence[Sequence[prices.Candidate]],
    train_scores: Sequence[Sequence[float]],
    rows: Sequence[dict[str, str]],
    groups: Sequence[Sequence[prices.Candidate]],
    scores: Sequence[Sequence[float]],
) -> list[str]:
    """Return original V5 winner or NONE, aligned with Services-only ``rows``.

    Scores are already-blended V5 probabilities, one per candidate occurrence;
    no candidate deduplication/reordering is allowed. All payloads use the
    project's JSON list of {side: bool, text: str}, False=buyer, True=seller.
    All candidates must be finite-valued exact buyer spans. Selected training
    rows require nonempty string targets; other targets and all IDs are unused.

    Fit fixed L2 logistic regression (C=.3) on selected inner-OOF train winners
    only, label 1 iff winner.text == target exactly. Infer on selected held
    winners only. Keep iff P(correct) > .30; never replace by another price.
    Empty/one-class selected training unconditionally preserves V5 (even when
    that sole class is incorrect). Inputs are validated before this fallback.
    OOF/group isolation is the caller's responsibility. No tuning or I/O.
    """
    train_probabilities, train_messages = _validate(
        train_rows, train_groups, train_scores, "train")
    probabilities, messages = _validate(rows, groups, scores, "held")
    selected_train, labels = [], []
    for i, (row, group, values) in enumerate(zip(train_rows, train_groups,
                                                train_probabilities)):
        answer, selected = _winner(group, values)
        if selected is None:
            continue
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("Selected training rows require nonempty string targets")
        labels.append(int(answer == target))
        selected_train.append((i, selected))

    answers, selected_held = [], []
    for i, (group, values) in enumerate(zip(groups, probabilities)):
        answer, selected = _winner(group, values)
        answers.append(answer)
        if selected is not None:
            selected_held.append((i, selected))
    if len(set(labels)) < 2 or not selected_held:
        return answers

    # Lazy imports also leave empty/one-class fallback independent of sklearn.
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(
        _features(train_messages[i], train_groups[i], train_probabilities[i], j)
        for i, j in selected_train)
    classifier = LogisticRegression(
        solver="liblinear", penalty="l2", C=0.3, max_iter=1000, random_state=42)
    held_matrix = vectorizer.transform(
        _features(messages[i], groups[i], probabilities[i], j)
        for i, j in selected_held)
    with threadpool_limits(limits=1):
        classifier.fit(matrix, labels)
        positive = list(classifier.classes_).index(1)
        keep = classifier.predict_proba(held_matrix)[:, positive]
    if len(keep) != len(selected_held) or any(
            not math.isfinite(float(p)) or not 0.0 <= p <= 1.0 for p in keep):
        raise ValueError("Verifier returned invalid or misaligned probabilities")
    for (i, _), probability in zip(selected_held, keep):
        if not probability > KEEP_THRESHOLD:
            answers[i] = "NONE"
    return answers
