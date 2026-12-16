"""CPU-only meta learners over aligned, out-of-fold V3/V4/V5 component scores.

Each distinct exact candidate string is one choice.  A training target absent
from its candidate group is unanswerable and is treated as NONE, not as a
positive price or a competition between irrelevant prices.  No feature reads
the row's identifier or target; labels are read separately during fitting.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

MODELS = ("stack", "rank", "gate", "experts")
_SCORES = ("logistic", "boost", "focus", "neural")
_VERTICALS = ("Goods", "Realty", "Transport", "Services")
_THRESHOLD = 0.35  # Fixed before evaluation; exact-text F1 rewards recall.
_OFFER = re.compile(r"предлага|предлож|готов|бюджет|куплю|заберу|возьму|дам|за\s*$", re.I)
_QUANTITY = re.compile(r"штук|шт\b|количеств|комплект|за\s+(?:все|всё|кажд|штук)|единиц", re.I)
_CONTEXT = {
    "offer": _OFFER,
    "quantity": _QUANTITY,
    "question": re.compile(r"\?"),
    "delivery": re.compile(r"достав|пересыл|курьер", re.I),
    "discount": re.compile(r"скид|торг|уступ", re.I),
    "negation": re.compile(r"\bне\b", re.I),
}


def _validate(rows, groups, scores, name):
    if len(rows) != len(groups):
        raise ValueError(f"{name}: rows and groups are misaligned")
    if not isinstance(scores, dict) or set(scores) != set(_SCORES):
        raise ValueError(f"{name}: expected exactly the four component scores")
    result = {}
    for key in _SCORES:
        source = scores[key]
        if len(source) != len(rows):
            raise ValueError(f"{name}: {key} row count is misaligned")
        result[key] = []
        for group, values in zip(groups, source):
            if len(group) != len(values):
                raise ValueError(f"{name}: {key} candidate count is misaligned")
            try:
                converted = [float(value) for value in values]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name}: invalid {key} probability") from exc
            if any(not math.isfinite(p) or p < 0 or p > 1 for p in converted):
                raise ValueError(f"{name}: {key} probabilities must be finite and in [0, 1]")
            result[key].append(converted)
    return result


def _baseline(values):
    # V3=(logistic+boost)/2, V4=(V3+focus)/2, V5=(V4+neural)/2.
    return (values[0] + values[1]) / 8 + values[2] / 4 + values[3] / 2


def _prepare(rows, groups, scores):
    prepared = []
    for i, (row, group) in enumerate(zip(rows, groups)):
        messages = json.loads(row["payload"])
        vertical = row["vertical"]
        by_text = {}
        for j, candidate in enumerate(group):
            # Preserve the first-seen string order, but use the strongest
            # occurrence's local context and scores as its representative.
            values = [scores[key][i][j] for key in _SCORES]
            entry = by_text.setdefault(candidate.text, [])
            entry.append((candidate, values))
        entries = []
        for text, occurrences in by_text.items():
            candidate, values = max(occurrences, key=lambda x: (_baseline(x[1]), x[0].confidence))
            entries.append((text, candidate, values, len(occurrences)))
        all_values = [[item[2][k] for item in entries] for k in range(4)]
        bases = [_baseline(item[2]) for item in entries]
        max_value = max((item[1].value for item in entries), default=1.0)
        result = []
        for j, (text, c, values, occurrences) in enumerate(entries):
            message = messages[c.index]["text"]
            context = message[max(0, c.start - 80):min(len(message), c.end + 80)]
            f = {"bias": 1.0, "baseline": bases[j], "baseline_sq": bases[j] ** 2,
                 "mean": sum(values) / 4, "spread": max(values) - min(values),
                 "variance": sum((v - sum(values) / 4) ** 2 for v in values) / 4,
                 "count": min(len(entries), 20) / 20, "repeat": min(occurrences, 5) / 5,
                 "confidence": c.confidence, "value": min(math.log1p(max(c.value, 0)) / 22, 1),
                 "relative_value": c.value / max(max_value, 1),
                 "message_pos": c.index / max(len(messages) - 1, 1),
                 "span_pos": c.start / max(len(message), 1),
                 "span_len": min(len(text), 40) / 40,
                 "value_rank": sum(other[1].value > c.value for other in entries) / max(len(entries) - 1, 1),
                 "baseline_rank": sum(x > bases[j] for x in bases) / max(len(entries) - 1, 1),
                 "baseline_margin": bases[j] - max((x for k, x in enumerate(bases) if k != j), default=0),
                 f"vertical:{vertical}": 1.0}
            for k, key in enumerate(_SCORES):
                f[f"score:{key}"] = values[k]
                f[f"rank:{key}"] = sum(x > values[k] for x in all_values[k]) / max(len(entries) - 1, 1)
                f[f"margin:{key}"] = values[k] - max((x for m, x in enumerate(all_values[k]) if m != j), default=0)
            for reason in c.reasons:
                f[f"reason:{reason}"] = 1.0
            for name, pattern in _CONTEXT.items():
                f[f"context:{name}"] = float(bool(pattern.search(context)))
            result.append((text, f, bases[j]))
        prepared.append(result)
    return prepared


def _fit(features, labels, weights=None, *, c=0.3, intercept=True):
    if not labels or len(set(labels)) == 1:
        return (None, float(labels[0]) if labels else 0.0)
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(features)
    model = LogisticRegression(solver="liblinear", C=c, max_iter=1000,
                               random_state=42, fit_intercept=intercept)
    with threadpool_limits(limits=1):
        model.fit(matrix, labels, sample_weight=weights)
    return vectorizer, model


def _prob(model, features):
    if not features:
        return []
    vectorizer, classifier = model
    if vectorizer is None:
        return [classifier] * len(features)
    with threadpool_limits(limits=1):
        return classifier.predict_proba(vectorizer.transform(features))[:, 1].tolist()


def _batch_prob(model, feature_groups):
    """Score all groups in one call, then restore their original boundaries."""
    flat = [feature for group in feature_groups for feature in group]
    probabilities = _prob(model, flat)
    result = []
    offset = 0
    for group in feature_groups:
        end = offset + len(group)
        result.append(probabilities[offset:end])
        offset = end
    return result


def _labels(rows, prepared):
    labels = []
    for row, choices in zip(rows, prepared):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("Training rows require non-empty targets")
        labels.append(target if target != "NONE" and any(text == target for text, _, _ in choices) else "NONE")
    return labels


def _fit_stack(prepared, labels, indices=None):
    if indices is None:
        indices = range(len(prepared))
    features, targets, weights = [], [], []
    for i in indices:
        choices = prepared[i]
        for text, f, _ in choices:
            features.append(f)
            targets.append(int(text == labels[i]))
            weights.append(1 / len(choices))
    return _fit(features, targets, weights)


def _select(choices, probabilities, threshold=_THRESHOLD):
    if not choices:
        return "NONE"
    best = max(range(len(choices)), key=lambda i: (probabilities[i], choices[i][2], -i))
    return choices[best][0] if probabilities[best] > threshold else "NONE"


def _group_features(choices, vertical):
    f = {f"vertical:{vertical}": 1.0, "count": min(len(choices), 20) / 20}
    if choices:
        ordered = sorted(choices, key=lambda x: x[2], reverse=True)
        f.update({f"top:{key}": value for key, value in ordered[0][1].items()})
        f["gap"] = ordered[0][2] - (ordered[1][2] if len(ordered) > 1 else 0)
        f["mean_baseline"] = sum(x[2] for x in choices) / len(choices)
    return f


def _difference(left, right):
    return {key: left.get(key, 0.0) - right.get(key, 0.0)
            for key in sorted(left.keys() | right.keys())}


def _rank(train, labels, test):
    # Pairwise logistic ranking: only gold-vs-competitor pairs within the same
    # query, including the explicit NONE alternative. Reversed pairs remove
    # orientation bias. Equal total weight per nonempty dialogue.
    features, targets, weights = [], [], []
    for choices, gold in zip(train, labels):
        alternatives = [(text, f) for text, f, _ in choices] + [("NONE", {"is_none": 1.0})]
        winner = next(f for text, f in alternatives if text == gold)
        losers = [f for text, f in alternatives if text != gold]
        for loser in losers:
            features.extend((_difference(winner, loser), _difference(loser, winner)))
            targets.extend((1, 0))
            weights.extend((1 / (2 * len(losers)),) * 2)
    model = _fit(features, targets, weights, intercept=False)
    none = {"is_none": 1.0}
    # A linear pairwise model gives transitive utilities; comparing against
    # NONE therefore selects exactly the highest-utility distinct choice.
    probabilities = _batch_prob(model, [[_difference(f, none) for _, f, _ in choices]
                                        for choices in test])
    return [_select(choices, probs, threshold=0.5)
            for choices, probs in zip(test, probabilities)]


def fit_gate(train_rows, train_groups, train_scores):
    """Fit V6's presence gate and positive-only candidate selector on CPU."""
    train_scores = _validate(train_rows, train_groups, train_scores, "train")
    train = _prepare(train_rows, train_groups, train_scores)
    labels = _labels(train_rows, train)
    gate = _fit([_group_features(g, row["vertical"])
                 for row, g in zip(train_rows, train)],
                [int(label != "NONE") for label in labels])
    positive = [i for i, label in enumerate(labels) if label != "NONE"]
    selector = _fit_stack(train, labels, positive)
    return gate, selector


def apply_gate(pair, rows, groups, scores):
    """Apply a fitted V6 gate/selector pair using the existing decision policy."""
    scores = _validate(rows, groups, scores, "prediction")
    test = _prepare(rows, groups, scores)
    gate, selector = pair
    present = _prob(gate, [_group_features(g, row["vertical"])
                           for row, g in zip(rows, test)])
    features = [[f for _, f, _ in g] if p > _THRESHOLD else []
                for g, p in zip(test, present)]
    selected = _batch_prob(selector, features)
    return [_select(g, probs, threshold=-1) if p > _THRESHOLD else "NONE"
            for g, probs, p in zip(test, selected, present)]


def predict(method, train_rows, train_groups, train_scores, rows, groups, scores):
    """Fit one fixed CPU meta learner and return exact candidate text or NONE."""
    if method not in MODELS:
        raise ValueError(f"Unknown meta learner: {method}")
    train_scores = _validate(train_rows, train_groups, train_scores, "train")
    scores = _validate(rows, groups, scores, "prediction")
    train = _prepare(train_rows, train_groups, train_scores)
    test = _prepare(rows, groups, scores)
    labels = _labels(train_rows, train)
    if method == "rank":
        return _rank(train, labels, test)
    if method == "gate":
        return apply_gate(fit_gate(train_rows, train_groups, train_scores),
                          rows, groups, scores)
    pooled = _fit_stack(train, labels)
    experts = {}
    if method == "experts":
        for vertical in _VERTICALS:
            indices = [i for i, row in enumerate(train_rows) if row["vertical"] == vertical]
            counts = Counter(labels[i] != "NONE" for i in indices)
            if counts[True] >= 3 and counts[False] >= 3:
                experts[vertical] = (_fit_stack(train, labels, indices), len(indices) / (len(indices) + 50))
    feature_groups = [[f for _, f, _ in choices] for choices in test]
    probabilities = _batch_prob(pooled, feature_groups)
    for vertical, (expert, weight) in experts.items():
        indices = [i for i, row in enumerate(rows) if row["vertical"] == vertical]
        expert_probs = _batch_prob(expert, [feature_groups[i] for i in indices])
        for i, values in zip(indices, expert_probs):
            probabilities[i] = [(1 - weight) * p + weight * q
                                for p, q in zip(probabilities[i], values)]
    return [_select(choices, probs) for choices, probs in zip(test, probabilities)]
