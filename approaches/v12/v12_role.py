"""Services-only, fold-local logistic classifier for buyer amount occurrences.

All transforms are fitted on training occurrences only.  Scores are probabilities;
selection and its threshold belong to the caller.  No row identifiers are used.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from approaches.v4 import focus
from approaches.v1 import prices
from approaches.v7 import v7_features


_OFFER = re.compile(r"\b(?:готов\w*|могу|предлага\w*|дам|даю|заплачу|бюджет\w*|рассчитыва\w*|устро\w*|соглас\w*)", re.I)
_QUERY = re.compile(r"\b(?:сколько|цен[аыуеой]*|стоим\w*|стоит|почем|какая цена)\b", re.I)
_QUOTE = re.compile(r"\b(?:вы\s+(?:сказали|писали|назвали|просили)|ваш[аиу]?\s+цен\w*|говорили|назвали|писали|озвучили|у\s+вас)\b", re.I)
_REJECT = re.compile(r"\b(?:дорого|много|нет|не\s+(?:устраива\w*|готов\w*|подходит|смогу)|отказ\w*)\b", re.I)
_ACCEPT = re.compile(r"\b(?:да|хорошо|соглас\w*|договорились|подходит|устраива\w*)\b", re.I)
_UNIT = re.compile(r"^\s*(?:[₽$€]|руб(?:л\w*)?\.?|р\.?|тыс\.?|к\b)*\s*(?:/|за\s+|в\s+|per\s+)(?:час\w*|ч\b|день|дня|дней|сут\w*|месяц\w*|метр\w*|м[²2]?\b|км\b|кг\b|шт\b|штук\w*|выезд\w*|сеанс\w*|работ\w*|услуг\w*|человек\w*|точк\w*)", re.I)
_QUANTITY = re.compile(r"^\s*(?:час\w*|минут\w*|дн(?:я|ей)|день|сут\w*|месяц\w*|лет|год\w*|шт\b|штук\w*|метр\w*|м[²2]?\b|км\b|кг\b|человек\w*|процент\w*|%)", re.I)


def _contains_amount(text, candidate):
    """Match a literal number without matching a digit substring of another."""
    digits = re.findall(r"\d+(?:[.,]\d+)?", candidate.text)
    if not digits:
        return False
    return bool(re.search(r"(?<!\d)" + re.escape(digits[0]) + r"(?!\d)", text))


def _features(messages, group, candidate, seller_amounts):
    text = messages[candidate.index]["text"]
    # Other distinct occurrences bound the local clause; overlapping span variants
    # are not alternatives and must not hide a cue beside the current amount.
    others = [c for c in group if c.index == candidate.index and
              (c.end <= candidate.start or c.start >= candidate.end)]
    left_bound = max([max(0, candidate.start - 90)] +
                     [c.end for c in others if c.end <= candidate.start])
    right_bound = min([min(len(text), candidate.end + 90)] +
                      [c.start for c in others if c.start >= candidate.end])
    left = text[left_bound:candidate.start]
    right = text[candidate.end:right_bound]
    near_left = re.split(r"[!?;\n]", left)[-1]
    near_right = re.split(r"[!?;\n]", right)[0]
    local = near_left[-55:] + " @ " + near_right[:55]
    previous = next((i for i in range(candidate.index - 1, -1, -1)
                     if messages[i]["side"] is True), None)
    following = next((i for i in range(candidate.index + 1, len(messages))
                      if messages[i]["side"] is True), None)
    prev_text = messages[previous]["text"] if previous is not None else ""
    response = messages[following]["text"] if following is not None else ""
    prev_values = seller_amounts.get(previous, ())
    same = any(math.isclose(c.value, candidate.value, rel_tol=1e-9, abs_tol=0.01)
               for c in prev_values)
    same_literal = _contains_amount(prev_text, candidate)
    flags = v7_features.flags(messages, group, candidate, "Services")
    alternative = [c for c in others if c.value > 0]
    higher = any(c.value > candidate.value for c in alternative)
    lower = any(c.value < candidate.value for c in alternative)
    features = {
        "confidence": candidate.confidence,
        "value": min(math.log1p(max(candidate.value, 0)) / math.log1p(1e9), 1),
        "position": candidate.index / max(1, len(messages) - 1),
        "local_position": candidate.start / max(1, len(text)),
        "length": min(len(candidate.text) / 40, 1),
        "prev_seller": float(previous is not None),
        "prev_amount_equal": float(same),
        "prev_literal_equal": float(same_literal),
        "prev_amount_different": float(bool(prev_values) and not same),
        "response_present": float(following is not None),
        "response_accept": float(bool(_ACCEPT.search(response))),
        "response_reject": float(bool(_REJECT.search(response))),
        "response_equal": float(_contains_amount(response, candidate)),
        "offer_left": float(bool(_OFFER.search(near_left[-55:]))),
        "offer_right": float(bool(_OFFER.search(near_right[:55]))),
        "query_left": float(bool(_QUERY.search(near_left[-55:]))),
        "query_right": float(bool(_QUERY.search(near_right[:55]))),
        "quote_left": float(bool(_QUOTE.search(near_left[-55:]))),
        "quote_right": float(bool(_QUOTE.search(near_right[:55]))),
        "question_right": float("?" in right[:30]),
        "unit_adjacent": float(bool(_UNIT.match(right))),
        "quantity_adjacent": float(bool(_QUANTITY.match(right))),
        "range_left": float(bool(re.search(r"(?:\bот|\bдо|[-–—])\s*$", left, re.I))),
        "range_right": float(bool(re.match(r"\s*(?:[-–—]|\bдо\b)\s*\d",
                                           text[candidate.end:candidate.end + 30], re.I))),
        "other_higher": float(higher), "other_lower": float(lower),
        "prev_equal_offer": float(same and bool(_OFFER.search(local))),
        "prev_equal_quote": float(same and bool(_QUOTE.search(local))),
        "prev_equal_query": float(same and bool(_QUERY.search(local))),
    }
    features.update({"v7:" + k: float(v) for k, v in flags.items()})
    features.update({"reason:" + reason: 1.0 for reason in candidate.reasons})
    left_norm = focus._normalize(left)[-80:]
    right_norm = focus._normalize(right)[:80]
    shape = focus._normalize(candidate.text)
    words = focus._lexical("left", left_norm[-60:]) + focus._lexical("right", right_norm[:60])
    for role, index in (("previous_seller", previous), ("next_seller", following)):
        if index is not None:
            context = focus._normalize(messages[index]["text"])
            words.extend(focus._lexical(role, context[-120:] if index == previous else context[:120]))
    words.append("bias")
    return (left_norm, shape, right_norm), " ".join(words), features


def _prepare(rows, groups):
    result = []
    for row, group in zip(rows, groups):
        if not group:
            continue
        messages = json.loads(row["payload"])
        seller_amounts = {}
        for i, message in enumerate(messages):
            if message["side"] is True:
                seller_amounts[i] = prices.candidates(
                    [{"side": False, "text": message["text"]}], "Services")
        for candidate in group:
            result.append(_features(messages, group, candidate, seller_amounts))
    return result


def fit_predict(train_rows, rows, train_groups, groups):
    """Fit one L2 logistic model and return scores aligned with supplied groups."""
    if len(train_rows) != len(train_groups) or len(rows) != len(groups):
        raise ValueError("rows and candidate groups must have equal lengths")
    if any(row["vertical"] != "Services" for row in train_rows) or any(
            row["vertical"] != "Services" for row in rows):
        raise ValueError("only Services rows are supported")
    labels = []
    for row, group in zip(train_rows, train_groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("training rows require non-empty targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    count = sum(map(len, groups))
    if not count:
        return [[] for _ in groups]
    if len(set(labels)) < 2:
        flat = [float(labels[0]) if labels else 0.0] * count
    else:
        train = _prepare(train_rows, train_groups)
        held = _prepare(rows, groups)
        numeric = DictVectorizer(dtype=np.float32)
        chars = TfidfVectorizer(analyzer=focus._char_ngrams, min_df=1,
                                max_features=65000, sublinear_tf=True,
                                dtype=np.float32, lowercase=False)
        words = TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False,
                                min_df=1, max_features=45000, sublinear_tf=True,
                                dtype=np.float32)
        matrix = hstack((numeric.fit_transform(item[2] for item in train),
                         2.0 * chars.fit_transform(item[0] for item in train),
                         2.0 * words.fit_transform(item[1] for item in train)), format="csr")
        model = LogisticRegression(C=2.0, solver="liblinear", penalty="l2",
                                   max_iter=400, tol=1e-4, random_state=42)
        with threadpool_limits(limits=1):
            model.fit(matrix, labels)
        flat = []
        for start in range(0, len(held), 4096):
            batch = held[start:start + 4096]
            matrix = hstack((numeric.transform(item[2] for item in batch),
                             2.0 * chars.transform(item[0] for item in batch),
                             2.0 * words.transform(item[1] for item in batch)), format="csr")
            with threadpool_limits(limits=1):
                flat.extend(float(value) for value in model.predict_proba(matrix)[:, 1])
    result = []
    offset = 0
    for group in groups:
        result.append(flat[offset:offset + len(group)])
        offset += len(group)
    return result
