"""Opt-in, source-local neural metadata; stdlib only, no extraction or row access.

Currency/scale describe the candidate's *own* slice, not its interpreted value or
another boundary variant. Unit describes an explicit adjacent per-unit rate, not
a raw quantity. Candidate objects and the supplied message/group are read-only.
"""
from __future__ import annotations

import re

from approaches.v1.prices import _confidence


_H = r"[^\S\r\n]"
_CURRENCY = (
    r"(?:руб(?:лей|ля|ль|ли|лёв|чиков|чика|чик|ликов|лика|лик)|руб[.]?|"
    r"[рp][.]?|rub|rur|usd|eur|доллар(?:ов|а)?|евро)"
)
_THOUSAND_RUBLES = r"т[.]?" + _H + r"*(?:руб[.]?|р[.]?)"
_SCALE = (
    r"(?:миллиард(?:ов|а)?|млрд[.]?|миллион(?:ов|а)?|млн[.]?|мил|мл|"
    r"лям(?:ов|а)?|тысяч(?:ами|ах|ей|у|и|а)?|тыщ(?:ами|ей|у|и|а)?|"
    r"полмиллиона|полтысячи|косар(?:ей|я|ь)|сотен|сотни|тыр|тыс[.]?|"
    + _THOUSAND_RUBLES + r"|[кk]{1,2}|т[.]?)"
)
# Letter boundaries allow glued '12к'/'500р', but not markers inside words.
_CURRENCY_RE = re.compile(
    r"[₽$€]|(?<![^\W\d])(?:" + _THOUSAND_RUBLES + "|" + _CURRENCY + r")(?!\w)", re.I)
_SCALE_RE = re.compile(r"(?<![^\W\d])" + _SCALE + r"(?!\w)", re.I)
_MILLION_M = re.compile(r"(?<=\d)" + _H + r"*м(?![\w²³])", re.I)

_UNIT = (
    r"(?:час(?:а|ов)?|ч[.]?|минут(?:а|у|ы|е)?|мин[.]?|секунд(?:а|у|ы)?|"
    r"сут(?:ки|ок)|день|дня|дней|недел(?:ю|я|и|ь)|месяц(?:а|ев)?|год(?:а|ов)?|"
    r"штук(?:а|у|и)?|шт[.]?|единиц(?:а|у|ы)|"
    r"кв[.]?" + _H + r"*м[.]?|м[²2³3]?|метр(?:а|ов)?|"
    r"квадрат(?:ный|ного)?" + _H + r"+метр(?:а|ов)?|"
    r"погонный" + _H + r"+метр|км|километр(?:а|ов)?|кг|килограмм(?:а|ов)?|"
    r"грамм(?:а|ов)?|литр(?:а|ов)?|л|"
    r"выезд(?:а)?|сеанс(?:а|ов)?|смен(?:а|у|ы)|рейс(?:а|ов)?|"
    r"работ(?:а|у|ы)|услуг(?:а|у|и)|заказ(?:а|ов)?|точк(?:а|у|и)|"
    r"человек(?:а)?|чел[.]?|страниц(?:а|у|ы)|лист(?:а|ов)?)"
)
_RATE = re.compile(
    r"(?:/" + _H + r"*|\b(?:за|в|на|per)" + _H + r"+)" + _UNIT + r"(?!\w)", re.I)
_RIGHT_RATE = re.compile(_H + r"*" + _RATE.pattern, re.I)
# Only denomination tokens may intervene. Never skip another number, arbitrary
# words, a sentence boundary, newline, or physical quantity such as '500 кг'.
_DENOMINATION = r"(?:[₽$€]|" + _SCALE + "|" + _CURRENCY + r")(?!\w)"
_TAIL = re.compile(r"(?:" + _H + r"*" + _DENOMINATION + r"){0,3}", re.I)
_LEFT_RATE = re.compile(
    r"\b(?:за|в|на)" + _H + r"+" + _UNIT + r"(?!\w)" + _H
    + r"*(?:[:=—–-]" + _H + r"*)?(?:от" + _H + r"+)?$", re.I)
_QUANTITY_END = re.compile(r"(?<![^\W\d])" + _UNIT + r"[.]?$", re.I)
_ABBREVIATION_END = re.compile(r"(?:руб|[рp]|тыс|млн|млрд|т|тр)\.$", re.I)
# A comma between digits belongs to the number, not a clause boundary. Keep
# exact-source positions; do not normalize punctuation or crop through a token.
_CLAUSE_BOUNDARY = re.compile(r"[!?;\r\n]|\.(?:\s|$)|(?<!\d),|,(?!\d)")


def _unit(text, group, candidate, currency, scale):
    raw = candidate.text
    within = _RATE.search(raw)
    base = raw[:within.start()] if within else raw
    if not (currency or scale) and _QUANTITY_END.search(base.rstrip()):
        return False
    if within:
        return True
    # A terminal bare-number period is a sentence stop; abbreviation variants
    # ('500 руб' and '500 руб.') may both attach to the same following rate.
    if not raw.endswith('.') or _ABBREVIATION_END.search(raw):
        stop = min(len(text), candidate.end + 80)
        for other in group:
            if other.index == candidate.index and candidate.end <= other.start:
                stop = min(stop, other.start)
        pos = candidate.end
        if text[pos:pos + 1] == '.' and _ABBREVIATION_END.search(raw + '.'):
            pos += 1
        # Match against the full source so a window/candidate boundary cannot
        # turn '/материал' into '/м' or hide another letter/digit after a unit.
        tail = _TAIL.match(text, pos)
        rate = _RIGHT_RATE.match(text, tail.end()) if tail.end() <= stop else None
        if rate and rate.end() <= stop:
            return True
    # Also accept 'за час — 500 руб', but not 'за 500 рублей куплю' or
    # a preceding amount's rate ('300 за час 500'). No value-based lookups.
    left = _CLAUSE_BOUNDARY.split(text[:candidate.start])[-1]
    prefix = _LEFT_RATE.search(left)
    if (prefix and len(left) - prefix.start() <= 80
            and not re.search(r"\d", left[:prefix.start()])):
        clause_start = candidate.start - len(left)
        return not any(other.index == candidate.index
                       and clause_start <= other.start < other.end <= candidate.start
                       for other in group)
    return False


def flags(messages, group, candidate, vertical) -> dict[str, bool]:
    """Return exactly five V7 overrides using original, validated source offsets.

    Rejected/historical are aliases of existing extraction reasons. For external
    candidates without reasons, recover them with the same source-context scorer
    (not extraction). Currency and scale are independent: 'тыс.'/'12к' are
    scale-only; 'т.р.' denotes both.
    Bare 'м' is a million suffix only in Realty/Transport (or with an explicit
    currency in the same raw slice); it is not automatically money in Services.
    """
    if not 0 <= candidate.index < len(messages):
        raise ValueError("Candidate message index must address the original messages")
    text = messages[candidate.index]["text"]
    if (not 0 <= candidate.start < candidate.end <= len(text)
            or text[candidate.start:candidate.end] != candidate.text):
        raise ValueError("Candidate offsets must match the original text exactly")
    raw = candidate.text
    currency = bool(_CURRENCY_RE.search(raw))
    scale = bool(_SCALE_RE.search(raw) or (
        (vertical in ("Realty", "Transport") or currency) and _MILLION_M.search(raw)))
    reasons = candidate.reasons
    if not reasons:
        _, reasons = _confidence(text, candidate.start, candidate.end,
                                 candidate.value, currency or scale, vertical=vertical)
    return {
        "negative": bool({"negative", "rejected"}.intersection(reasons)),
        "history": bool({"history", "historical"}.intersection(reasons)),
        "currency": currency,
        "scale": scale,
        "unit": bool(_unit(text, group, candidate, currency, scale)),
    }
