"""V3 additive, source-aligned price spans; no training state or data access.

This is a candidate generator, not a replacement selector. V1 candidates are an
unchanged prefix of the result, including their values, scores and order. Extra
spans cover abbreviation punctuation, glued offer cues, currency morphology and
mixed digit/word denominations. No seller-derived values or reconstructed text.
Only the standard library and the existing prices module are required.
"""

from __future__ import annotations

from dataclasses import replace
import math
import re

from approaches.v1 import prices


_SPACE = prices._SPACE
_CURRENCY = (
    r"(?:руб(?:лей|ля|ль|ли|лёв|чиков|чика|чик|ликов|лика|лик)|руб[.]?|"
    r"[рp][.]?|rub|rur|usd|eur|доллар(?:ов|а)?|евро|[₽$€])"
)
_SCALE = (
    r"(?:миллиард(?:ов|а)?|млрд[.]?|миллион(?:ов|а)?|млн[.]?|мил|мл|"
    r"лям(?:ов|а)?|тысяч(?:ами|ей|у|и|а)?|тыщ(?:ами|ей|у|и|а)?|тыр|"
    r"косар(?:ей|я|ь)|тыс[.]?|т[.]?" + _SPACE + r"*(?:руб|р)[.]?|"
    r"тр[.]?|[кk]{1,2}|т|м)"
)
_NUMERIC = re.compile(
    r"(?P<prefix>[₽$€]" + _SPACE + r"*)?"
    r"(?P<number>" + prices._NUMBER + r")"
    r"(?:" + _SPACE + r"*(?P<scale>" + _SCALE + r"))?"
    r"(?:" + _SPACE + r"*(?P<currency>" + _CURRENCY + r"))?"
    r"(?![а-яёa-z0-9_])", re.I,
)
_GLUED = re.compile(r"(?<!\w)(?:за|до|дам|даю|бюджет)$", re.I)
_TOKEN = re.compile(prices._NUMBER + r"|[а-яё]+[.]?", re.I)
_SCALE_TOKEN = re.compile(_SCALE, re.I)
_CURRENCY_TOKEN = re.compile(_SPACE + r"*" + _CURRENCY + r"(?!\w)", re.I)
_GAP = re.compile(_SPACE + r"+(?:и" + _SPACE + r"+)?", re.I)
_EXTRA_PROTECTED = re.compile(r"\[[^\[\]\n]*\]|\{[^{}\n]*\}")
_ABBREVIATION = re.compile(r"(?<![а-яёa-z])(?:тыс|млн|млрд|руб|[ртp]|тр)$", re.I)

# Productive inflected cardinal forms, not a vocabulary of observed prices.
_CARDINAL = dict(prices._WORD_VALUES)
_CARDINAL.update({
    "одного": 1, "одной": 1, "двух": 2, "трех": 3, "трёх": 3,
    "четырех": 4, "четырёх": 4, "пяти": 5, "шести": 6, "семи": 7,
    "восьми": 8, "девяти": 9, "десяти": 10, "одиннадцати": 11,
    "двенадцати": 12, "тринадцати": 13, "четырнадцати": 14,
    "пятнадцати": 15, "шестнадцати": 16, "семнадцати": 17,
    "восемнадцати": 18, "девятнадцати": 19, "двадцати": 20,
    "тридцати": 30, "сорока": 40, "пятидесяти": 50, "шестидесяти": 60,
    "семидесяти": 70, "восьмидесяти": 80, "девяноста": 90,
    "двухсот": 200, "трехсот": 300, "трёхсот": 300,
    "четырехсот": 400, "четырёхсот": 400, "пятисот": 500,
    "шестисот": 600, "семисот": 700, "восьмисот": 800, "девятисот": 900,
})


def _word_spans(text: str):
    """Yield maximal descending cardinal/scale sequences, including mixed forms."""
    tokens = list(_TOKEN.finditer(text))
    i = 0
    while i < len(tokens):
        first = tokens[i]
        if first.start() and (text[first.start() - 1].isalnum()
                              or text[first.start() - 1] == '_'):
            i += 1
            continue
        total = group = 0.0
        previous = last_scale = math.inf
        end, j = first.start(), i
        word = explicit = group_numeric = False
        while j < len(tokens):
            token = tokens[j]
            if j > i and not _GAP.fullmatch(text[end:token.start()]):
                break
            name = token.group().lower()
            # A sentence's period is not part of a full written numeral.
            plain = name.removesuffix('.')
            scale_token = _SCALE_TOKEN.fullmatch(name) or _SCALE_TOKEN.fullmatch(plain)
            scale = (100.0 if plain in ('сотен', 'сотни') else
                     prices._scale_value(name) if scale_token
                     and plain != 'м' else None)
            if scale is not None:
                if scale >= last_scale:
                    break
                total += (group or 1.0) * scale
                group, previous, last_scale = 0.0, math.inf, scale
                group_numeric = False
                explicit = True
            elif plain in _CARDINAL:
                part = _CARDINAL[plain]
                if part >= previous:
                    break
                group += part
                previous = part
                word = True
                group_numeric = False
            elif token.group()[0].isdigit():
                if group:
                    break
                try:
                    part = prices._numeric_value(token.group())
                except (ValueError, OverflowError):
                    break
                if part >= last_scale:
                    break
                group, previous = part, part
                group_numeric = True
            else:
                break
            sentence_dot = name.endswith('.') and (
                plain in _CARDINAL or not _SCALE_TOKEN.fullmatch(name))
            end = token.end() - int(sentence_dot)
            j += 1
            if end < token.end():
                break
        if j == i:
            i += 1
            continue
        currency = _CURRENCY_TOKEN.match(text, end)
        if currency:
            end = currency.end()
            explicit = True
        elif group_numeric and 1e6 <= last_scale < math.inf and 100 <= group < 1000:
            # Same local million-plus-hundreds shorthand as V1; no seller anchor.
            group *= 1000
        if word and (end == len(text) or not (text[end].isalnum() or text[end] == '_')):
            yield first.start(), end, total + group, explicit
        i = j


def candidates(messages: list[dict], vertical: str) -> list[prices.Candidate]:
    """Return original V1 candidates followed by conservative exact-source extras.

    Metadata on additions is deliberately explanatory, not an acceptance rule.
    Units/physical quantities and protected markers retain the V1 exclusions.
    Equivalent boundary variants share values; denominations are never stripped.
    Coordinate deduplication prevents competing values for an existing span.
    """
    originals = prices.candidates(messages, vertical)
    result = list(originals)
    seen = {(c.index, c.start, c.end) for c in originals}
    for index, message in enumerate(messages):
        if message.get('side') is not False:
            continue
        text = message.get('text', '')
        if not isinstance(text, str) or not text:
            continue
        protected = [m.span() for pattern in (prices._PLACEHOLDER, _EXTRA_PROTECTED)
                     for m in pattern.finditer(text)]
        here = [c for c in originals if c.index == index]

        def add(start: int, end: int, value: float, explicit: bool,
                reason: str, word: bool = False,
                source: prices.Candidate | None = None) -> None:
            if ((index, start, end) in seen or not 0 <= start < end <= len(text)
                    or not math.isfinite(value) or value <= 0
                    or any(start < b and end > a for a, b in protected)):
                return
            fragment = text[start:end]
            if fragment != fragment.strip():
                return
            if (prices._UNITS.match(text[end:])
                    or prices._PHYSICAL_BEFORE.search(text[max(0, start - 45):start])):
                return
            if source is not None:
                new = replace(source, text=fragment, start=start, end=end,
                              reasons=source.reasons + (reason,))
            else:
                confidence, reasons = prices._confidence(
                    text, start, end, value, explicit, word, vertical)
                if word and not explicit and not set(reasons) & {'offer', 'budget', 'standalone'}:
                    return
                new = prices.Candidate(fragment, index, start, end, value,
                                       confidence, reasons + (reason,))
            result.append(new)
            seen.add((index, start, end))

        # A terminal abbreviation dot may double as sentence punctuation. Both
        # source slices are useful; keep the denomination and the original score.
        for c in here:
            if c.text.endswith('.'):
                add(c.start, c.end - 1, c.value, True, 'v3_terminal_dot', source=c)
            elif (text[c.end:c.end + 1] == '.' and _ABBREVIATION.search(c.text)
                  and (c.end + 1 == len(text) or not text[c.end + 1].isalnum())):
                add(c.start, c.end + 1, c.value, True, 'v3_terminal_dot', source=c)

        for match in _NUMERIC.finditer(text):
            start, end = match.span()
            glued = bool(_GLUED.search(text[max(0, start - 12):start]))
            if start and (text[start - 1].isalnum() or text[start - 1] == '_') and not glued:
                continue
            explicit = bool(match.group('scale') or match.group('currency') or match.group('prefix'))
            # Only recover bare numbers after an unambiguous glued price cue,
            # or full denomination components swallowed by V1 compound merging.
            component = any(c.start <= start and c.end >= end
                            and (c.start, c.end) != (start, end) for c in here)
            if not explicit and not glued:
                continue
            if (match.group('scale') and match.group('scale').lower() == 'м'
                    and vertical not in ('Realty', 'Transport') and not match.group('currency')):
                continue
            try:
                value = prices._numeric_value(match.group('number'))
            except (ValueError, OverflowError):
                continue
            if match.group('scale'):
                value *= prices._scale_value(match.group('scale'))
            if not explicit and (len(re.sub(r'\D', '', match.group('number'))) >= 10
                                 or re.search(r'[\d][:/:xх×*]\s*$', text[:start])
                                 or re.match(r'\s*[:/:xх×*]\d', text[end:])):
                continue
            reason = 'v3_glued_offer' if glued else 'v3_component' if component else 'v3_denomination'
            add(start, end, value, explicit, reason)
            if text[end - 1:end] == '.':
                add(start, end - 1, value, explicit, 'v3_terminal_dot')

        for start, end, value, explicit in _word_spans(text):
            add(start, end, value, explicit, 'v3_word_grammar', word=True)
    return result
