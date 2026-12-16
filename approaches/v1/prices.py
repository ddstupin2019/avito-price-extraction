"""Deterministic, stdlib-only buyer-price baseline (Python 3.11).

Extraction is deliberately broader than acceptance. Offsets always address the
original message, never a normalized copy. Confidence is a rule score, not a
calibrated probability. No data files, network access, or mutable model state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re


@dataclass(frozen=True, slots=True)
class Candidate:
    text: str
    index: int
    start: int
    end: int
    value: float
    confidence: float
    reasons: tuple[str, ...] = ()


_SPACE = r"[^\S\r\n]"
_CURRENCY = (
    r"(?:рубл(?:ей|я|ь)|руб[.]?|[рp][.]?|rub|rur|usd|eur|"
    r"доллар(?:ов|а)?|евро|[₽$€])"
)
_SCALE = (
    r"(?:миллиард(?:ов|а)?|млрд[.]?|миллион(?:ов|а)?|млн[.]?|мил|мл|"
    r"лям(?:ов|а)?|тысяч(?:ами|у|и|а)?|тыщ(?:и)?|тыр|косар(?:ей|я|ь)|тыс[.]?|т[.]?" + _SPACE + r"*(?:руб|р)[.]?|"
    r"тр[.]?|[кk]{1,2}|т|м)"
)
_NUMBER = (
    r"(?:\d{1,3}(?:" + _SPACE + r"+\d{3})+(?:[.,]\d{1,2})?(?!\d)"
    r"|\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?(?!\d)"
    r"|\d+(?:[.,]\d+)?)"
)
_AMOUNT = re.compile(
    r"(?<![\w])(?P<prefix>[₽$€]" + _SPACE + r"*)?"
    r"(?P<number>" + _NUMBER + r")"
    r"(?:(?P<scale_space>" + _SPACE + r"*)(?P<scale>" + _SCALE + r")(?![а-яёa-z0-9]))?"
    r"(?:(?P<currency_space>" + _SPACE + r"*)(?P<currency>" + _CURRENCY + r")(?![а-яёa-z0-9]))?",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(
    r"<[^<>\n]*>|\[[^\[\]\n]*(?:phone|телефон|адрес|name|url|\*{2}|_{2})[^\[\]\n]*\]"
    r"|https?://\S+|www\.\S+|\b[\w.+-]+@[\w.-]+\b"
    r"|(?<!\d)\d{1,2}[./]\d{1,2}[./]\d{2,4}(?!\d)"
    r"|(?<!\d)(?:\+7|8)\s*\(?\d{3}\)?[\s-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}\b",
    re.IGNORECASE,
)
_UNITS = re.compile(
    r"^\s*(?:%|процент|км\b|километр|кг\b|килограмм|грамм|гр\b|"
    r"мм\b|см\b|метр|кв\.?\s*м|м[²2³3]\b|м2\b|сот(?:ок|ки)\b|га\b|"
    r"литр|л\b|л\.с|лс\b|вт\b|ватт|гб\b|gb\b|tb\b|тб\b|"
    r"ггц|мгц|mah\b|мач\b|шт\b|штук|штуки|дней\b|дня\b|день\b|"
    r"час(?:ов|а)?\b|минут|лет\b|год(?:а|ов)?\b|месяц|этаж|комнат|спальн|"
    r"ноч(?:ей|и|ь)\b|сут(?:ок|ки)?\b|недел|человек|чел\b|людей|"
    r"фото\b|фотографий|страниц|символ|слов\b|лист(?:ов|а)?\b|"
    r"детал(?:ей|и)|издели[йя]|двер(?:ей|и)|окон\b|розеток|точек\b)",
    re.IGNORECASE,
)
_OFFER_BEFORE = re.compile(
    r"(?:\bза|\bдо|бюджет\w*|максим\w*|макс\b|потолок|"
    r"предлож\w*|предлага\w*|готов\w*|могу|можем|дадим|дам|даю|дать|"
    r"куплю|купим|покупк\w*|заберу|возьму|возьмем|беру|берём|берем|"
    r"рассчитыва\w*|рассматрива\w*|улож\w*|влож\w*|устро\w*|"
    r"не\s+(?:дороже|больше|более|выше)|на\s+руках|у\s+меня|соглас\w*)"
    r"[^.!?;\n]{0,40}$",
    re.IGNORECASE,
)
_OFFER_AFTER = re.compile(
    r"^[^.!?;\n]{0,35}(?:забер\w*|забират\w*|возьм\w*|беру\b|"
    r"берём|берем|купл\w*|купим|покупа\w*|готов\w*|устро\w*|"
    r"подойд\w*|подойт\w*|соглас\w*|отдад\w*|отдаст\w*|отдать|"
    r"продад\w*|продаст\w*|продать|сдела\w*|уступ\w*|"
    r"можно|можете|могу\s+(?:дать|предложить|заплатить)|дам\b|даю\b|"
    r"возмож\w*|норм\w*|предлаг\w*|реально|максим\w*|бюджет|потолок|"
    r"не\s+(?:проблема|больше|более|дороже|выше)|по\s+карману)",
    re.IGNORECASE,
)
_BUDGET = re.compile(
    r"бюджет|максимум|потолок|рассчитыва|у\s+меня|на\s+руках|не\s+(?:дороже|больше|более|выше)",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(
    r"(?<!не )дорого|дороговато|не\s+(?:готов|куплю|возьму|заберу|устраива|подходи|потяну)|"
    r"слишком\s+много|не\s+могу\s+(?:дать|предложить|заплатить)|"
    r"не\s+(?:смогу|дам|заплачу)|не\s+буду\s+(?:брать|покупать)",
    re.IGNORECASE,
)
_HISTORY = re.compile(
    r"покупал\w*|купил\w*|брал\w*|брали|продавал\w*|продал\w*|"
    r"забрал\w*|видел\w*|находил\w*|наш[её]л\w*|раньше|в\s+магазине|"
    r"нов(?:ый|ая|ое|ые)\s+(?:стоит|стоят)|на\s+сайте|в\s+объявлении|"
    r"у\s+вас\s+(?:цена|стоит)|вы\s+(?:писали|говорили)",
    re.IGNORECASE,
)
_PRICE_QUERY = re.compile(
    r"(?:сколько|какая|какова|уточни\w*|подскаж\w*).{0,25}(?:цен|стоим|стоить|стоит)|"
    r"(?:цен\w*|стоим\w*).{0,20}(?:актуальн|верн\w*|правильн|указан)|"
    r"это\s+(?:цена|за)|стоит\s+ли",
    re.IGNORECASE,
)
_DISCOUNT = re.compile(r"скид\w*|скин\w*|сброс\w*|уступ\w*|торг\w*|подвин\w*", re.I)
_DELIVERY = re.compile(r"достав\w*|пересыл\w*|отправк\w*|такси|курьер\w*", re.I)
_EXCHANGE = re.compile(r"доплат\w*|обмен\w*", re.I)
_PHYSICAL_BEFORE = re.compile(
    r"(?:телефон|номер|артикул|модель|размер|пробег|площадь|этаж|"
    r"год\s+выпуска|вес|рост|диаметр|ширина|длина|высота|объем|объём|"
    r"количество|кол-во|квартира|дом|улица|ул\.)\s*[:№#]?\s*$",
    re.I,
)
_RANGE = re.compile(r"^\s*(?:[-–—…]|\.\.|до|или)\s*$", re.I)

# A compact productive grammar, rather than a list of observed price strings.
_SMALL = dict(zip(
    ("ноль один одна одну два две три четыре пять шесть семь восемь девять десять "
     "одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать "
     "семнадцать восемнадцать девятнадцать").split(),
    (0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
))
_TENS = dict(zip("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(), range(20, 100, 10)))
_HUNDREDS = dict(zip("сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(), range(100, 1000, 100)))
_COLLOQUIAL = {"сотка": 100, "сотку": 100, "сотен": 100, "сотни": 100,
               "полтинник": 50, "полтинника": 50, "полтора": 1.5, "полторы": 1.5,
               "полмиллиона": 500000, "полтысячи": 500}
_WORD_VALUES = {**_SMALL, **_TENS, **_HUNDREDS, **_COLLOQUIAL}
_WORD_SCALES = re.compile(r"^(?:тысяч\w*|миллион\w*|миллиард\w*|лям\w*|сотен|сотни)$", re.I)
_WORD = re.compile(r"(?<!\w)[а-яё]+(?!\w)", re.I)


def _scale_value(unit: str) -> float:
    unit = unit.lower().replace(".", "").replace(" ", "")
    if unit.startswith(("миллиард", "млрд")):
        return 1e9
    if unit.startswith(("мил", "мл", "лям")) or unit in ("м", "кк", "kk"):
        return 1e6
    return 1000.0


def _numeric_value(number: str) -> float:
    compact = re.sub(r"\s", "", number)
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?", compact):
        # A three-digit final group is thousands, not a decimal fraction.
        compact = re.sub(r"[.,](?=\d{3}(?:[.,]|$))", "", compact)
    return float(compact.replace(",", "."))


def _clause(text: str, start: int, end: int) -> tuple[str, str]:
    # Do not split decimals or suffix abbreviations at their internal periods.
    left = re.split(r"[!?;\n]|(?<!\d)\.(?:\s|$)|,(?!\d)", text[:start])[-1]
    right = re.split(r"[!?;\n]|\.(?:\s|$)|,(?!\d)", text[end:])[0]
    left = re.split(r"\b(?:но|однако|а)\b", left, flags=re.I)[-1]
    right = re.split(r"\b(?:но|однако|а)\b", right, flags=re.I)[0]
    return left[-100:], right[:100]


def _confidence(text: str, start: int, end: int, value: float, explicit: bool,
                word: bool = False, vertical: str = "Goods") -> tuple[float, tuple[str, ...]]:
    left, right = (part.lower() for part in _clause(text, start, end))
    near_left, near_right = left[-45:], right[:45]
    context = left + " @ " + right
    reasons: list[str] = []
    score = 0.34 + (0.12 if explicit else 0.0)
    cap = bool(re.search(r"не\s+(?:могу|смогу|готов|дам|заплачу)[^.!?]{0,30}(?:больше|более|свыше|дороже|выше)\s*$", left)
               or (re.search(r"(?:больше|более|свыше|дороже|выше)\s*$", left)
                   and re.match(r"\s*(?:я\s+)?не\s+(?:дам|потяну|могу|смогу|готов|заплачу)", right)))
    offer_before = bool(cap or _OFFER_BEFORE.search(left) or re.search(r"(?:есть|имеется)\s*(?:только|всего)?\s*$", left))
    offer_after = bool(_OFFER_AFTER.search(right))
    if offer_before or offer_after:
        score += 0.40
        reasons.append("offer")
    if _BUDGET.search(context):
        score += 0.12
        reasons.append("budget")
    # Short amount-only replies are frequently a counteroffer, including "500?".
    residue = (text[:start] + " " + text[end:]).lower()
    residue = re.sub(r"\b(?:здравствуйте|здравствуй|добрый|день|вечер|утро|привет|ну|за|до|ок|ладно|да|нет|тогда|рублей|руб)\b", "", residue)
    short_price = vertical in ("Realty", "Transport") and not word
    standalone = not re.search(r"[а-яёa-z\d]", residue) and (value >= 50 or explicit or short_price)
    if standalone:
        score += 0.34
        reasons.append("standalone")
    if value < 50 and not explicit and not (offer_before and offer_after) and not (short_price and (offer_before or offer_after or standalone)):
        score -= 0.25
        reasons.append("small_bare_number")
    if word and not explicit and not (offer_before or offer_after or standalone):
        score -= 0.30
    # Local role exclusions: the price of delivery is not the price with delivery.
    delivery = bool(_DELIVERY.search(near_left + " @ " + near_right))
    inclusive = bool(re.search(r"с\s+(?:авито\s+)?достав\w*|включая\s+достав\w*|с\s+учетом\s+достав\w*|достав\w*\s+включ", context))
    delivery_amount = bool(re.search(r"(?:достав\w*|пересыл\w*|курьер\w*|отправк\w*)\s*(?:стоит|будет|обойдется|за|по|:|=)?\s*$", near_left))
    delivery_after = bool(re.match(r"\s*(?:за\s+)?(?:достав\w*|пересыл\w*|курьер\w*|отправк\w*)", near_right))
    if inclusive and not (offer_before or offer_after):
        score += 0.40
        reasons.append("inclusive_offer")
    if delivery and not inclusive and (delivery_amount or delivery_after or not (offer_before or offer_after)):
        reasons.append("delivery")
    if _EXCHANGE.search(near_left + " @ " + near_right):
        # A nearby exchange need not invalidate an explicitly separate purchase.
        if not re.search(r"без\s+(?:обмена|доплат)|(?:куплю|заберу|возьму)\s+за\s*$", near_left):
            reasons.append("exchange")
    if _DISCOUNT.search(near_left + " @ " + near_right):
        reduction = re.search(r"(?:скид\w*|скин\w*|сброс\w*|уступ\w*|торг\w*|подвин\w*)\s*(?:на\s*)?$", near_left)
        discount_limit = re.search(r"скид\w*\s*(?:на|до|от|в\s+размере)?\s*$", near_left)
        reduction_after = re.match(r"\s*(?:руб\w*\s*)?(?:скид\w*|скин\w*|сброс\w*|уступ\w*|торг\w*)", near_right)
        final_price = re.search(r"(?:за|до|итого|выйдет|будет)\s*$", near_left)
        if discount_limit or ((reduction or reduction_after) and not final_price):
            reasons.append("discount")
    if not cap and (_NEGATIVE.search(near_left + " @ " + near_right) or re.search(r"\bне\s+за\s*$", left)):
        reasons.append("rejected")
    if _HISTORY.search(near_left + " @ " + near_right):
        reasons.append("historical")
    if _PRICE_QUERY.search(context) and not offer_after and not _BUDGET.search(context):
        reasons.append("price_query")
    if not cap and re.search(r"(?:больше|свыше|дороже|от)\s*$", left) and not re.search(r"не\s+(?:больше|свыше|дороже)\s*$", left):
        reasons.append("lower_bound")
    excluded = {"delivery", "exchange", "discount", "rejected", "historical", "price_query", "lower_bound"}
    if excluded.intersection(reasons):
        score = min(score, 0.10)
    return round(max(0.0, min(1.0, score)), 3), tuple(reasons)


def _word_amounts(text: str) -> list[tuple[int, int, float, bool]]:
    result: list[tuple[int, int, float, bool]] = []
    tokens = list(_WORD.finditer(text))
    i = 0
    while i < len(tokens):
        token = tokens[i]
        name = token.group().lower()
        if name not in _WORD_VALUES and not _WORD_SCALES.fullmatch(name):
            i += 1
            continue
        start, end = token.span()
        total, group, explicit, previous = 0.0, 0.0, False, math.inf
        j = i
        while j < len(tokens):
            tok = tokens[j]
            if j > i and not re.fullmatch(r"\s+", text[end:tok.start()]):
                break
            word = tok.group().lower()
            if _WORD_SCALES.fullmatch(word):
                scale = 100.0 if word in ("сотен", "сотни") else _scale_value(word)
                total += (group or 1.0) * scale
                group, previous, explicit = 0.0, math.inf, True
            elif word in _WORD_VALUES:
                part = _WORD_VALUES[word]
                if part >= previous:
                    break
                group += part
                previous = part
                explicit = explicit or word.startswith("полмил") or word.startswith("полтыс")
            else:
                break
            end = tok.end()
            j += 1
        if j == i:
            i += 1
            continue
        currency = re.match(_SPACE + r"*" + _CURRENCY + r"(?![а-яёa-z])", text[end:], re.I)
        if currency:
            end += currency.end()
            explicit = True
        result.append((start, end, total + group, explicit))
        i = j
    return result


def _inherit_scales(amounts: list[Candidate]) -> list[Candidate]:
    """Interpret local buyer shorthand only when a full buyer price anchors it.

    Never infer a scale from a seller message or from category price averages.
    An explicit currency on a small number means exactly that many units.
    """
    anchors = [c for c in amounts if c.value >= 1000 and c.confidence >= 0.60]
    result = []
    for candidate in amounts:
        match = _AMOUNT.fullmatch(candidate.text)
        if (match and 0 < candidate.value < 1000 and candidate.confidence >= 0.34
                and not (match.group("scale") or match.group("currency") or match.group("prefix"))):
            nearby = sorted((c for c in anchors if abs(c.index - candidate.index) <= 4),
                            key=lambda c: (abs(c.index - candidate.index), abs(c.start - candidate.start)))
            for anchor in nearby:
                factors = [scale for scale in (1000.0, 1e6, 1e9)
                           if anchor.value >= scale
                           and 0.25 <= candidate.value * scale / anchor.value <= 4]
                if factors:
                    scale = min(factors, key=lambda x: abs(math.log(candidate.value * x / anchor.value)))
                    candidate = replace(candidate, value=candidate.value * scale,
                                        reasons=candidate.reasons + ("inherited_scale",))
                    break
        result.append(candidate)
    return result


def candidates(messages: list[dict], vertical: str) -> list[Candidate]:
    """Return buyer-only amount spans, with comparable values and rule scores.

    Discount/delivery/etc. amounts can be extracted, but receive low confidence
    and explanatory reasons. Anonymization markers and non-price units are not
    candidates. ``side`` must be the decoded JSON boolean False, not a string.
    """
    result: list[Candidate] = []
    for index, message in enumerate(messages):
        if message.get("side") is not False:
            continue
        text = message.get("text", "")
        if not isinstance(text, str) or not text:
            continue
        protected = [m.span() for m in _PLACEHOLDER.finditer(text)]
        amounts: list[tuple[int, int, float, bool, bool]] = []
        numeric_matches = list(_AMOUNT.finditer(text))
        for match in numeric_matches:
            start, end = match.span()
            explicit = bool(match.group("scale") or match.group("currency") or match.group("prefix"))
            if any(start < b and end > a for a, b in protected):
                continue
            if text[end:end + 1].isalnum() and not explicit:
                continue
            before, after = text[max(0, start - 45):start], text[end:]
            if _UNITS.match(after) or _PHYSICAL_BEFORE.search(before):
                continue
            range_after = re.sub(r"^\s*[-–—]\s*" + _NUMBER, "", after)
            range_before = re.sub(_NUMBER + r"\s*[-–—]\s*$", "", before)
            if _UNITS.match(range_after) or _PHYSICAL_BEFORE.search(range_before):
                continue
            # Dates, times, dimensions, phone numbers, and signed reductions.
            if not explicit and (re.search(r"[\d][:/:xх×*]\s*$", before) or re.match(r"\s*[:/:xх×*]\d", after)):
                continue
            if not explicit and re.search(r"\+\s*$", before) and len(match.group("number")) >= 10:
                continue
            if not explicit and len(re.sub(r"\D", "", match.group("number"))) >= 10:
                continue
            try:
                value = _numeric_value(match.group("number"))
            except ValueError:
                continue
            if match.group("scale"):
                value *= _scale_value(match.group("scale"))
            if not math.isfinite(value) or value <= 0:
                continue
            # The token 'м' immediately after a number is ambiguous with metres.
            if match.group("scale") and match.group("scale").lower() == "м":
                if vertical not in ("Realty", "Transport") and not match.group("currency"):
                    continue
            amounts.append((start, end, value, explicit, False))
        for start, end, value, explicit in _word_amounts(text):
            if value <= 0 or any(start < b and end > a for a, b in protected):
                continue
            if any(start < b and end > a for a, b, *_ in amounts):
                continue
            if _UNITS.match(text[end:]) or _PHYSICAL_BEFORE.search(text[max(0, start - 45):start]):
                continue
            amounts.append((start, end, value, explicit, True))
        amounts.sort()
        # Compound denominations: '1 млн 200 тысяч', '2 тысячи 500 рублей'.
        merged: list[tuple[int, int, float, bool, bool]] = []
        for amount in amounts:
            if merged:
                a, b = merged[-1], amount
                first = _AMOUNT.fullmatch(text[a[0]:a[1]])
                second = _AMOUNT.fullmatch(text[b[0]:b[1]])
                gap = text[a[1]:b[0]]
                if first and second and first.group("scale") and re.fullmatch(r"\s+(?:и\s+)?", gap):
                    scale = _scale_value(first.group("scale"))
                    second_scale = _scale_value(second.group("scale")) if second.group("scale") else 1.0
                    if second_scale < scale and b[2] < scale:
                        extra = b[2]
                        if scale >= 1e6 and not second.group("scale") and 100 <= extra < 1000:
                            extra *= 1000
                        merged[-1] = (a[0], b[1], a[2] + extra, True, False)
                        continue
            merged.append(amount)
        amounts = merged
        for start, end, value, explicit, word in amounts:
            confidence, reasons = _confidence(text, start, end, value, explicit, word, vertical)
            result.append(Candidate(text[start:end], index, start, end, value, confidence, reasons))
        # A shared suffix in '10–15 тысяч' also applies to the first endpoint.
        current = [i for i, c in enumerate(result) if c.index == index]
        for first, second in zip(current, current[1:]):
            a, b = result[first], result[second]
            if _RANGE.fullmatch(text[a.end:b.start]):
                if a.value < 1000 <= b.value and b.value / a.value >= 100:
                    suffix = _AMOUNT.fullmatch(b.text)
                    if suffix and suffix.group("scale"):
                        result[first] = replace(a, value=a.value * _scale_value(suffix.group("scale")))
                # Score the whole range for context, but return only its upper
                # endpoint. This also covers a bare '100–200к?' counteroffer.
                score, reasons = _confidence(text, a.start, b.end, b.value, True, vertical=vertical)
                lower_bound = "lower_bound" in reasons
                reasons = tuple(r for r in reasons if r != "lower_bound")
                blocked = set(reasons) & {"delivery", "exchange", "discount", "rejected", "historical", "price_query"}
                if blocked:
                    result[second] = replace(b, confidence=min(0.10, score), reasons=reasons)
                else:
                    score = max(0.72, score) if lower_bound else score
                    if score > b.confidence:
                        result[second] = replace(b, confidence=score, reasons=reasons + ("range_upper",))
    return _inherit_scales(result)


def baseline(messages: list[dict], vertical: str) -> str:
    """Return the raw span of the maximum acceptable buyer offer, or NONE.

    Coarse vertical thresholds reflect ambiguity of bare numbers: transport and
    realty often use shorthand, services contain many non-price quantities.
    Maximize value, then confidence, then latest occurrence. Currencies are
    compared nominally; there is deliberately no external exchange-rate source.
    """
    threshold = {"Goods": 0.48, "Realty": 0.34, "Transport": 0.34,
                 "Services": 0.65}.get(vertical, 0.60)
    accepted = [candidate for candidate in candidates(messages, vertical)
                if candidate.confidence >= threshold]
    if not accepted:
        return "NONE"
    return max(accepted, key=lambda c: (c.value, c.confidence, c.index, c.start)).text
