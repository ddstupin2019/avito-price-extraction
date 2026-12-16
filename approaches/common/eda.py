"""Aggregate-only training-data audit. Run: python -m approaches.common.eda [path/to/train.csv]."""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


NUMBER = re.compile(r"(?<!\w)\d+(?:[\s\u00a0\u202f]\d{3})*(?:[.,]\d+)?(?!\d)")
WRITTEN = re.compile(
    r"\b(?:ноль|один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|"
    r"сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|"
    r"двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот)\b",
    re.IGNORECASE,
)
DISTRACTORS = {
    "delivery": re.compile(r"доставк|пересыл|транспортн", re.I),
    "discount": re.compile(r"скидк|сниз(?:ить|ьте|ите)|уступ", re.I),
    "exchange_extra": re.compile(r"обмен|доплат", re.I),
    "date_time": re.compile(r"\b(?:сегодня|завтра|час(?:а|ов)?|минут|год(?:а|ов)?|месяц|дн(?:я|ей))\b", re.I),
    "quantity": re.compile(r"\b(?:штук|штуки|шт\.?|комплект|количеств)\b", re.I),
    "bargaining": re.compile(r"торг|подвин|дешевле", re.I),
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def occurrences(text, needle):
    """Return overlapping offsets, preserving exact source characters."""
    offsets = []
    start = 0
    while needle and (pos := text.find(needle, start)) >= 0:
        offsets.append(pos)
        start = pos + 1
    return offsets


def report(title, counter, denominator):
    print(f"\n{title} (denominator={denominator})")
    for key in sorted(counter):
        count = counter[key]
        print(f"  {key}: {count} ({100 * count / denominator:.2f}%)" if denominator else f"  {key}: {count}")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "train.csv"
    if path.name != "train.csv":
        raise SystemExit("Input must be named train.csv")

    labels = Counter()
    spans = Counter()
    distractors = Counter()
    verticals = defaultdict(Counter)
    exact_payloads = defaultdict(list)
    normalized_payloads = defaultdict(list)
    ids = Counter()
    rows = 0
    positive = 0

    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            ids[row["chat_id"]] += 1
            target = row["target"]
            vertical = row["vertical"]
            messages = json.loads(row["payload"])
            buyers = [m["text"] for m in messages if m["side"] is False]
            sellers = [m["text"] for m in messages if m["side"] is True]
            exact_key = tuple((m["side"], m["text"]) for m in messages)
            normalized_key = tuple((m["side"], normalized(m["text"])) for m in messages)
            exact_payloads[exact_key].append(target)
            normalized_payloads[normalized_key].append(target)
            verticals[vertical]["rows"] += 1
            is_positive = target != "NONE"
            if is_positive:
                positive += 1
                verticals[vertical]["price"] += 1
            else:
                labels["NONE"] += 1

            buyer_numbers = sum(len(NUMBER.findall(text)) for text in buyers)
            if buyer_numbers:
                distractors["buyer_has_digit_number"] += 1
            if buyer_numbers >= 2:
                distractors["buyer_multiple_digit_numbers"] += 1
            if not is_positive and buyer_numbers:
                distractors["NONE_with_buyer_digit_number"] += 1
            for name, pattern in DISTRACTORS.items():
                if any(pattern.search(text) for text in buyers):
                    distractors["buyer_context_" + name] += 1

            if not is_positive:
                continue
            labels["positive"] += 1
            if re.search(r"\d", target):
                labels["contains_digit"] += 1
            if WRITTEN.search(target):
                labels["contains_recognized_number_word"] += 1
            if re.fullmatch(r"\d+", target):
                labels["digits_only"] += 1
            if re.search(r"[,.]", target):
                labels["comma_or_dot"] += 1
            if re.search(r"\s", target):
                labels["internal_whitespace"] += 1
            if re.search(r"[а-яa-zё₽$€]", target, re.I):
                labels["letters_or_currency"] += 1
            if target != target.strip():
                labels["edge_whitespace"] += 1

            buyer_occ = [(i, p) for i, text in enumerate(buyers) for p in occurrences(text, target)]
            seller_occ = sum(len(occurrences(text, target)) for text in sellers)
            if buyer_occ:
                spans["exact_in_buyer"] += 1
            else:
                spans["missing_exact_in_buyer"] += 1
                if any(normalized(target) in normalized(text) for text in buyers):
                    spans["missing_exact_but_normalized_in_buyer"] += 1
                if seller_occ:
                    spans["missing_buyer_but_exact_in_seller"] += 1
            if seller_occ:
                spans["exact_in_seller"] += 1
            if len(buyer_occ) > 1:
                spans["multiple_exact_buyer_occurrences"] += 1
            if len({i for i, _ in buyer_occ}) > 1:
                spans["exact_in_multiple_buyer_messages"] += 1
            if any((p > 0 and text[p - 1].isalnum()) or
                   (p + len(target) < len(text) and text[p + len(target)].isalnum())
                   for i, p in buyer_occ for text in [buyers[i]]):
                spans["exact_occurrence_touches_alphanumeric"] += 1
            other_numbers = 0
            for i, text in enumerate(buyers):
                target_ranges = [(p, p + len(target)) for j, p in buyer_occ if i == j]
                other_numbers += sum(not any(m.start() < end and start < m.end()
                                             for start, end in target_ranges)
                                     for m in NUMBER.finditer(text))
            if other_numbers:
                spans["buyer_digit_number_outside_target_occurrences"] += 1

    print(f"rows={rows} positive={positive} none={rows - positive}")
    print("\nDuplicates (payload keys exclude chat_id, vertical and target; normalized=NFKC+casefold+collapsed whitespace per message)")
    print(f"  duplicate_id_groups={sum(n > 1 for n in ids.values())} duplicate_id_extra_rows={sum(n - 1 for n in ids.values())}")
    for name, groups in (("exact", exact_payloads), ("normalized", normalized_payloads)):
        dup = [values for values in groups.values() if len(values) > 1]
        print(f"  {name}: groups={len(dup)} rows_in_groups={sum(map(len, dup))} extra_rows={sum(len(v)-1 for v in dup)} conflicting_exact_target_groups={sum(len(set(v)) > 1 for v in dup)}")
    report("Label patterns (overlapping)", labels, rows)
    report("Positive span diagnostics (overlapping)", spans, positive)
    report("Distractor proxies (overlapping; keyword presence, not semantic classification)", distractors, rows)
    print("\nVertical rates")
    for vertical, counts in sorted(verticals.items()):
        print(f"  {vertical}: rows={counts['rows']} price={counts['price']} price_rate={100 * counts['price'] / counts['rows']:.2f}%")


if __name__ == "__main__":
    main()
