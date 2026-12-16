"""Independent, extractive buyer-span QA data (no price candidate generation).

Window format: CLS, ``vertical: <short category>``, SEP, then one or more
``buyer: <source tokens> SEP`` / ``seller: <source tokens> SEP`` fragments.
CLS at index zero is the null position. ``gold=[]`` denotes a negative *window*;
null is not stored as (0, 0). Roles are BUYER=0 and SELLER=1 (not alternating
message numbers); header/CLS use 0 and have no source offsets. Every fragment,
including a continuation of a long message, gets its own explicit role marker.

Windows depend only on payload and vertical, never labels or identifiers.
Unlabeled rows always produce at least one window. For labeled positive rows,
ALL exact, token-boundary-aligned buyer occurrences of target are supervised,
not just the first one. Occurrences adjacent to another Unicode digit at a
digit-valued target edge are excluded: this avoids supervising '10' inside
'100', without imposing speculative word/currency/price parsing. This filter
is only applied to gold matching, NEVER to windows or inference spans. If no
occurrence is recoverable in ANY window (including MAX_SPAN), labeled building
returns [] so the row is skipped from loss, not silently trained as negative.
Evaluation/inference MUST use labeled=False to retain every row.

Offsets are Python character indices into ORIGINAL messages, before tokenizer
normalization. Only buyer source tokens have (message_index, start, end);
header, inserted markers/delimiters, CLS and all seller tokens have None.
Only literal reserved marker text (such as '[UNK]' or '[SEP]') is excluded from
buyer source offsets. Naturally tokenized UNK, including unknown currency glyphs,
keeps its real source offset. Eligibility is owned here, not by token ID: model
consumers must use offsets only, without an additional special-ID mask. Literal
markers remain in the transcript but cannot be endpoints or span interiors.
Extraction slices original text, preserving case, punctuation and internal
whitespace. No decoding, trimming, normalization, regex or candidate search.

Run the aggregate-only, train-only CPU audit with the supplied environment:
    generated/v5_env/Scripts/python.exe -B -m approaches.v8.v8_data audit
It also runs synthetic contract tests and writes only generated/v8/audit/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


MAX_LENGTH = 384
MAX_SPAN = 24
OVERLAP = 96
BUYER = 0
SELLER = 1
ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = ROOT / "generated" / "v5_encoder"
AUDIT_PATH = ROOT / "generated" / "v8" / "audit"
EXPECTED_EXACT_BUYER_CEILING = 6757


@dataclass
class Window:
    ids: list[int]
    segments: list[int]
    offsets: list[tuple[int, int, int] | None]
    gold: list[tuple[int, int]]


@dataclass(frozen=True)
class _Token:
    # id=None represents an empty/tokenizer-empty message, not a model token.
    id: int | None
    role: int
    message: int
    offset: tuple[int, int, int] | None


def load_tokenizer() -> Any:
    """Load only the verified project-local BertTokenizerFast; no model/GPU.

    Offline flags are set before importing transformers. No cache directories
    or network fallback are needed; local_files_only is also explicit.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import BertTokenizerFast

    tokenizer = BertTokenizerFast.from_pretrained(
        str(TOKENIZER_PATH), local_files_only=True
    )
    if not tokenizer.is_fast:
        raise ValueError("Fast source-offset tokenizer required")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("Tokenizer must provide CLS and SEP")
    return tokenizer


def _messages(payload: str) -> list[dict[str, Any]]:
    messages = json.loads(payload)
    if not isinstance(messages, list):
        raise ValueError("payload must be a JSON message array")
    for message in messages:
        if (
            not isinstance(message, dict)
            or type(message.get("side")) is not bool
            or not isinstance(message.get("text"), str)
        ):
            raise ValueError("Each message requires boolean side and string text")
    return messages


def _encode(text: str, tokenizer: Any) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False, truncation=False))


def _reserved_marker_texts(tokenizer: Any) -> tuple[str, ...]:
    """Literal marker spellings, never an ID blacklist or a price search."""
    fallback = ("[UNK]", "[SEP]", "[CLS]", "[PAD]", "[MASK]")
    markers = getattr(tokenizer, "all_special_tokens", None)
    return tuple(sorted({str(marker) for marker in (markers or fallback) if str(marker)}))


def _literal_marker_intervals(text: str, tokenizer: Any) -> list[tuple[int, int]]:
    """Exact, case-sensitive reserved-text intervals in the original message."""
    intervals = set()
    for marker in _reserved_marker_texts(tokenizer):
        cursor = 0
        while True:
            start = text.find(marker, cursor)
            if start < 0:
                break
            intervals.add((start, start + len(marker)))
            cursor = start + 1
    return sorted(intervals)


def _source_offset_eligible(text, start, end, literal_intervals) -> bool:
    """Source eligibility depends on valid original bounds and literal text only.

    Mask every token overlapping a literal reserved marker, even if a tokenizer
    splits that marker across tokens. A natural UNK without such overlap is legal.
    """
    return 0 <= start < end <= len(text) and not any(
        left < end and right > start for left, right in literal_intervals
    )


def _make_windows(
    messages: Sequence[Mapping[str, Any]], vertical: str, tokenizer: Any
) -> list[Window]:
    # A closed short header avoids unbounded metadata and excludes identifiers.
    category = {
        "Goods": "goods",
        "Transport": "transport",
        "Realty": "realty",
        "Services": "services",
    }.get(vertical, "unknown")
    header = [tokenizer.cls_token_id] + _encode("vertical: " + category, tokenizer)
    header.append(tokenizer.sep_token_id)
    markers = {BUYER: _encode("buyer:", tokenizer), SELLER: _encode("seller:", tokenizer)}
    if len(header) + max(map(len, markers.values())) + 2 > MAX_LENGTH:
        raise ValueError("Header/role marker exceeds the window budget")
    source: list[_Token] = []
    for message_index, message in enumerate(messages):
        role = SELLER if message["side"] else BUYER
        literal_intervals = _literal_marker_intervals(message["text"], tokenizer)
        encoded = tokenizer(
            message["text"], add_special_tokens=False, truncation=False,
            return_offsets_mapping=True, return_attention_mask=False,
            return_token_type_ids=False,
        )
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if len(ids) != len(offsets):
            raise ValueError("Tokenizer returned unaligned ids and offsets")
        for token_id, (start, end) in zip(ids, offsets):
            offset = (
                (message_index, start, end)
                if role == BUYER and _source_offset_eligible(
                    message["text"], start, end, literal_intervals
                )
                else None
            )
            source.append(_Token(token_id, role, message_index, offset))
        if not ids:
            source.append(_Token(None, role, message_index, None))
    if not source:
        return [Window(header, [BUYER] * len(header), [None] * len(header), [])]

    windows: list[Window] = []
    cursor = 0
    while cursor < len(source):
        window = Window(header.copy(), [BUYER] * len(header), [None] * len(header), [])
        end = cursor
        while end < len(source):
            first = source[end]
            marker = markers[first.role]
            available = MAX_LENGTH - len(window.ids) - len(marker) - 1
            if available < (0 if first.id is None else 1):
                break
            window.ids.extend(marker)
            window.segments.extend([first.role] * len(marker))
            window.offsets.extend([None] * len(marker))
            if first.id is None:
                end += 1
            else:
                count = 0
                while (
                    end < len(source) and count < available
                    and source[end].message == first.message
                ):
                    item = source[end]
                    window.ids.append(item.id)
                    window.segments.append(item.role)
                    window.offsets.append(item.offset)
                    end += 1
                    count += 1
            window.ids.append(tokenizer.sep_token_id)
            window.segments.append(first.role)
            window.offsets.append(None)
        if end <= cursor:
            raise ValueError("Window builder made no transcript progress")
        windows.append(window)
        if end == len(source):
            break
        # Approximately 96 formatted transcript tokens (source + role/SEP),
        # excluding the repeated header. Counting formatting keeps overlap
        # bounded even for dense one-token or empty-message transcripts.
        overlap_cost = 0
        next_cursor = end
        previous_message = None
        for position in range(end - 1, cursor, -1):
            item = source[position]
            cost = int(item.id is not None)
            if item.message != previous_message:
                cost += len(markers[item.role]) + 1
            if overlap_cost + cost > OVERLAP:
                break
            overlap_cost += cost
            next_cursor = position
            previous_message = item.message
        cursor = next_cursor
    return windows


def _occurrences(text: str, target: str, *, safe: bool = True):
    """Overlapping exact label matches, not inference candidate generation."""
    cursor = 0
    while target:
        start = text.find(target, cursor)
        if start < 0:
            return
        end = start + len(target)
        left_digit = target[0].isdigit() and start > 0 and text[start - 1].isdigit()
        right_digit = target[-1].isdigit() and end < len(text) and text[end].isdigit()
        if not safe or not (left_digit or right_digit):
            yield start, end
        cursor = start + 1


def _buyer_occurrences(messages, target: str, *, safe: bool = True):
    return [
        (index, start, end)
        for index, message in enumerate(messages) if message["side"] is False
        for start, end in _occurrences(message["text"], target, safe=safe)
    ]


def _apply_gold(messages, windows: list[Window], target: str) -> list[Window]:
    if target == "NONE":
        return windows
    if not isinstance(target, str) or not target:
        raise ValueError("Labeled target must be a nonempty string")
    occurrences = _buyer_occurrences(messages, target)
    any_gold = False
    for window in windows:
        starts = defaultdict(list)
        ends = defaultdict(list)
        for token_index, offset in enumerate(window.offsets):
            if offset is not None:
                message_index, start, end = offset
                starts[message_index, start].append(token_index)
                ends[message_index, end].append(token_index)
        gold = set()
        for message_index, start, end in occurrences:
            for first in starts[message_index, start]:
                for last in ends[message_index, end]:
                    if 0 <= last - first < MAX_SPAN:
                        try:
                            value = extract(messages, window, first, last)
                        except ValueError:
                            continue
                        if value == target:
                            gold.add((first, last))
        window.gold = sorted(gold)
        any_gold |= bool(gold)
    return windows if any_gold else []


def build_windows(row, tokenizer, *, labeled: bool = False) -> list[Window]:
    """Build ≤384-token independent windows; only labeled=True reads target.

    row is a mapping with JSON-string payload and vertical. chat_id is NEVER
    accessed. Unlabeled callers need not provide target (or even allow access).
    """
    messages = _messages(row["payload"])
    windows = _make_windows(messages, row["vertical"], tokenizer)
    return _apply_gold(messages, windows, row["target"]) if labeled else windows


def extract(messages, window: Window, start: int, end: int) -> str:
    """Exact original buyer slice for inclusive token endpoints, or ValueError.

    CLS/null is intentionally invalid here: downstream null handling returns
    NONE without calling extract. Spans cannot contain markers or seller text,
    cross messages, reverse token/character order, or exceed MAX_SPAN=24.
    """
    if (
        type(start) is not int or type(end) is not int
        or start < 0 or end < start or end >= len(window.ids)
        or end - start + 1 > MAX_SPAN
        or not (len(window.ids) == len(window.segments) == len(window.offsets))
    ):
        raise ValueError("Invalid span bounds or window alignment")
    message_index = None
    char_start = None
    previous_end = None
    for position in range(start, end + 1):
        offset = window.offsets[position]
        if (
            not isinstance(offset, tuple) or len(offset) != 3
            or any(type(value) is not int for value in offset)
            or window.segments[position] != BUYER
        ):
            raise ValueError("Span contains a non-buyer/source token")
        index, left, right = offset
        if index < 0 or index >= len(messages):
            raise ValueError("Invalid source message index")
        message = messages[index]
        if message.get("side") is not False or not isinstance(message.get("text"), str):
            raise ValueError("Span source is not a buyer message")
        if not 0 <= left < right <= len(message["text"]):
            raise ValueError("Invalid source character bounds")
        if message_index is None:
            message_index, char_start = index, left
        if index != message_index or (previous_end is not None and left < previous_end):
            raise ValueError("Span crosses messages or reverses source offsets")
        previous_end = right
    return messages[message_index]["text"][char_start:previous_end]


def _require(condition: bool, description: str) -> None:
    if not condition:
        # Descriptions are fixed aggregate check names, never private content.
        raise AssertionError(description)


def _contract_tests(tokenizer) -> dict[str, int]:
    """Synthetic-only tests: no examples or predictions from other versions."""
    checks = Counter()

    def row(messages, target="NONE", vertical="Goods"):
        return {"payload": json.dumps(messages, ensure_ascii=False),
                "vertical": vertical, "target": target}

    class Guarded(dict):
        def __getitem__(self, key):
            _require(key not in {"target", "chat_id"}, "unlabeled field isolation")
            return super().__getitem__(key)

    def must_reject(messages, window, start, end):
        try:
            extract(messages, window, start, end)
        except ValueError:
            checks["invalid_spans_rejected"] += 1
        else:
            raise AssertionError("Invalid synthetic span accepted")

    cases = [[], [{"side": True, "text": "Seller only."}],
             [{"side": False, "text": ""}], [{"side": False, "text": " \t\n"}]]
    for messages in cases:
        windows = build_windows(Guarded(row(messages)), tokenizer)
        _require(bool(windows), "empty/seller-only retention")
        _require(all(not any(w.offsets) and not w.gold for w in windows), "empty gold")
        _require(build_windows(row(messages), tokenizer, labeled=True) == windows,
                 "NONE windows unchanged")
        checks["empty_or_seller_cases"] += 1

    # Natural unknown currency glyphs remain exact source text, including inside
    # repeated targets with original case and internal whitespace preserved.
    messages = [{"side": False, "text": "За 12,5К  ₽? Потом 12,5К  ₽!"},
                {"side": True, "text": "12,5К  ₽"},
                {"side": False, "text": "12,5К  ₽"}]
    target = "12,5К  ₽"
    windows = build_windows(row(messages, target), tokenizer, labeled=True)
    _require(sum(len(w.gold) for w in windows) == 3, "all repeated buyer golds")
    for window in windows:
        for start, end in window.gold:
            _require(extract(messages, window, start, end) == target, "exact roundtrip")
            checks["repeat_exact_roundtrips"] += 1
        for position, offset in enumerate(window.offsets):
            if offset is None:
                must_reject(messages, window, position, position)
    first, last = windows[0].gold[0]
    must_reject(messages, windows[0], last, first)
    must_reject(messages, windows[0], -1, 0)
    must_reject(messages, windows[0], 0, len(windows[0].ids))
    must_reject(messages, windows[0], True, first)
    buyer_positions = [i for i, offset in enumerate(windows[0].offsets) if offset]
    must_reject(messages, windows[0], buyer_positions[0], buyer_positions[-1])

    numeric = [{"side": False, "text": "100; 10; 210; 10."}]
    gold = build_windows(row(numeric, "10"), tokenizer, labeled=True)
    _require(sum(len(w.gold) for w in gold) == 2, "numeric edge safety")
    _require(not build_windows(row([{"side": False, "text": "100"}], "10"),
                               tokenizer, labeled=True), "unsafe positive skipped")
    checks["numeric_boundary_cases"] = 2
    _require(not build_windows(row(messages, "AbsentLabel"), tokenizer, labeled=True),
             "unrecoverable positive skip")
    checks["unrecoverable_positive_cases"] += 1

    # Literal reserved strings are not answer positions. Their IDs are irrelevant:
    # the decision is based on source text before gold alignment.
    for special_text in _reserved_marker_texts(tokenizer):
        special_messages = [{"side": False, "text": "слово " + special_text + " слово"},
                            {"side": True, "text": "слово"}]
        special_row = row(special_messages, special_text)
        special_windows = build_windows(Guarded(special_row), tokenizer)
        found = False
        for window in special_windows:
            for position, token_id in enumerate(window.ids):
                if window.offsets[position] is None:
                    must_reject(special_messages, window, position, position)
                    found = True
            positions = [i for i, offset in enumerate(window.offsets) if offset]
            _require(len(positions) == 2, "special exclusion preserves surrounding buyer tokens")
            must_reject(special_messages, window, positions[0], positions[-1])
        _require(found, "synthetic literal marker present")
        _require(not build_windows(special_row, tokenizer, labeled=True),
                 "special-only gold row skipped")
        _require(not build_windows(row(special_messages, special_messages[0]["text"]),
                                   tokenizer, labeled=True), "gold cannot span special interior")
        valid = build_windows(row(special_messages, "слово"), tokenizer, labeled=True)
        _require(sum(len(w.gold) for w in valid) == 2, "specials never enable seller gold")
        checks["literal_marker_cases"] += 1

    for unknown_text in ("\U0010ffff", "₽"):
        unknown_encoded = tokenizer(unknown_text, add_special_tokens=False,
                                    return_offsets_mapping=True)
        _require(tokenizer.unk_token_id in unknown_encoded["input_ids"],
                 "natural unknown-token fixture")
        unknown_messages = [{"side": False, "text": "слово " + unknown_text + " слово"}]
        for target in (unknown_text, unknown_messages[0]["text"]):
            unknown_windows = build_windows(row(unknown_messages, target), tokenizer, labeled=True)
            _require(bool(unknown_windows), "natural UNK gold retained")
            for window in unknown_windows:
                for start, end in window.gold:
                    _require(extract(unknown_messages, window, start, end) == target,
                             "natural UNK original-text roundtrip")
                    _require(any(window.ids[i] == tokenizer.unk_token_id
                                 and window.offsets[i] is not None
                                 for i in range(start, end + 1)), "UNK source offset retained")
                    checks["natural_unk_gold_roundtrips"] += 1

    mixed = [{"side": False, "text": "₽ [UNK] ₽"}, {"side": True, "text": "₽"}]
    mixed_windows = build_windows(row(mixed, "₽"), tokenizer, labeled=True)
    _require(sum(len(w.gold) for w in mixed_windows) == 2, "same ID natural/literal distinction")
    _require(not build_windows(row(mixed, "[UNK]"), tokenizer, labeled=True),
             "literal UNK rejected alongside natural UNK")
    checks["mixed_literal_and_natural_unk_cases"] = 1
    _require(_literal_marker_intervals("x[UNK]y[SEP]", object()) == [(1, 6), (7, 12)],
             "fallback reserved markers")
    _require(not _source_offset_eligible("x[UNK]y", 0, 3, [(1, 6)])
             and not _source_offset_eligible("x[UNK]y", 3, 7, [(1, 6)]),
             "split marker overlaps rejected")
    checks["fallback_and_split_marker_cases"] = 2

    # Reject even forged non-null seller offsets, whether the role is forged as
    # buyer or the source message is a real buyer with a seller segment.
    seller_source = [{"side": True, "text": "seller"}]
    must_reject(seller_source, Window([100], [BUYER], [(0, 0, 1)], []), 0, 0)
    buyer_source = [{"side": False, "text": "buyer"}]
    must_reject(buyer_source, Window([100], [SELLER], [(0, 0, 1)], []), 0, 0)
    checks["forged_seller_span_cases"] = 2

    # Targets straddle many different window boundaries in one long message.
    long_messages = [{"side": False, "text": " ".join(["слово"] * 950)},
                     {"side": True, "text": " ".join(["слово"] * 410)}]
    long_row = row(long_messages, "слово слово слово")
    plain = build_windows(Guarded(long_row), tokenizer)
    labeled = build_windows(long_row, tokenizer, labeled=True)
    _require(len(plain) > 3 and len(plain) == len(labeled), "sliding long transcript")
    recovered = set()
    source_coverage = set()
    for w, lw in zip(plain, labeled):
        _require((w.ids, w.segments, w.offsets) == (lw.ids, lw.segments, lw.offsets),
                 "label-independent windows")
        _require(len(w.ids) <= MAX_LENGTH, "full window budget")
        source_coverage.update(offset for offset in w.offsets if offset)
        for start, end in lw.gold:
            _require(extract(long_messages, lw, start, end) == long_row["target"],
                     "boundary gold roundtrip")
            recovered.add((lw.offsets[start][0], lw.offsets[start][1], lw.offsets[end][2]))
    _require(recovered == set(_buyer_occurrences(long_messages, long_row["target"])),
             "every boundary-straddling occurrence recoverable")
    _require(len(source_coverage) == 950, "full buyer transcript coverage")
    checks["long_message_occurrences_recovered"] = len(recovered)

    # A single long seller message has no offsets, but its complete token stream
    # must still slide with the seller role and marker restored in every window.
    seller_text = " ".join(["слово"] * 950)
    seller_ids = _encode(seller_text, tokenizer)
    seller_windows = build_windows(row([{"side": True, "text": seller_text}]), tokenizer)
    header = [tokenizer.cls_token_id] + _encode("vertical: goods", tokenizer)
    header.append(tokenizer.sep_token_id)
    seller_marker = _encode("seller:", tokenizer)
    cursor = 0
    for window in seller_windows:
        prefix = len(header) + len(seller_marker)
        content = window.ids[prefix:-1]
        _require(window.ids[:prefix] == header + seller_marker, "seller fragment marker")
        _require(content == seller_ids[cursor:cursor + len(content)],
                 "complete seller transcript tokens")
        _require(window.segments[:len(header)] == [BUYER] * len(header)
                 and window.segments[len(header):] == [SELLER] * (len(window.ids) - len(header))
                 and all(offset is None for offset in window.offsets), "seller fragment role")
        cursor += len(content)
        if cursor < len(seller_ids):
            cursor -= min(OVERLAP - len(seller_marker) - 1, len(content) - 1)
        checks["seller_fragment_windows"] += 1
    _require(cursor == len(seller_ids), "seller transcript not truncated")

    # The span limit applies to token count, not character count, and a positive
    # row with only a 25-token target must be skipped rather than made negative.
    span_messages = [{"side": False, "text": " ".join(["слово"] * 25)}]
    at_limit = " ".join(["слово"] * MAX_SPAN)
    at_limit_windows = build_windows(row(span_messages, at_limit), tokenizer, labeled=True)
    _require(bool(at_limit_windows) and all(
        end - start + 1 == MAX_SPAN for w in at_limit_windows for start, end in w.gold
    ), "24-token span accepted")
    _require(not build_windows(row(span_messages, span_messages[0]["text"]),
                               tokenizer, labeled=True), "25-token gold skipped")
    checks["span_length_boundary_cases"] = 2

    # Unicode, decomposed accents, and all internal whitespace are original
    # Python-character slices, never reconstructed tokenizer text.
    unicode_text = "Перед: Ёж\t\tАБВ\nслово; е\u0301ж."
    unicode_messages = [{"side": False, "text": unicode_text}]
    unicode_target = "Ёж\t\tАБВ\nслово"
    unicode_windows = build_windows(row(unicode_messages, unicode_target), tokenizer, labeled=True)
    _require(bool(unicode_windows) and all(
        extract(unicode_messages, w, start, end) == unicode_target
        for w in unicode_windows for start, end in w.gold
    ), "Unicode internal whitespace preserved")
    checks["unicode_whitespace_cases"] = 1

    # Dense messages and tokenizer-empty messages must also make bounded progress.
    dense = [{"side": bool(i % 2), "text": "x" if i % 3 else ""} for i in range(600)]
    dense_windows = build_windows(row(dense), tokenizer)
    _require(len(dense_windows) > 1, "dense transcript slides")
    _require(all(len(w.ids) <= MAX_LENGTH for w in dense_windows), "dense budget")
    checks["dense_windows_checked"] = len(dense_windows)

    # Direct malformed offsets exercise guards, independently of delimiters.
    synthetic = [{"side": False, "text": "abc def"}, {"side": True, "text": "seller"}]
    bad_offsets = [[(0, 0, 3), (0, 1, 3)], [(0, 0, 3), (1, 0, 3)],
                   [(0, 0, 3), (0, 4, 99)], [(0, 0, 3), (0, 4, 4)],
                   [(0, 0, 3), (-1, 0, 1)], [(0, 0, 3), (4, 0, 1)]]
    for offsets in bad_offsets:
        must_reject(synthetic, Window([1, 1], [BUYER, BUYER], offsets, []), 0, 1)
    two_buyers = [{"side": False, "text": "first"}, {"side": False, "text": "second"}]
    must_reject(two_buyers, Window([1, 1], [BUYER, BUYER],
                                   [(0, 0, 1), (1, 0, 1)], []), 0, 1)
    must_reject(synthetic, Window([1] * 25, [BUYER] * 25,
                                 [(0, 0, 1)] * 25, []), 0, 24)
    must_reject(synthetic, Window([1], [], [(0, 0, 1)], []), 0, 0)
    checks["passed"] = 1
    return dict(checks)


def _audit_windows(messages, windows, tokenizer, counts):
    literal_intervals = [_literal_marker_intervals(message["text"], tokenizer)
                         for message in messages]
    for window in windows:
        n = len(window.ids)
        _require(1 <= n <= MAX_LENGTH, "audit token budget")
        _require(n == len(window.segments) == len(window.offsets), "audit alignment")
        _require(window.ids[0] == tokenizer.cls_token_id and window.offsets[0] is None,
                 "audit CLS null")
        _require(window.ids[-1] == tokenizer.sep_token_id, "audit final SEP")
        _require(all(type(value) is int for value in window.ids), "integer token IDs")
        _require(set(window.segments) <= {BUYER, SELLER}, "audit roles")
        _require(not window.gold, "audit unlabeled gold empty")
        previous = None
        for position, offset in enumerate(window.offsets):
            if offset is None:
                previous = None
                # Every non-source token, including sellers, must reject extraction.
                try:
                    extract(messages, window, position, position)
                except ValueError:
                    counts["nonbuyer_token_rejections"] += 1
                else:
                    raise AssertionError("Nonbuyer token accepted")
                continue
            index, left, right = offset
            _require(_source_offset_eligible(messages[index]["text"], left, right,
                                             literal_intervals[index]),
                     "audit literal marker has no answer offset")
            _require(messages[index]["side"] is False, "audit buyer source only")
            _require(window.segments[position] == BUYER, "audit buyer segment")
            value = extract(messages, window, position, position)
            _require(value == messages[index]["text"][left:right], "token roundtrip")
            if previous is not None:
                _require(index == previous[0] and left >= previous[2], "source order")
            previous = offset
            counts["buyer_token_roundtrips"] += 1
            counts["natural_unk_buyer_token_roundtrips"] += (
                window.ids[position] == tokenizer.unk_token_id
            )
            # Check longest legal <=24-token source span beginning here, too.
            last = position
            while last + 1 < min(n, position + MAX_SPAN):
                next_offset = window.offsets[last + 1]
                if next_offset is None or next_offset[0] != index:
                    break
                last += 1
            _require(extract(messages, window, position, last)
                     == messages[index]["text"][left:window.offsets[last][2]],
                     "maximal span roundtrip")
            counts["maximal_span_roundtrips"] += 1
        counts["windows"] += 1
        counts["window_tokens"] += n
        counts["max_window_tokens"] = max(counts["max_window_tokens"], n)


def audit() -> dict[str, Any]:
    """Read train.csv only; never export source text, identifiers or target values."""
    tokenizer = load_tokenizer()
    synthetic = _contract_tests(tokenizer)
    totals = Counter()
    per_vertical = defaultdict(Counter)
    window_histogram = Counter()
    gold_histogram = Counter()
    source_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with (ROOT / "train.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            messages = _messages(row["payload"])
            # Explicitly drop chat_id, even from the internal builder input.
            data = {"payload": row["payload"], "vertical": row["vertical"]}
            windows = build_windows(data, tokenizer)
            _require(bool(windows), "audit all rows retained for evaluation")
            _audit_windows(messages, windows, tokenizer, totals)
            window_histogram[len(windows)] += 1
            vertical = row["vertical"] if row["vertical"] in {
                "Goods", "Transport", "Realty", "Services"
            } else "unknown"
            stats = per_vertical[vertical]
            stats["rows"] += 1
            totals["rows"] += 1
            target = row["target"]
            labeled = build_windows(dict(data, target=target), tokenizer, labeled=True)
            if labeled:
                _require(len(labeled) == len(windows), "audit window cardinality stable")
                for plain, trained in zip(windows, labeled):
                    _require((plain.ids, plain.segments, plain.offsets)
                             == (trained.ids, trained.segments, trained.offsets),
                             "audit labels cannot affect windows")
            for counts in (totals, stats):
                counts["evaluation_rows_retained"] += 1
                counts["labeled_rows_retained"] += bool(labeled)
                counts["null_rows" if target == "NONE" else "positive_rows"] += 1
            if target == "NONE":
                _require(bool(labeled) and all(not w.gold for w in labeled),
                         "audit NONE supervision")
                gold_histogram[0] += 1
                continue

            raw = _buyer_occurrences(messages, target, safe=False)
            safe = _buyer_occurrences(messages, target)
            recovered = set()
            n_gold = 0
            for window in labeled:
                _require(window.gold == sorted(set(window.gold)), "audit gold uniqueness")
                for start, end in window.gold:
                    _require(extract(messages, window, start, end) == target,
                             "audit gold exact roundtrip")
                    recovered.add((window.offsets[start][0], window.offsets[start][1],
                                   window.offsets[end][2]))
                    n_gold += 1
                totals["positive_row_negative_windows"] += not bool(window.gold)
            _require(recovered <= set(safe), "audit only exact safe buyer golds")
            for counts in (totals, stats):
                counts["exact_buyer_substring_rows"] += bool(raw)
                counts["safe_exact_buyer_rows"] += bool(safe)
                counts["recoverable_positive_rows"] += bool(recovered)
                counts["skipped_positive_rows"] += not bool(recovered)
                counts["no_exact_buyer_substring_rows"] += not bool(raw)
                counts["numeric_boundary_excluded_rows"] += bool(raw) and not bool(safe)
                counts["alignment_or_length_failure_rows"] += bool(safe) and not bool(recovered)
                counts["repeat_target_rows_raw"] += len(raw) > 1
                counts["repeat_target_rows_safe"] += len(safe) > 1
                counts["repeat_target_rows_recovered"] += len(recovered) > 1
                counts["raw_exact_occurrences"] += len(raw)
                counts["safe_exact_occurrences"] += len(safe)
                counts["recovered_unique_occurrences"] += len(recovered)
                counts["unrecoverable_safe_occurrences"] += len(safe) - len(recovered)
                counts["gold_pairs_including_overlap"] += n_gold
            gold_histogram[n_gold] += 1
            # Classify every missed safe occurrence without disclosing its value.
            # Distinguish literal marker exclusions from ordinary boundary/length
            # failures. Natural UNK is not excluded, regardless of its token ID.
            missed = set(safe) - recovered
            literal_intervals = {
                index: _literal_marker_intervals(messages[index]["text"], tokenizer)
                for index in {item[0] for item in missed}
            }
            start_positions = defaultdict(list)
            end_positions = defaultdict(list)
            for wi, window in enumerate(windows):
                for position, offset in enumerate(window.offsets):
                    if offset is not None:
                        index, left, right = offset
                        start_positions[index, left].append((wi, position))
                        end_positions[index, right].append((wi, position))
            literal_misses = 0
            for occurrence in missed:
                index, left, right = occurrence
                starts = start_positions[index, left]
                ends = end_positions[index, right]
                if any(a < right and b > left for a, b in literal_intervals[index]):
                    reason = "missed_occurrence_literal_marker"
                    literal_misses += 1
                elif not starts or not ends:
                    reason = "missed_occurrence_token_boundary"
                else:
                    distances = [b - a + 1 for wa, a in starts for wb, b in ends
                                 if wa == wb and b >= a]
                    reason = ("missed_occurrence_over_max_span" if distances
                              and min(distances) > MAX_SPAN
                              else "missed_occurrence_window_or_offset")
                totals[reason] += 1
                stats[reason] += 1
            for counts in (totals, stats):
                counts["rows_with_missed_literal_marker_occurrences"] += bool(literal_misses)
                counts["literal_marker_failure_positive_rows"] += bool(literal_misses) and not bool(recovered)

    _require(totals["exact_buyer_substring_rows"] == EXPECTED_EXACT_BUYER_CEILING,
             "train exact buyer substring ceiling changed")
    _require(totals["evaluation_rows_retained"] == totals["rows"], "all eval rows retained")
    totals["invalid_gold_spans"] = 0
    totals["window_alignment_failures"] = 0
    totals["label_dependent_window_failures"] = 0
    totals["literal_marker_answer_offset_failures"] = 0
    # Include explicit zero-valued failure categories in the saved evidence.
    for counts in [totals, *per_vertical.values()]:
        for key in ("missed_occurrence_token_boundary", "missed_occurrence_over_max_span",
                    "missed_occurrence_window_or_offset", "missed_occurrence_literal_marker"):
            counts[key] += 0
    for counts in [totals, *per_vertical.values()]:
        ceiling = counts["exact_buyer_substring_rows"]
        counts["coverage_percent_of_exact_buyer_ceiling"] = round(
            100 * counts["recoverable_positive_rows"] / ceiling, 6
        ) if ceiling else 0.0
    report = {
        "status": "passed", "source": "train.csv only", "device": "CPU tokenizer only",
        "implementation_sha256": source_digest,
        "tokenizer": {"path": "generated/v5_encoder", "class": type(tokenizer).__name__,
                      "local_files_only": True, "is_fast": tokenizer.is_fast,
                      "do_lower_case": tokenizer.do_lower_case,
                      "reserved_literal_marker_texts": list(_reserved_marker_texts(tokenizer)),
                      "natural_unk_answers_eligible": True,
                      "answer_id_blacklist": False},
        "contract": {"max_length": MAX_LENGTH, "max_span": MAX_SPAN,
                     "formatted_transcript_token_overlap": OVERLAP, "buyer_role": BUYER,
                     "seller_role": SELLER, "gold_endpoints": "inclusive",
                      "offset_endpoints": "end-exclusive original Python character indices",
                      "answer_eligibility": "buyer source offsets only; literal reserved marker text excluded",
                     "unrecoverable_labeled_positive": "empty list; skip row loss",
                     "evaluation": "labeled=False; never filter rows"},
        "expected_exact_buyer_substring_ceiling": EXPECTED_EXACT_BUYER_CEILING,
        "synthetic_contract_checks": synthetic, "totals": dict(sorted(totals.items())),
        "per_vertical": {key: dict(sorted(value.items()))
                         for key, value in sorted(per_vertical.items())},
        "windows_per_row_histogram": dict(sorted(window_histogram.items())),
        "gold_pairs_per_row_histogram": dict(sorted(gold_histogram.items())),
    }
    AUDIT_PATH.mkdir(parents=True, exist_ok=True)
    (AUDIT_PATH / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit"])
    parser.parse_args()
    report = audit()
    # Only aggregate counts go to stdout or evidence, never individual rows.
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
