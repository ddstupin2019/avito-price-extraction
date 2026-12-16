"""Pure aggregate diagnostics for supplied Services rows and V5 OOF scores."""
import json
import math
import re
from collections import Counter, defaultdict

from approaches.v3 import v3
from approaches.v4 import v4


PATTERNS = {
    'offer_budget': r'предлага|предлож|готов|бюджет|максимум|потолок|рассчитыва|могу\s+(?:дать|заплат)|куплю|возьму|\bдам\b',
    'price_quote': r'цен[аыуеой]|стоимост|стоит|оцен|озвуч|говорил|сказал',
    'question': r'\?|сколько|какая\s+цена',
    'negation_expensive': r'дорого|не\s+(?:готов|могу|подход|устраива|потян)',
    'discount': r'скид|скин|сброс|торг',
    'delivery': r'достав|пересыл|курьер',
    'exchange_surcharge': r'доплат|обмен',
    'units_quantity_time': r'час|день|дня|дней|сут|недел|месяц|срок|метр|площад|размер|штук|количеств|\b(?:см|кг|шт)\b',
    'rate': r'(?:за|в|на)\s+(?:час|день|сут|месяц|метр|м[²2]|штук)|почас',
    'range': r'\d\s*(?:[-–—]|до|или)\s*\d',
    'currency': r'руб|₽|\brub\b|\brur\b|\bр\.(?:\s|$)|\$|€|евро|доллар',
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in PATTERNS.items()}
REVIEW_MARKERS = ('seller_same_text_before', 'question', 'negation_expensive', 'discount',
                  'delivery', 'exchange_surcharge', 'units_quantity_time', 'rate',
                  'range', 'higher_value_candidate', 'later_buyer_candidate')


def _key(pair):
    candidate, probability = pair
    return probability, candidate.value, candidate.confidence, candidate.index, candidate.start


def _seller_repeat(messages, candidate, bounded):
    """Return prior/later seller literal repeats, optionally with digit boundaries."""
    literal = re.escape(candidate.text)
    pattern = re.compile((r'(?<!\d)' if bounded else '') + literal +
                         (r'(?!\d)' if bounded else ''), re.I)
    return tuple(any(pattern.search(message['text']) for message in part if message['side'])
                 for part in (messages[:candidate.index], messages[candidate.index + 1:]))


def audit(rows, groups, scores):
    """Audit aligned Services rows, candidates and blended probabilities without I/O.

    Each row requires vertical, target and JSON payload. Candidates follow the V5
    candidate interface. Results are aggregate counts, not semantic adjudications.
    """
    v4._check_alignment(rows, groups, scores, 'audit')
    if any(row.get('vertical') != 'Services' for row in rows):
        raise ValueError('audit requires Services-only rows')
    if any(not isinstance(row.get('target'), str) or not row['target'] for row in rows):
        raise ValueError('audit requires non-empty target strings')
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
           for probabilities in scores for p in probabilities):
        raise ValueError('audit probabilities must be finite numbers in [0, 1]')
    predictions = v3._convert(rows, groups, scores, v3.THRESHOLDS)
    counts, partition = Counter(), Counter()
    features, review = defaultdict(Counter), defaultdict(Counter)
    threshold = v3.THRESHOLDS['Services']
    for row, candidates, probabilities, guess in zip(rows, groups, scores, predictions):
        gold = row['target']
        kind = ('tn' if gold == 'NONE' else 'tp') if guess == gold else (
            'fp' if gold == 'NONE' else 'fn' if guess == 'NONE' else 'wrong')
        counts[kind] += 1
        pairs = list(zip(candidates, probabilities))
        eligible = [pair for pair in pairs if pair[1] > threshold]
        selected = max(eligible, key=_key)[0] if eligible else None
        if (selected.text if selected else 'NONE') != guess:
            raise ValueError('selector reconstruction mismatch')
        messages = json.loads(row['payload'])
        if not isinstance(messages, list) or any(
                not isinstance(m, dict) or type(m.get('side')) is not bool
                or not isinstance(m.get('text'), str) for m in messages):
            raise ValueError('invalid message payload')
        for candidate in candidates:
            if (not 0 <= candidate.index < len(messages) or
                    messages[candidate.index]['side'] is not False or
                    not 0 <= candidate.start < candidate.end <= len(messages[candidate.index]['text']) or
                    messages[candidate.index]['text'][candidate.start:candidate.end] != candidate.text):
                raise ValueError('candidate span or buyer role mismatch')
        exact = [pair for pair in pairs if gold != 'NONE' and pair[0].text == gold]
        boundary = False
        if gold != 'NONE' and not exact:
            for candidate in candidates:
                text = messages[candidate.index]['text']
                start = text.find(gold)
                while start >= 0:
                    boundary |= candidate.start < start + len(gold) and start < candidate.end
                    start = text.find(gold, start + 1)
        if kind == 'wrong' and exact:
            boundary |= any(x.index == selected.index and x.start < selected.end and selected.start < x.end
                            for x, _ in exact)
        if kind in ('fp', 'fn', 'wrong'):
            category = ('boundary_signal' if boundary else 'unreachable_exact_target' if gold != 'NONE' and not exact
                        else 'uncertain_semantics_or_selection')
            partition[category] += 1
            partition[kind + ':' + category] += 1
        candidate = selected if selected else max(pairs, key=_key)[0] if pairs else None
        f = features[kind]
        f['rows'] += 1
        f['has_candidate'] += bool(candidate)
        f['exact_target_candidate'] += bool(exact)
        f['multiple_distinct_candidate_texts'] += len({x.text for x in candidates}) > 1
        if not candidate:
            f['no_candidate'] += 1
            continue
        text = messages[candidate.index]['text']
        local = text[max(0, candidate.start - 40):candidate.end + 40]
        marks = {name: bool(pattern.search(local)) for name, pattern in PATTERNS.items()}
        before, after = _seller_repeat(messages, candidate, True)
        legacy_before, legacy_after = _seller_repeat(messages, candidate, False)
        marks.update({
            'digits_only': bool(re.fullmatch(r'\d+', candidate.text)),
            'other_digit_run_same_message': bool(re.search(r'\d', text[:candidate.start] + text[candidate.end:])),
            'other_distinct_candidate': any(x.text != candidate.text for x in candidates),
            'seller_same_text_before': before,
            'seller_same_text_after': after,
            'seller_same_text_before_legacy_substring': legacy_before,
            'seller_same_text_after_legacy_substring': legacy_after,
            'later_buyer_candidate': any(x.index > candidate.index for x in candidates),
            'earlier_buyer_candidate': any(x.index < candidate.index for x in candidates),
            'higher_value_candidate': any(x.value > candidate.value for x in candidates),
            'below_or_equal_threshold': selected is None,
        })
        for name, present in marks.items():
            f[name] += present
        if selected:
            r = review[kind]
            r['selected_predictions'] += 1
            for name in REVIEW_MARKERS:
                r[name] += marks[name]
            r['no_local_offer_budget_marker'] += not marks['offer_budget']
    return {
        'counts': dict(counts),
        'error_partition': dict(partition),
        'candidate_context_by_outcome': {k: dict(v) for k, v in features.items()},
        'selected_prediction_review_cohorts': {k: dict(v) for k, v in review.items()},
        'interpretation': {
            'partition': 'Exclusive precedence: boundary signal, absent exact target candidate, then uncertain. Boundary can itself be unreachable. FP always uncertain; no category proves a cause.',
            'boundary': 'Literal target overlaps a candidate if exact target is absent, or selected overlaps an exact-target occurrence for wrong predictions; overlap does not establish semantic equivalence.',
            'context': 'Winner, or highest-scored candidate when NONE; regex in same-message +/-40 characters. Markers overlap and are non-causal. Candidate marker denominator is has_candidate.',
            'role_chronology': 'Seller repeats use case-insensitive literal text with digit boundaries; legacy substring counts are separate. Candidate chronology uses message order; higher value is parser output, not proof of an acceptable price.',
            'constraints': 'Only buyer acceptable purchase price; maximum acceptable amount or upper range endpoint; seller quote, discount, delivery and exchange surcharge alone excluded; exact original span required.',
            'review': 'Check selected-prediction cohorts against full role-ordered dialogue and compare corresponding correct controls; markers alone do not establish annotation validity.',
            'limitations': 'Heuristic associations, not manual adjudication. This function does not verify input provenance or OOF identity.',
        },
    }
