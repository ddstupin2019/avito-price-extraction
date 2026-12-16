"""Synthetic grouping and candidate span regression tests."""

import json
import unittest
from collections import Counter

from approaches.v1 import prices
from approaches.common import solution


def row(chat_id, text, vertical="Goods", target="NONE"):
    return {"chat_id": chat_id, "vertical": vertical, "target": target,
            "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False)}


class FoldTests(unittest.TestCase):
    def test_deterministic_and_balanced_across_unique_strata(self):
        rows = [row(f"{vertical}-{positive}-{i}", f"unique {vertical} {positive} {i}",
                    vertical, "100" if positive else "NONE")
                for vertical in solution.VERTICALS for positive in (False, True)
                for i in range(10)]
        folds = solution.fold_ids(rows)
        self.assertEqual(folds, solution.fold_ids(rows))
        self.assertEqual(len(folds), len(rows))
        self.assertEqual(set(folds), set(range(solution.FOLD_COUNT)))
        for vertical in solution.VERTICALS:
            for positive in (False, True):
                counts = Counter(fold for item, fold in zip(rows, folds)
                                 if item["vertical"] == vertical
                                 and (item["target"] != "NONE") == positive)
                self.assertEqual([counts[i] for i in range(solution.FOLD_COUNT)], [2] * 5)
        reversed_folds = solution.fold_ids(list(reversed(rows)))
        self.assertEqual(folds, list(reversed(reversed_folds)))

    def test_transitive_id_and_normalized_payload_connections(self):
        rows = [row("same", "first unique"),
                row("same", "  ＨＥＬＬＯ\tWorld  "),
                row("other", "hello world"),
                row("other", "third unique"),
                row("independent", "unrelated payload")]
        folds = solution.fold_ids(rows)
        self.assertEqual(len(set(folds[:4])), 1)
        self.assertEqual(len(folds), 5)

    def test_requires_nonempty_targets(self):
        for target in (None, ""):
            item = row("x", "text")
            if target is None:
                del item["target"]
            else:
                item["target"] = target
            with self.subTest(target=target), self.assertRaises(ValueError):
                solution.fold_ids([item])


class CandidateTests(unittest.TestCase):
    def test_buyer_original_slices_exclude_digits_in_placeholders_and_seller(self):
        messages = [
            {"side": True, "text": "Продам за 9000 рублей"},
            {"side": False, "text": "<phone12345> [телефон 9876] За 12,5к заберу"},
            {"side": False, "text": "[phone 1122] Предлагаю 3000 руб."},
        ]
        found = prices.candidates(messages, "Goods")
        self.assertEqual([(c.index, c.text) for c in found], [(1, "12,5к"), (2, "3000 руб.")])
        for candidate in found:
            self.assertIs(messages[candidate.index]["side"], False)
            self.assertEqual(messages[candidate.index]["text"][candidate.start:candidate.end],
                             candidate.text)
        self.assertEqual([c.value for c in found], [12500, 3000])


if __name__ == "__main__":
    unittest.main()
