"""Synthetic, CPU-only public contracts for V11.

Validation errors are assumed to be ValueError, consistent with prior versions.
"""

import json
import unittest

from approaches.v1 import prices


def row(index, vertical="Services"):
    text = f"Synthetic amount {100 + index}"
    return {
        "chat_id": f"synthetic-{index}",
        "payload": json.dumps([{"side": False, "text": text}]),
        "vertical": vertical,
        "target": str(100 + index),
    }


def group(item):
    text = json.loads(item["payload"])[0]["text"]
    number = item["target"]
    start = text.index(number)
    return [prices.Candidate(number, 0, start, start + len(number), int(number), 1.0)]


class ViewsTests(unittest.TestCase):
    def test_views_preserve_full_training_and_services_held_order_and_privacy(self):
        from approaches.v11 import v11

        rows = [row(0, "Goods"), row(1), row(2), row(3, "Goods"), row(4)]
        groups = [group(item) for item in rows]
        folds = [0, 1, 0, 1, 0]
        actual = v11._views(rows, groups, folds, 0)
        self.assertEqual(actual, (
            [{key: rows[i][key] for key in ("payload", "vertical", "target")}
             for i in (1, 3)],
            [{key: rows[i][key] for key in ("payload", "vertical")}
             for i in (2, 4)],
            [groups[i] for i in (1, 3)],
            [groups[i] for i in (2, 4)],
        ))


class FitFoldTests(unittest.TestCase):
    def setUp(self):
        self.service = row(0)
        self.goods = row(1, "Goods")
        self.train_rows = [self.goods, self.service]
        self.train_groups = [group(item) for item in self.train_rows]

    def test_empty_held_groups_return_three_aligned_empty_lists_for_positive_seeds(self):
        from approaches.v11 import v11_model

        held = [{"payload": row(i)["payload"], "vertical": "Services"} for i in (2, 3)]
        for seed in (1, 42, 137):
            with self.subTest(seed=seed):
                result = v11_model.fit_fold(
                    self.train_rows, held, self.train_groups, [[], []], seed=seed
                )
                self.assertEqual(result, {
                    "services_only": [[], []], "general": [[], []], "adapted": [[], []]
                })

    def test_empty_held_rows_return_empty_lists(self):
        from approaches.v11 import v11_model

        result = v11_model.fit_fold(
            self.train_rows, [], self.train_groups, [], seed=42
        )
        self.assertEqual(result, {"services_only": [], "general": [], "adapted": []})

    def test_rejects_non_services_held_row(self):
        from approaches.v11 import v11_model

        with self.assertRaises(ValueError):
            v11_model.fit_fold(self.train_rows, [self.goods], self.train_groups, [[]], seed=42)

    def test_rejects_no_usable_services_training_candidates(self):
        from approaches.v11 import v11_model

        for rows, groups in (([self.goods], [group(self.goods)]),
                             (self.train_rows, [group(self.goods), []]), ([], [])):
            with self.subTest(rows=len(rows), groups=groups), self.assertRaises(ValueError):
                v11_model.fit_fold(rows, [], groups, [], seed=42)

    def test_rejects_training_row_group_misalignment(self):
        from approaches.v11 import v11_model

        with self.assertRaises(ValueError):
            v11_model.fit_fold(self.train_rows, [], self.train_groups[:1], [], seed=42)

    def test_rejects_held_row_group_misalignment(self):
        from approaches.v11 import v11_model

        with self.assertRaises(ValueError):
            v11_model.fit_fold(self.train_rows, [self.service], self.train_groups, [], seed=42)


if __name__ == "__main__":
    unittest.main()
