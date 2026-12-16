"""Synthetic V12 contracts; no datasets, network, or accelerator required.

Validation failures in views and role are assumed to use ValueError, as in V10.
"""

import json
import math
import unittest

from approaches.v1 import prices
from approaches.common import solution
from approaches.v3 import v3
from approaches.v6 import v6
from approaches.v10 import v10


def row(identifier, amount, vertical="Services"):
    return {
        "chat_id": identifier,
        "vertical": vertical,
        "target": str(amount),
        "payload": json.dumps([{"side": False, "text": f"Budget {amount} rubles"}]),
        "extra": "private",
    }


class ProtectedRow(dict):
    def __getitem__(self, key):
        if key in {"target", "chat_id", "id"}:
            raise AssertionError(f"held field accessed: {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in {"target", "chat_id", "id"}:
            raise AssertionError(f"held field accessed: {key}")
        return super().get(key, default)

    def __contains__(self, key):
        if key in {"target", "chat_id", "id"}:
            raise AssertionError(f"held field checked: {key}")
        return super().__contains__(key)


class SplitTests(unittest.TestCase):
    def test_full_dataset_folds_and_clusters_are_projected_in_order(self):
        from approaches.v12 import v12

        rows = [row("shared", 100), row("shared", 200, "Goods"),
                row("other", 200), row("last", 300)]
        positions = [0, 2, 3]
        services = [rows[i] for i in positions]
        full_folds = solution.fold_ids(rows)
        self.assertEqual(full_folds[0], full_folds[2])
        self.assertEqual(v10._clusters(rows, positions), [[0, 1], [2]])
        self.assertEqual(v12.split(rows), (
            services, v6._groups(services), [full_folds[i] for i in positions],
            v10._clusters(rows, positions),
        ))


class ViewsTests(unittest.TestCase):
    def test_views_preserve_order_and_whitelist_fields(self):
        from approaches.v12 import v12

        rows = [row(str(i), 100 + i) for i in range(4)]
        groups = v6._groups(rows)
        folds = [1, 0, 1, 0]
        expected_train = [{key: rows[i][key] for key in ("payload", "vertical", "target")}
                          for i in (0, 2)]
        expected_held = [{key: rows[i][key] for key in ("payload", "vertical")}
                         for i in (1, 3)]
        self.assertEqual(v12.views(rows, groups, folds, 0), (
            expected_train, expected_held, [groups[0], groups[2]], [groups[1], groups[3]],
        ))

    def test_views_reject_non_services(self):
        from approaches.v12 import v12

        rows = [row("g", 100, "Goods")]
        with self.assertRaises(ValueError):
            v12.views(rows, v6._groups(rows), [0], 0)

    def test_views_reject_misaligned_inputs(self):
        from approaches.v12 import v12

        rows = [row("a", 100)]
        groups = v6._groups(rows)
        for bad_groups, folds in (([], [0]), (groups, [])):
            with self.subTest(groups=bad_groups, folds=folds), self.assertRaises(ValueError):
                v12.views(rows, bad_groups, folds, 0)


class SelectTests(unittest.TestCase):
    def test_strict_threshold_and_v3_tiebreaks(self):
        from approaches.v12 import v12

        first = prices.Candidate("100", 0, 0, 3, 100, 1.0)
        second = prices.Candidate("200", 0, 4, 7, 200, 1.0)
        groups = [[first], [first], [first, second], []]
        scores = [[0.5], [math.nextafter(0.5, 1)], [0.8, 0.8], []]
        expected = [v3._choose(group, values, 0.5)
                    for group, values in zip(groups, scores)]
        self.assertEqual(expected, ["NONE", "100", "200", "NONE"])
        self.assertEqual(v12.select(groups, scores, 0.5), expected)

    def test_select_rejects_misaligned_scores(self):
        from approaches.v12 import v12

        item = prices.Candidate("100", 0, 0, 3, 100, 1.0)
        for groups, scores in (([[item]], []), ([[item]], [[]]), ([], [[]])):
            with self.subTest(groups=groups, scores=scores), self.assertRaises(ValueError):
                v12.select(groups, scores, 0.5)

    def test_select_rejects_invalid_probabilities(self):
        from approaches.v12 import v12

        item = prices.Candidate("100", 0, 0, 3, 100, 1.0)
        for value in (float("nan"), float("inf"), -0.01, 1.01, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                v12.select([[item]], [[value]], 0.5)


class RoleTests(unittest.TestCase):
    def test_fit_predict_preserves_shape_and_never_reads_held_labels_or_ids(self):
        from approaches.v12 import v12_role

        training = [row("train", 100)]
        held = [row("held", 200), row("empty", 300)]
        held[1]["payload"] = json.dumps([{"side": False, "text": "hello"}])
        train_groups = v6._groups(training)
        groups = v6._groups(held)
        self.assertTrue(train_groups[0])
        self.assertTrue(groups[0])
        self.assertEqual(groups[1], [])
        result = v12_role.fit_predict(training, [ProtectedRow(r) for r in held],
                                      train_groups, groups)
        self.assertIsInstance(result, list)
        self.assertEqual([len(values) for values in result], [len(group) for group in groups])
        self.assertTrue(all(isinstance(value, float) for values in result for value in values))

    def test_fit_predict_rejects_non_services_in_both_partitions(self):
        from approaches.v12 import v12_role

        service = row("s", 100)
        goods = row("g", 200, "Goods")
        for training, held in (([goods], [service]), ([service], [goods])):
            with self.subTest(training=training), self.assertRaises(ValueError):
                v12_role.fit_predict(training, held, v6._groups(training), v6._groups(held))

    def test_fit_predict_rejects_misalignment_in_both_partitions(self):
        from approaches.v12 import v12_role

        training = [row("s", 100)]
        held = [row("h", 200)]
        train_groups, groups = v6._groups(training), v6._groups(held)
        for bad_train, bad_held in (([], groups), (train_groups, [])):
            with self.subTest(train=bad_train, held=bad_held), self.assertRaises(ValueError):
                v12_role.fit_predict(training, held, bad_train, bad_held)


if __name__ == "__main__":
    unittest.main()
