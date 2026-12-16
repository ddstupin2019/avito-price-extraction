"""Synthetic V6 contracts; no datasets, model assets, network, or GPU are used."""

import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from approaches.common import solution
from approaches.v4 import v4
from approaches.v6 import v6
from approaches.v6 import v6_base
from approaches.v6 import v6_meta


BASES = ("logistic", "boost", "focus", "neural")
METHODS = ("stack", "rank", "gate", "experts")


def row(i, text, target="NONE"):
    return {"chat_id": str(i), "vertical": "Goods", "target": target,
            "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False)}


class ProtectedRow(dict):
    def __getitem__(self, key):
        if key in ("target", "chat_id"):
            raise AssertionError("prediction label/ID accessed: " + key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("target", "chat_id"):
            raise AssertionError("prediction label/ID accessed: " + key)
        return super().get(key, default)

    def __contains__(self, key):
        if key in ("target", "chat_id"):
            raise AssertionError("prediction label/ID checked: " + key)
        return super().__contains__(key)


def score_groups(groups, high):
    return {name: [[(0.98 if flag else 0.02) for _ in group]
                   for group, flag in zip(groups, high)] for name in BASES}


def fake_base(calls):
    def fit(train_rows, rows, train_groups, groups):
        assert len(train_rows) == len(train_groups)
        assert len(rows) == len(groups)
        calls.append((tuple(r["payload"] for r in train_rows),
                      tuple(r["payload"] for r in rows)))
        # Training content influences the response, exposing stale cache results.
        value = (sum(sum(map(ord, r["payload"])) for r in train_rows) % 79 + 10) / 100
        return {name: [[value + i / 1000 + (sum(map(ord, r["payload"])) % 10) / 10000
                         for _ in group] for r, group in zip(rows, groups)]
                for i, name in enumerate(BASES)}
    return fit


class BaseOOFTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i, f"За {1000 + i * 100} рублей") for i in range(10)]
        self.groups = v4._prepare(self.rows)
        self.folds = [i % 5 for i in range(10)]
        self.assertTrue(all(self.groups))

    def check_shape(self, result, excluded=None):
        self.assertEqual(set(result), set(BASES))
        for values in result.values():
            self.assertEqual(len(values), len(self.rows))
            for fold, group, probs in zip(self.folds, self.groups, values):
                self.assertEqual(len(probs), 0 if fold == excluded else len(group))
                self.assertTrue(all(math.isfinite(float(x)) and 0 <= x <= 1 for x in probs))

    def test_oof_exclusion_alignment_and_order(self):
        for outer in (None, 1):
            calls = []
            with self.subTest(outer=outer), patch.object(v6_base, "fit_predict", side_effect=fake_base(calls)):
                result = v6_base.oof(self.rows, self.groups, self.folds, outer=outer)
                self.check_shape(result, outer)
                self.assertEqual(len(calls), 5 if outer is None else 4)
                lookup = {r["payload"]: i for i, r in enumerate(self.rows)}
                for train, held in calls:
                    held_folds = {self.folds[lookup[payload]] for payload in held}
                    self.assertEqual(len(held_folds), 1 if outer is None else 2)
                    excluded = held_folds
                    if outer is not None:
                        self.assertIn(outer, excluded)
                    self.assertEqual(set(train), {r["payload"] for r, f in zip(self.rows, self.folds)
                                                  if f not in excluded})
                    self.assertEqual(set(held), {r["payload"] for r, f in zip(self.rows, self.folds)
                                                 if f in held_folds})
                # The fake's model-specific offset checks model and candidate alignment.
                for i, group in enumerate(self.groups):
                    if self.folds[i] != outer:
                        for k, name in enumerate(BASES):
                            self.assertEqual(len(result[name][i]), len(group))
                            self.assertAlmostEqual(result[name][i][0] - result[BASES[0]][i][0], k / 1000)

    def test_pair_cache_reuse_and_invalidation(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(v6_base, "_environment", return_value={"synthetic": True}), \
             patch.object(v6_base, "fit_predict", side_effect=fake_base(calls)):
            cache = Path(directory)
            first = v6_base.oof(self.rows, self.groups, self.folds, outer=0, cache_dir=cache)
            self.assertEqual(len(calls), 4)
            v6_base.oof(self.rows, self.groups, self.folds, outer=1, cache_dir=cache)
            # Pair {0,1} is already fitted, the other two pairs are new.
            self.assertEqual(len(calls), 7)
            self.assertEqual(v6_base.oof(self.rows, self.groups, self.folds, outer=0, cache_dir=cache), first)
            self.assertEqual(len(calls), 7)
            changed = [dict(r) for r in self.rows]
            changed[2] = row(2, "За 9999 рублей")
            changed_groups = v4._prepare(changed)
            before = len(calls)
            cached = v6_base.oof(changed, changed_groups, self.folds, outer=0, cache_dir=cache)
            self.assertGreater(len(calls), before)
            fresh = v6_base.oof(changed, changed_groups, self.folds, outer=0)
            self.assertEqual(cached, fresh)
            reassigned = self.folds.copy()
            reassigned[1], reassigned[2] = reassigned[2], reassigned[1]
            before = len(calls)
            cached = v6_base.oof(self.rows, self.groups, reassigned, outer=0, cache_dir=cache)
            self.assertGreater(len(calls), before)
            self.assertEqual(cached, v6_base.oof(self.rows, self.groups, reassigned, outer=0))


class MetaTests(unittest.TestCase):
    def test_methods_learn_signal_without_prediction_label_or_id(self):
        self.assertEqual(v6_meta.MODELS, METHODS)
        # Balanced strong signal, repeated with varied amounts and IDs.
        train = [row(i, f"Сумма {1000 + i * 10} рублей",
                     f"{1000 + i * 10} рублей" if i % 2 == 0 else "NONE")
                 for i in range(80)]
        train_groups = v4._prepare(train)
        self.assertTrue(all(train_groups))
        train_scores = score_groups(train_groups, [i % 2 == 0 for i in range(80)])
        rows = [row("positive", "Сумма 9100 рублей"), row("negative", "Сумма 9200 рублей"),
                row("empty", "Привет"), row("duplicate", "Сумма 9100 рублей")]
        groups = v4._prepare(rows)
        self.assertTrue(groups[0] and groups[1])
        self.assertEqual(groups[2], [])
        scores = score_groups(groups, [True, False, False, True])
        expected = ["9100 рублей", "NONE", "NONE", "9100 рублей"]
        protected = [ProtectedRow(r, target="poison", chat_id="poison") for r in rows]
        for method in METHODS:
            with self.subTest(method=method):
                actual = v6_meta.predict(method, train, train_groups, train_scores, protected, groups, scores)
                self.assertEqual(actual, expected)
                order = [3, 2, 0, 1]
                permuted = {name: [values[i] for i in order] for name, values in scores.items()}
                self.assertEqual(v6_meta.predict(method, train, train_groups, train_scores,
                                                [protected[i] for i in order],
                                                [groups[i] for i in order], permuted),
                                 [expected[i] for i in order])

    def test_missing_gold_duplicates_and_constant_labels(self):
        train = [row(0, "За 1200 рублей", "не найдено"),
                 row(1, "За 1200 рублей", "не найдено"), row(2, "Привет")]
        groups = v4._prepare(train)
        pred = [row("p", "За 3400 рублей"), row("e", "Привет")]
        pred_groups = v4._prepare(pred)
        for method in METHODS:
            with self.subTest(method=method):
                result = v6_meta.predict(method, train, groups, score_groups(groups, [False] * 3),
                                         pred, pred_groups, score_groups(pred_groups, [False, False]))
                self.assertEqual(result, ["NONE", "NONE"])
                self.assertEqual(v6_meta.predict(method, train, groups, score_groups(groups, [False] * 3),
                                                 [], [], score_groups([], [])), [])

    def test_bad_score_alignment_and_nonfinite_rejected(self):
        train = [row(0, "За 1200 рублей", "1200 рублей")]
        groups = v4._prepare(train)
        good = score_groups(groups, [True])
        for method in METHODS:
            for bad_group in ([], [float("nan")] * len(groups[0]), [float("inf")] * len(groups[0])):
                scores = {name: [list(g) for g in values] for name, values in good.items()}
                scores["logistic"] = [bad_group]
                with self.subTest(method=method, bad=bad_group), self.assertRaises(ValueError):
                    v6_meta.predict(method, train, groups, good, train, groups, scores)


class AssemblyTests(unittest.TestCase):
    def test_hybrid_evaluate_and_predict_route_services_to_frozen_v5(self):
        verticals = ("Services", "Goods", "Realty", "Transport")
        train = []
        for i in range(24):
            item = row(i, f"За {1000 + i * 100} рублей")
            item["vertical"] = verticals[i % len(verticals)]
            train.append(item)
        # A nonempty high-score group forces V5 to choose its exact span, while
        # an all-negative training set makes the real gate choose NONE.
        def base_fit(_train, held, _train_groups, held_groups):
            return {name: [[0.9] * len(group) for group in held_groups] for name in BASES}

        held = []
        for i, vertical in enumerate(verticals):
            item = row("held-" + str(i), f"За {8100 + i * 100} рублей")
            item["vertical"] = vertical
            held.append(item)
        for vertical in ("Services", "Goods"):
            item = row("empty-" + vertical, "Здравствуйте")
            item["vertical"] = vertical
            held.append(item)

        train_groups = v4._prepare(train)
        held_groups = v4._prepare(held)
        self.assertTrue(all(train_groups))
        self.assertTrue(all(held_groups[:4]))
        self.assertEqual(held_groups[4:], [[], []])
        protected = [ProtectedRow(item, target="poison", chat_id="poison") for item in held]
        with tempfile.TemporaryDirectory() as cache, \
             patch.object(v6_base, "_environment", return_value={"synthetic": True}), \
             patch.object(v6_base, "fit_predict", side_effect=base_fit):
            cache_path = Path(cache)
            result = v6.evaluate(train, cache_dir=cache_path)
            self.assertEqual(result["gate"], ["NONE"] * len(train))
            self.assertEqual(result["v5"], [group[0].text for group in train_groups])
            self.assertEqual(result["hybrid"], [group[0].text if item["vertical"] == "Services" else "NONE"
                                                for item, group in zip(train, train_groups)])
            gate = v6.predict(train, protected, "gate", cache_dir=cache_path)
            hybrid = v6.predict(train, protected, "hybrid", cache_dir=cache_path)
            expected = [group[0].text if item["vertical"] == "Services" and group else "NONE"
                        for item, group in zip(held, held_groups)]
            self.assertEqual(gate, ["NONE"] * len(held))
            self.assertNotEqual(hybrid[0], gate[0])
            self.assertEqual(hybrid, expected)
            order = [5, 2, 0, 4, 3, 1]
            self.assertEqual(v6.predict(train, [protected[i] for i in order], "hybrid", cache_dir=cache_path),
                             [expected[i] for i in order])

    def test_outer_inner_score_assignment_with_row_sentinels(self):
        rows = [row(i, f"За {1000 + i * 100} рублей",
                    f"{1000 + i * 100} рублей" if i % 2 else "NONE") for i in range(25)]
        folds = solution.fold_ids(rows)
        by_payload = {r["payload"]: i for i, r in enumerate(rows)}
        original_predict = v6_meta.predict
        seen = []

        def verify(method, train_rows, train_groups, train_scores, held_rows, held_groups, held_scores):
            held_indices = [by_payload[r["payload"]] for r in held_rows]
            outer_folds = {folds[i] for i in held_indices}
            self.assertEqual(len(outer_folds), 1)
            outer = outer_folds.pop()
            train_indices = [i for i, fold in enumerate(folds) if fold != outer]
            self.assertEqual([by_payload[r["payload"]] for r in train_rows], train_indices)
            self.assertEqual(held_indices, [i for i, fold in enumerate(folds) if fold == outer])
            self.assertTrue(all("target" not in r and "chat_id" not in r for r in held_rows))

            def expected(index, excluded, model_index):
                source = [r for i, r in enumerate(rows) if folds[i] not in excluded]
                base = (sum(sum(map(ord, r["payload"])) for r in source) % 79 + 10) / 100
                return base + model_index / 1000 + (sum(map(ord, rows[index]["payload"])) % 10) / 10000

            for name_index, name in enumerate(BASES):
                for position, index in enumerate(train_indices):
                    self.assertEqual(len(train_scores[name][position]), len(train_groups[position]))
                    for actual in train_scores[name][position]:
                        self.assertAlmostEqual(actual, expected(index, {outer, folds[index]}, name_index))
                for position, index in enumerate(held_indices):
                    self.assertEqual(len(held_scores[name][position]), len(held_groups[position]))
                    for actual in held_scores[name][position]:
                        self.assertAlmostEqual(actual, expected(index, {outer}, name_index))
            seen.append((outer, method))
            return original_predict(method, train_rows, train_groups, train_scores,
                                    held_rows, held_groups, held_scores)

        calls = []
        with tempfile.TemporaryDirectory() as cache, \
             patch.object(v6_base, "_environment", return_value={"synthetic": True}), \
             patch.object(v6_base, "fit_predict", side_effect=fake_base(calls)), \
             patch.object(v6_meta, "predict", side_effect=verify):
            v6.evaluate(rows, cache_dir=Path(cache))
        self.assertCountEqual(seen, [(fold, method) for fold in set(folds) for method in METHODS])

    def test_frozen_v5_and_ablation_use_original_weights_renormalized(self):
        rows = [row(i, f"За {1000 + i * 100} рублей") for i in range(15)]
        groups = v4._prepare(rows)
        self.assertTrue(all(groups))
        components = {"logistic": 0.96, "boost": 0.96, "focus": 0.0, "neural": 0.4}

        def base_fit(_train, held, _train_groups, held_groups):
            return {name: [[components[name]] * len(group) for group in held_groups]
                    for name in BASES}

        # V3=(L+B)/2, V4=(V3+F)/2, V5=(V4+N)/2.
        weights = {"logistic": 0.125, "boost": 0.125, "focus": 0.25, "neural": 0.5}
        expected = {}
        for excluded in (None, *BASES):
            total = sum(weight for name, weight in weights.items() if name != excluded)
            probability = sum(weight * components[name] for name, weight in weights.items()
                              if name != excluded) / total
            key = "v5" if excluded is None else "ablate_" + excluded
            expected[key] = [group[0].text if probability > 0.45 else "NONE" for group in groups]
        with tempfile.TemporaryDirectory() as cache, \
             patch.object(v6_base, "_environment", return_value={"synthetic": True}), \
             patch.object(v6_base, "fit_predict", side_effect=base_fit):
            result = v6.evaluate(rows, cache_dir=Path(cache))
        for key in expected:
            with self.subTest(model=key):
                self.assertEqual(result[key], expected[key])

    def test_evaluate_fits_only_singleton_and_pair_exclusions(self):
        rows = [row(i, f"За {1000 + i * 100} рублей",
                    f"{1000 + i * 100} рублей" if i % 2 else "NONE") for i in range(30)]
        folds = solution.fold_ids(rows)
        self.assertGreaterEqual(len(set(folds)), 3)
        calls = []
        with tempfile.TemporaryDirectory() as cache, \
             patch.object(v6_base, "_environment", return_value={"synthetic": True}), \
             patch.object(v6_base, "fit_predict", side_effect=fake_base(calls)):
            result = v6.evaluate(rows, cache_dir=Path(cache))
        self.assertTrue(set(METHODS).issubset(result))
        for method in METHODS:
            self.assertEqual(len(result[method]), len(rows))
            self.assertTrue(all(isinstance(x, str) for x in result[method]))
        exclusions = Counter()
        all_folds = set(folds)
        lookup = {r["payload"]: i for i, r in enumerate(rows)}
        for train, held in calls:
            train_folds = {folds[lookup[payload]] for payload in train}
            held_folds = {folds[lookup[payload]] for payload in held}
            excluded = all_folds - train_folds
            self.assertTrue(held_folds <= excluded)
            self.assertIn(len(excluded), (1, 2))
            exclusions[frozenset(excluded)] += 1
        for outer in all_folds:
            self.assertIn(frozenset([outer]), exclusions)
            for inner in all_folds - {outer}:
                self.assertIn(frozenset([outer, inner]), exclusions)

    def test_predict_methods_preserve_order_and_empty(self):
        train = [row(i, f"За {1000 + i * 100} рублей", "NONE") for i in range(20)]
        rows = [row("a", "За 2200 рублей"), row("empty", "Привет")]
        calls = []
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(v6_base, "_environment", return_value={"synthetic": True}), \
             patch.object(v6_base, "fit_predict", side_effect=fake_base(calls)):
            cache = Path(directory)
            for method in METHODS:
                with self.subTest(method=method):
                    result = v6.predict(train, rows, method, cache_dir=cache)
                    self.assertEqual(len(result), len(rows))
                    self.assertEqual(result[1], "NONE")
                    self.assertTrue(all(isinstance(x, str) for x in result))
                    self.assertEqual(v6.predict(train, list(reversed(rows)), method, cache_dir=cache),
                                     list(reversed(result)))


if __name__ == "__main__":
    unittest.main()
