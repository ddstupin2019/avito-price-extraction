"""Synthetic, offline V91 contract tests against the V5 feature baseline."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from approaches.v5 import neural
from approaches.common import solution
from approaches.v4 import v4
from approaches.v5 import v5
from approaches.v1.prices import Candidate

METHODS = ("wide", "three", "long", "marked", "priority")


class Tokenizer:
    cls_token_id, sep_token_id, mask_token_id = 101, 102, 103

    def encode(self, text, add_special_tokens=False, truncation=False):
        return [ord(char) + 200 for char in text]


class FakeTorch:
    long = "long"
    float32 = "float32"

    @staticmethod
    def tensor(values, dtype, device):
        return values


def sample(messages, index):
    text = messages[index]["text"]
    start = text.index("1234")
    candidate = Candidate("1234", index, start, start + 4, 1234, 1.0)
    return {"payload": json.dumps(messages, ensure_ascii=False), "vertical": "Goods"}, candidate


def contains(ids, text):
    part = Tokenizer().encode(text)
    return any(ids[i:i + len(part)] == part for i in range(len(ids) - len(part) + 1))


class BatchContract(unittest.TestCase):
    def test_padding_above_160_preserves_all_tensor_widths(self):
        prepared = [([9] * 161, 150, 155, 159, [0.25]),
                    ([7] * 169, 160, 162, 166, [0.5])]
        ids, attention, segments, spans, metadata = neural._batch(FakeTorch, prepared, [0, 1])
        for tensor in (ids, attention, segments, spans):
            self.assertEqual([len(row) for row in tensor], [176, 176])
        self.assertEqual(ids[0][160:], [9] + [0] * 15)
        self.assertEqual(attention[1], [1] * 169 + [0] * 7)
        self.assertEqual(spans[0][155:159], [1] * 4)
        self.assertEqual(metadata, [[0.25], [0.5]])

    def test_padding_at_384(self):
        item = ([9] * 384, 380, 381, 383, [])
        batch = neural._batch(FakeTorch, [item], [0])
        self.assertEqual([len(tensor[0]) for tensor in batch[:4]], [384] * 4)


class ContextContract(unittest.TestCase):
    def test_methods_are_frozen(self):
        from approaches.v91 import v91_context

        self.assertEqual(v91_context.METHODS, METHODS)

    def test_metadata_order_and_protected_span_for_every_method(self):
        from approaches.v91 import v91_context

        row, first = sample([{"side": False, "text": "за 1234 рублей и 1234"}], 0)
        second = Candidate("1234", 0, 17, 21, 1234, 0.3)
        groups = [[second, first], []]
        rows = [row, {"payload": "[]", "vertical": "Goods"}]
        baseline = neural._prepare(rows, groups, Tokenizer())
        for method in METHODS:
            with self.subTest(method=method):
                result = v91_context.prepare(rows, groups, Tokenizer(), method=method)
                self.assertEqual(len(result), 2)
                self.assertEqual([item[4] for item in result], [item[4] for item in baseline])
                for ids, _, start, end, _ in result:
                    self.assertEqual(ids[start:end], Tokenizer().encode("1234"))
                    self.assertEqual(ids[start - 1], Tokenizer.mask_token_id)
                    self.assertEqual(ids[end], Tokenizer.mask_token_id)
                    self.assertLessEqual(len(ids), 160 if method in ("wide", "three") else 384)

    def test_only_payload_and_vertical_are_features(self):
        from approaches.v91 import v91_context

        row, candidate = sample([{"side": False, "text": "за 1234 рублей"}], 0)
        other = dict(row, chat_id="secret", target="different")
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(v91_context.prepare([row], [[candidate]], Tokenizer(), method=method),
                                 v91_context.prepare([other], [[candidate]], Tokenizer(), method=method))

    def test_neighborhood_limits_and_roles(self):
        from approaches.v91 import v91_context

        messages = [{"side": bool(i % 2), "text": chr(65 + i) * 5} for i in range(9)]
        messages[4]["text"] = "1234"
        row, candidate = sample(messages, 4)
        def ids(method):
            return v91_context.prepare([row], [[candidate]], Tokenizer(), method=method)[0][0]

        wide, three, long = ids("wide"), ids("three"), ids("long")
        self.assertTrue(contains(wide, "DDDDD") and contains(wide, "FFFFF"))
        self.assertFalse(contains(wide, "CCCCC"))
        self.assertTrue(contains(three, "BBBBB") and contains(three, "HHHHH"))
        self.assertFalse(contains(three, "AAAAA"))
        self.assertTrue(contains(long, "AAAAA") and contains(long, "IIIII"))
        self.assertTrue(contains(long, "продавец") and contains(long, "покупатель"))


class EvaluationContract(unittest.TestCase):
    def test_grouped_oof_blend_and_label_isolation(self):
        from approaches.v91 import v91
        from approaches.v91 import v91_context

        rows = []
        for i in range(10):
            text = f"За {1000 + i} рублей, товар {i}"
            rows.append({"chat_id": str(i // 2), "vertical": "Goods", "target": "NONE",
                         "payload": json.dumps([{"side": False, "text": text}],
                                               ensure_ascii=False)})
        folds = solution.fold_ids(rows)
        self.assertEqual(len(set(folds)), 5)
        calls = []

        def probabilities(train, held, train_groups, groups, *, method=None):
            self.assertTrue(all("chat_id" not in row for row in train + held))
            self.assertTrue(all("target" not in row for row in held))
            self.assertTrue(all("target" in row for row in train))
            self.assertEqual(len(train), len(train_groups))
            self.assertEqual(len(held), len(groups))
            calls.append((method, {row["payload"] for row in train},
                          {row["payload"] for row in held}))
            return [[0.8] * len(group) for group in groups]

        def comparator(train, held, train_groups, groups):
            return {}, [[0.2] * len(group) for group in groups]

        with patch.object(v4, "_fit_fold", side_effect=comparator), \
             patch.object(v91_context, "fit_predict", side_effect=probabilities):
            result = v91.evaluate(rows, methods=METHODS, cache_dir=None)
        self.assertEqual(set(result), set(METHODS))
        groups = v5._prepare(rows)
        expected = v5._predictions(rows, groups, [[0.5] * len(group) for group in groups])
        for method in METHODS:
            self.assertEqual(result[method]["predictions"], expected)
            self.assertEqual(result[method]["fold_ids"], folds)
            self.assertEqual(result[method]["aggregate"], solution.evaluate(rows, expected))
            method_calls = [call for call in calls if call[0] == method]
            self.assertEqual(len(method_calls), 5)
            self.assertEqual({frozenset(call[2]) for call in method_calls},
                             {frozenset(rows[i]["payload"] for i in range(len(rows))
                                        if folds[i] == fold) for fold in set(folds)})
            self.assertTrue(all(not (train & held) for _, train, held in method_calls))


class AddedContextContract(unittest.TestCase):
    def test_wide_allocates_more_neighbor_content_than_v5(self):
        from approaches.v91 import v91_context

        messages = [{"side": True, "text": "A" * 80},
                    {"side": False, "text": "1234"},
                    {"side": False, "text": "B" * 80}]
        row, candidate = sample(messages, 1)
        baseline = neural._prepare([row], [[candidate]], Tokenizer())[0][0]
        wide = v91_context.prepare([row], [[candidate]], Tokenizer(), method="wide")[0][0]
        neighbor_ids = {ord("A") + 200, ord("B") + 200}
        self.assertGreater(sum(token in neighbor_ids for token in wide),
                           sum(token in neighbor_ids for token in baseline))
        self.assertLessEqual(len(wide), 160)

    def test_priority_retains_distant_price_cue_when_budget_overflows(self):
        from approaches.v91 import v91_context

        messages = [{"side": True, "text": "цена 8888 рублей"}]
        messages += [{"side": bool(i % 2), "text": "x" * 100} for i in range(8)]
        messages.append({"side": False, "text": "1234"})
        row, candidate = sample(messages, 9)
        ids = v91_context.prepare([row], [[candidate]], Tokenizer(), method="priority")[0][0]
        self.assertTrue(contains(ids, "8888"))
        self.assertLess(sum(token == ord("x") + 200 for token in ids), 800)
        self.assertLessEqual(len(ids), 384)


class AddedEvaluationContract(unittest.TestCase):
    def test_v5_strict_threshold_and_tie_selection(self):
        from approaches.v91 import v91
        from approaches.v91 import v91_context

        rows = []
        for i in range(10):
            vertical = "Transport" if i % 2 == 0 else "Goods"
            text = f"За 1200 рублей или 3400 рублей номер {i}"
            rows.append({"chat_id": str(i), "vertical": vertical, "target": "NONE",
                         "payload": json.dumps([{"side": False, "text": text}],
                                               ensure_ascii=False)})
        groups = v5._prepare(rows)
        probabilities = [[0.5 if row["vertical"] == "Transport" else 0.8] * len(group)
                         for row, group in zip(rows, groups)]
        expected = v5._predictions(rows, groups, probabilities)
        self.assertTrue(all(expected[i] == "NONE" for i in range(0, 10, 2)))
        self.assertTrue(all(expected[i] != "NONE" and len(groups[i]) > 1
                            for i in range(1, 10, 2)))

        def fake(train, held, train_groups, held_groups, **kwargs):
            return [[0.5 if row["vertical"] == "Transport" else 0.8] * len(group)
                    for row, group in zip(held, held_groups)]

        def base(train, held, train_groups, held_groups):
            return {}, fake(train, held, train_groups, held_groups)

        with patch.object(v4, "_fit_fold", side_effect=base), \
             patch.object(v91_context, "fit_predict", side_effect=fake):
            result = v91.evaluate(rows, methods=("wide",), cache_dir=None)
        self.assertEqual(result["wide"]["predictions"], expected)

    def test_v5_boundary_just_above_threshold(self):
        """The float immediately above 0.5 must not be rounded to the threshold."""
        from approaches.v91 import v91
        from approaches.v91 import v91_context

        rows = [{"chat_id": str(i), "vertical": "Transport", "target": "NONE",
                 "payload": json.dumps([{"side": False, "text": f"За 1200 рублей {i}"}],
                                       ensure_ascii=False)} for i in range(5)]
        value = math.nextafter(0.5, 1.0)
        groups = v5._prepare(rows)
        expected = v5._predictions(rows, groups, [[value] * len(group) for group in groups])
        self.assertTrue(all(prediction != "NONE" for prediction in expected))

        def fake(train, held, train_groups, held_groups, **kwargs):
            return [[value] * len(group) for group in held_groups]

        def base(train, held, train_groups, held_groups):
            return {}, fake(train, held, train_groups, held_groups)

        with patch.object(v4, "_fit_fold", side_effect=base), \
             patch.object(v91_context, "fit_predict", side_effect=fake):
            result = v91.evaluate(rows, methods=("wide",), cache_dir=None)
        self.assertEqual(result["wide"]["predictions"], expected)


class ExtendedContextContract(unittest.TestCase):
    def test_marked_distinguishes_separate_grouped_and_decimal_numbers(self):
        from approaches.v91 import v91_context

        examples = (("10 20", "<num>10</num> <num>20</num>"),
                    ("1 200 000,50", "<num>1 200 000,50</num>"),
                    ("1.200.000", "<num>1.200.000</num>"),
                    ("1,200,000", "<num>1,200,000</num>"),
                    ("12.5", "<num>12.5</num>"))
        for source, expected in examples:
            with self.subTest(source=source):
                row, candidate = sample(
                    [{"side": False, "text": f"1234; пример {source}"}], 0)
                ids = v91_context.prepare([row], [[candidate]], Tokenizer(), method="marked")[0][0]
                self.assertTrue(contains(ids, expected))

    def test_wide_equals_v5_on_short_untruncated_input(self):
        from approaches.v91 import v91_context

        row, candidate = sample([{"side": False, "text": "за 1234 рублей"}], 0)
        self.assertEqual(v91_context.prepare([row], [[candidate]], Tokenizer(), method="wide"),
                         neural._prepare([row], [[candidate]], Tokenizer()))

    def test_marked_other_numbers_in_both_roles_and_target_turn(self):
        from approaches.v91 import v91_context

        messages = [{"side": True, "text": "цена 8765"},
                    {"side": False, "text": "раньше 4321, сейчас 1234, потом 7654"},
                    {"side": False, "text": "мой бюджет 2468"}]
        row, candidate = sample(messages, 1)
        ids, _, start, end, _ = v91_context.prepare(
            [row], [[candidate]], Tokenizer(), method="marked")[0]
        for number in ("8765", "4321", "7654", "2468"):
            with self.subTest(number=number):
                self.assertTrue(contains(ids, f"<num>{number}</num>"))
        self.assertEqual(ids[start:end], Tokenizer().encode("1234"))
        self.assertEqual(ids[start - 1], Tokenizer.mask_token_id)
        self.assertEqual(ids[end], Tokenizer.mask_token_id)
        self.assertFalse(contains(ids, "<num>1234</num>"))

    def test_marked_crop_never_emits_partial_number_marker(self):
        from approaches.v91 import v91_context

        messages = [{"side": True, "text": ("x" * 170) + "88888888" + ("x" * 170)},
                    {"side": False, "text": "1234"},
                    {"side": False, "text": ("y" * 170) + "66666666" + ("y" * 170)}]
        row, candidate = sample(messages, 1)
        ids = v91_context.prepare([row], [[candidate]], Tokenizer(), method="marked")[0][0]
        text = "".join(chr(token - 200) if token >= 200 else " " for token in ids)
        for number in ("88888888", "66666666"):
            with self.subTest(number=number):
                self.assertEqual(text.count(number[0]), 8 if f"<num>{number}</num>" in text else 0)
        self.assertEqual(text.count("<num>"), text.count("</num>"))

    def test_priority_long_cost_message_consumes_budget_before_filler(self):
        from approaches.v91 import v91_context

        messages = [{"side": True, "text": "цена 8888 " * 100},
                    {"side": False, "text": "q" * 500},
                    {"side": False, "text": "1234"}]
        row, candidate = sample(messages, 2)
        ids = v91_context.prepare([row], [[candidate]], Tokenizer(), method="priority")[0][0]
        self.assertTrue(contains(ids, "цена 8888"))
        self.assertGreater(sum(token == ord("8") + 200 for token in ids), 40)
        self.assertEqual(ids.count(ord("q") + 200), 0)
        self.assertLessEqual(len(ids), 384)

    def test_neighbor_labels_match_v5_without_numeric_offset(self):
        from approaches.v91 import v91_context

        messages = [{"side": True, "text": "hello"},
                    {"side": False, "text": "1234"},
                    {"side": False, "text": "goodbye"}]
        row, candidate = sample(messages, 1)
        for method in ("wide", "three", "long", "marked", "priority"):
            with self.subTest(method=method):
                ids = v91_context.prepare([row], [[candidate]], Tokenizer(), method=method)[0][0]
                self.assertTrue(contains(ids, "до продавец:"))
                self.assertTrue(contains(ids, "после покупатель:"))


class PreparationHookContract(unittest.TestCase):
    def test_fit_predict_calls_custom_prepare_for_train_and_held_before_model(self):
        class Sentinel(Exception):
            pass

        class Cuda:
            @staticmethod
            def empty_cache():
                pass

            @staticmethod
            def reset_peak_memory_stats():
                pass

        class Torch:
            cuda = Cuda()

        messages = [{"side": False, "text": "1234 и 5678"}]
        row, candidate = sample(messages, 0)
        other = Candidate("5678", 0, 7, 11, 5678, 1.0)
        train = [dict(row, target="1234")]
        held = [row]
        train_groups = [[candidate, other]]
        held_groups = [[candidate]]
        tokenizer = Tokenizer()
        calls = []

        def prepare(rows, groups, passed_tokenizer):
            calls.append((rows, groups, passed_tokenizer))
            return [([], 0, 0, 0, [])]

        with patch.object(neural, "_runtime", return_value=Torch()), \
             patch.object(neural, "_load_base", return_value=(tokenizer, object(), {})), \
             patch.object(neural, "_model", side_effect=Sentinel), \
             self.assertRaises(Sentinel):
            neural._fit_predict(train, held, train_groups, held_groups, prepare_fn=prepare)
        self.assertEqual(calls, [(train, train_groups, tokenizer), (held, held_groups, tokenizer)])


class CacheContract(unittest.TestCase):
    def test_cache_only_miss_hit_and_changed_input_miss_without_refit(self):
        from approaches.v9 import v9
        from approaches.v91 import v91
        from approaches.v91 import v91_context

        rows = [{"chat_id": str(i), "vertical": "Goods", "target": "NONE",
                 "payload": json.dumps([{"side": False, "text": f"За 1200 рублей {i}"}],
                                       ensure_ascii=False)} for i in range(10)]

        def fake(train, held, train_groups, held_groups, **kwargs):
            return [[0.8] * len(group) for group in held_groups]

        def base(train, held, train_groups, held_groups):
            return {}, [[0.2] * len(group) for group in held_groups]

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(v9, "_environment_fingerprint", return_value={}), \
             patch.object(v4, "_fit_fold", side_effect=base) as old, \
             patch.object(v91_context, "fit_predict", side_effect=fake) as new:
            cache = Path(directory)
            with self.assertRaises(RuntimeError):
                v91.evaluate(rows, methods=("wide",), cache_dir=cache, cache_only=True)
            old.assert_not_called()
            new.assert_not_called()
            expected = v91.evaluate(rows, methods=("wide",), cache_dir=cache)
            self.assertGreater(old.call_count, 0)
            self.assertGreater(new.call_count, 0)
            old.reset_mock(side_effect=True)
            new.reset_mock(side_effect=True)
            old.side_effect = AssertionError("cache hit refit V4")
            new.side_effect = AssertionError("cache hit refit neural model")
            actual = v91.evaluate(rows, methods=("wide",), cache_dir=cache, cache_only=True)
            self.assertEqual(actual, expected)
            changed = [dict(row) for row in rows]
            changed[0]["payload"] = json.dumps(
                [{"side": False, "text": "За 9999 рублей changed"}], ensure_ascii=False)
            with self.assertRaises(RuntimeError):
                v91.evaluate(changed, methods=("wide",), cache_dir=cache, cache_only=True)
            old.assert_not_called()
            new.assert_not_called()


if __name__ == "__main__":
    unittest.main()
