"""Independent synthetic V7 contracts; no assets, data files, network or GPU."""

import json
import inspect
import math
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from approaches.v5 import neural
from approaches.v1 import prices
from approaches.v2 import selector


class Tokenizer:
    cls_token_id, sep_token_id, mask_token_id = 101, 102, 103

    def encode(self, text, add_special_tokens=False, truncation=False):
        return [ord(c) + 200 for c in text]


def messages(*texts):
    return [{"side": False, "text": text} for text in texts]


def candidate(msgs, span, *, index=0, occurrence=0, value=500, reasons=()):
    text = msgs[index]["text"]
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(span, start + 1)
    return prices.Candidate(span, index, start, start + len(span), value, 1.0, reasons)


def row(msgs, *, vertical="Services", target="NONE"):
    return {"payload": json.dumps(msgs, ensure_ascii=False),
            "vertical": vertical, "target": target}


class PreparedFeaturesTests(unittest.TestCase):
    def test_frozen_v5_array_and_v7_changes_only_dead_slots(self):
        msgs = messages("500 руб в час")
        c = candidate(msgs, "500 руб")
        rows, groups = [row(msgs)], [[c]]
        old = neural._prepare(rows, groups, Tokenizer())
        header = [ord(c) + 200 for c in "категория Services; сейчас покупатель:"][:14]
        span = [ord(c) + 200 for c in "500 руб"]
        right = [ord(c) + 200 for c in " в час"]
        ids = [101] + header + [102, 103] + span + [103] + right + [102, 102]
        numeric = [0., 0., 0., 1., math.log1p(500) / math.log1p(1e9),
                   1., .5, 1., 1., .5, math.log(2) / math.log(31),
                   math.log(2) / math.log(11), 0., 0., math.log(2) / math.log(101),
                   0., 7 / 13, math.log(8) / math.log(51), 0., 0., 0., 0., 0., 0., 0.]
        numeric += [0.] * 10
        self.assertEqual(len(old), 1)
        self.assertEqual(old[0][:4], (ids, len(ids) - 1, 17, 24))
        self.assertEqual(len(old[0][4]), len(numeric))
        for actual, expected in zip(old[0][4], numeric):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(neural._prepare(rows, groups, Tokenizer(), v7=False), old)
        new = neural._prepare(rows, groups, Tokenizer(), v7=True)
        self.assertEqual(new[0][:4], old[0][:4])
        before, after = old[0][4], new[0][4]
        corrected = {"negative", "history", "currency", "scale", "unit"}
        for i, (a, b) in enumerate(zip(before, after)):
            reason_index = i - (len(before) - len(neural.REASONS))
            if reason_index < 0 or neural.REASONS[reason_index] not in corrected:
                self.assertEqual(a, b, i)
        self.assertEqual(after[-len(neural.REASONS) + neural.REASONS.index("currency")], 1.)
        self.assertEqual(after[-len(neural.REASONS) + neural.REASONS.index("unit")], 1.)

    def test_each_corrected_slot_reaches_real_array(self):
        cases = [("За 500 рублей не возьму", "500 рублей", "negative"),
                 ("Раньше купил за 500 рублей", "500 рублей", "history"),
                 ("Бюджет 12к", "12к", "scale"),
                 ("Цена 500 ₽/м²", "500 ₽", "unit"),
                 ("Цена $500", "$500", "currency")]
        for text, span, reason in cases:
            with self.subTest(reason=reason):
                msgs = messages(text)
                c = candidate(msgs, span)
                old = neural._prepare([row(msgs)], [[c]], Tokenizer())[0][4]
                new = neural._prepare([row(msgs)], [[c]], Tokenizer(), v7=True)[0][4]
                i = -len(neural.REASONS) + neural.REASONS.index(reason)
                self.assertEqual(old[i], 0.)
                self.assertEqual(new[i], 1.)


class FlagTests(unittest.TestCase):
    def test_currency_scale_and_unit_distinctions(self):
        from approaches.v7 import v7_features
        cases = [("500 рублей", "500 рублей", (1, 0, 0)),
                 ("$500", "$500", (1, 0, 0)),
                 ("12 тыс.", "12 тыс.", (0, 1, 0)),
                 ("12к", "12к", (0, 1, 0)),
                 ("12 т.р.", "12 т.р.", (1, 1, 0)),
                 ("две тысячи рублей", "две тысячи рублей", (1, 1, 0)),
                 ("500 руб в час", "500 руб", (1, 0, 1)),
                 ("500 ₽/м²", "500 ₽", (1, 0, 1)),
                 ("200 за штуку", "200", (0, 0, 1)),
                 ("за 500 рублей куплю", "500 рублей", (1, 0, 0))]
        for text, span, expected in cases:
            with self.subTest(text=text):
                msgs = messages(text)
                c = candidate(msgs, span)
                flags = v7_features.flags(msgs, [c], c, "Services")
                self.assertIsInstance(flags, dict)
                self.assertEqual(tuple(flags[k] for k in ("currency", "scale", "unit")), expected)

    def test_no_spill_from_other_number(self):
        from approaches.v7 import v7_features
        msgs = messages("500 рублей в час, а за 900 куплю")
        first = candidate(msgs, "500 рублей")
        second = candidate(msgs, "900", value=900)
        flags = v7_features.flags(msgs, [first, second], second, "Services")
        self.assertFalse(flags["unit"])
        self.assertFalse(flags["currency"])
        self.assertFalse(flags["scale"])

    def test_rate_boundaries_reach_both_models(self):
        from approaches.v7 import v7_features
        from approaches.v7 import v7_services

        cases = [("500 за материал", "500", False),
                 ("500 в Москве", "500", False),
                 ("500 / час", "500", True),
                 ("Нужно 3 окна, за час — 500 руб", "500 руб", True),
                 ("500 / материал", "500", False),
                 ("500 за метр", "500", True)]
        unit_index = -len(neural.REASONS) + neural.REASONS.index("unit")
        for text, span, expected in cases:
            with self.subTest(text=text):
                msgs = messages(text)
                c = candidate(msgs, span)
                group = [c]
                self.assertEqual(v7_features.flags(msgs, group, c, "Services")["unit"], expected)
                numeric = neural._prepare([row(msgs)], [group], Tokenizer(), v7=True)[0][4]
                self.assertEqual(numeric[unit_index], float(expected))
                features = v7_services._prepare([row(msgs)], [group], True)[0][1][0]
                self.assertEqual(features["v7:services:rate:adjacent"], float(expected))

    def test_competitor_rate_does_not_transfer_to_own_offer(self):
        from approaches.v7 import v7_features
        from approaches.v7 import v7_services

        msgs = messages("Конкурент просит 900 руб в час, мой бюджет 500 руб")
        competitor = candidate(msgs, "900 руб", value=900)
        own = candidate(msgs, "500 руб")
        for group in ([competitor, own], [own, competitor]):
            for c, expected in ((competitor, True), (own, False)):
                with self.subTest(c=c, group=group):
                    self.assertEqual(v7_features.flags(msgs, group, c, "Services")["unit"], expected)
                    prepared = v7_services._prepare([row(msgs)], [group], True)[0][1]
                    index = group.index(c)
                    self.assertEqual(prepared[index]["v7:services:rate:adjacent"], float(expected))
                    numeric = neural._prepare([row(msgs)], [group], Tokenizer(), v7=True)[index][4]
                    self.assertEqual(numeric[-len(neural.REASONS) + neural.REASONS.index("unit")],
                                     float(expected))


class LastMentionTests(unittest.TestCase):
    def test_chronological_overlap_and_permutation(self):
        msgs = messages("За 900 рублей", "А за 500 рублей куплю")
        early = candidate(msgs, "900 рублей", value=900)
        full = candidate(msgs, "500 рублей", index=1)
        number = candidate(msgs, "500", index=1)
        group = [full, number, early]
        self.assertEqual(selector._features(msgs, "Goods", group, early)["last_candidate"], 1.)
        for ordered in (group, list(reversed(group))):
            for c, expected in ((early, 0.), (full, 1.), (number, 1.)):
                with self.subTest(ordered=ordered, c=c):
                    result = selector._features(msgs, "Goods", ordered, c, v7=True)
                    self.assertEqual(result["last_candidate"], expected)
                    self.assertEqual(result["Goods:last_candidate"], expected)
        self.assertEqual(selector._features(msgs, "Goods", group, early, v7=False),
                         selector._features(msgs, "Goods", group, early))

    def test_same_message_not_value_or_list_order(self):
        msgs = messages("900 рублей, потом 500 рублей")
        a = candidate(msgs, "900 рублей", value=900)
        b = candidate(msgs, "500 рублей")
        for group in ([b, a], [a, b]):
            self.assertEqual(selector._features(msgs, "Goods", group, b, v7=True)["last_candidate"], 1.)
            self.assertEqual(selector._features(msgs, "Goods", group, a, v7=True)["last_candidate"], 0.)


class WeightTests(unittest.TestCase):
    def test_flat_positive_and_hard_alignment(self):
        from approaches.v7 import v7_services
        msgs = messages("Предлагаю 500 рублей или 700 рублей")
        positive = candidate(msgs, "500 рублей", reasons=("offer",))
        competitor = candidate(msgs, "700 рублей", value=700, reasons=("offer",))
        group = [positive, competitor, positive]
        rows = [row(msgs, target="500 рублей"), row(msgs),
                row(msgs, target="not present"), row(msgs, vertical="Goods", target="500 рублей"),
                row(messages("Привет"))]
        groups = [group, group, group, group, []]
        positive_expected = [1.5, 1., 1.5] + [1.] * 9
        hard_expected = [1.5] * 6 + [1.] * 6
        for mode, expected in (("positive", positive_expected), ("hard", hard_expected)):
            with self.subTest(mode=mode):
                actual = v7_services.weights(rows, groups, mode)
                self.assertEqual(list(actual), expected)
                self.assertTrue(all(isinstance(x, float) for x in actual))

    def test_reject_invalid_mode_and_row_alignment(self):
        from approaches.v7 import v7_services
        with self.assertRaises((ValueError, TypeError)):
            v7_services.weights([], [], "unknown")
        with self.assertRaises((ValueError, TypeError)):
            v7_services.weights([row(messages("Привет"))], [], "hard")

    def test_hard_does_not_promote_unrelated_number(self):
        from approaches.v7 import v7_services
        msgs = messages("Вес 200 кг")
        c = candidate(msgs, "200", value=200)
        for mode in ("positive", "hard"):
            self.assertEqual(list(v7_services.weights([row(msgs)], [[c]], mode)), [1.])

    def test_spoken_price_hard_negative_and_unreachable_gold(self):
        from approaches.v7 import v7_services

        msgs = messages("Предлагаю две тысячи рублей, либо 500 рублей")
        spoken = candidate(msgs, "две тысячи рублей", value=2000)
        gold = candidate(msgs, "500 рублей")
        group = [spoken, gold]
        examples = [row(msgs, target="NONE"), row(msgs, target="500 рублей"),
                    row(msgs, target="недоступная сумма")]
        self.assertEqual(v7_services.weights(examples, [group] * 3, "hard"),
                         [1.5, 1.5, 1.5, 1.5, 1., 1.])
        self.assertEqual(v7_services.weights(examples, [group] * 3, "positive"),
                         [1., 1., 1., 1.5, 1., 1.])


class NeuralWeightsTests(unittest.TestCase):
    def test_weighted_bce_cpu_shuffled_subset_and_gradient(self):
        import torch
        logits = torch.tensor([-1.0, 0.3, 1.2, -0.5], dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([1., 0., 1., 0.], dtype=torch.float64)
        weights = torch.tensor([1., 7., 2., 4.], dtype=torch.float64)
        indexes = [3, 0, 2]
        loss = neural._weighted_bce(torch, logits[indexes], labels[indexes], weights[indexes])
        expected = sum(float(weights[i]) * (math.log1p(math.exp(float(logits[i])))
                       - float(labels[i]) * float(logits[i])) for i in indexes) / 7.
        self.assertAlmostEqual(float(loss), expected, places=12)
        loss.backward()
        for i in range(4):
            expected_grad = (float(weights[i]) * (1 / (1 + math.exp(-float(logits[i])))
                             - float(labels[i])) / 7.) if i in indexes else 0.
            self.assertAlmostEqual(float(logits.grad[i]), expected_grad, places=12)

    def test_valid_weights_and_constant_paths_never_start_gpu(self):
        msgs = messages("500 рублей")
        c = candidate(msgs, "500 рублей")
        train, groups = [row(msgs, target="500 рублей"), row(msgs, target="500 рублей")], [[c], [c]]
        with patch.object(neural, "_runtime", side_effect=AssertionError("GPU forbidden")):
            self.assertEqual(neural.fit_predict(train, [row(msgs)], groups, [[c]],
                                                v7=True, sample_weights=[1., 1.5]), [[1.]])
            self.assertEqual(neural.fit_predict([], [row(msgs)], [], [[c]],
                                                v7=True, sample_weights=[]), [[0.]])
            self.assertEqual(neural.fit_predict(train, [], groups, [],
                                                sample_weights=[1., 1.5]), [])

    def test_bad_weights_rejected_even_without_predictions_or_one_class(self):
        self.assertIn("sample_weights", inspect.signature(neural.fit_predict).parameters)
        self.assertIn("v7", inspect.signature(neural.fit_predict).parameters)
        msgs = messages("500 рублей")
        c = candidate(msgs, "500 рублей")
        train, groups = [row(msgs, target="500 рублей")], [[c]]
        invalid = [[], [1., 1.], [0.], [-1.], [float("nan")], [float("inf")],
                   [float("-inf")], [[1.]], ["bad"]]
        with patch.object(neural, "_runtime", side_effect=AssertionError("GPU forbidden")):
            for weights in invalid:
                for held_rows, held_groups in (([row(msgs)], [[c]]), ([], [])):
                    with self.subTest(weights=weights, empty=not held_rows):
                        with self.assertRaises((ValueError, TypeError)):
                            neural.fit_predict(train, held_rows, groups, held_groups,
                                               v7=True, sample_weights=weights)


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        from approaches.v7 import v7
        self.v7 = v7
        self.rows = [row(messages("за 500 рублей куплю"), vertical=vertical, target="secret")
                     for vertical in ("Goods", "Services", "Transport")]
        self.train = [row(messages("за 500 рублей куплю"), vertical=vertical, target="500 рублей")
                      for vertical in ("Goods", "Services")]
        self.groups = [[candidate(messages("за 500 рублей куплю"), "500 рублей")] for _ in self.rows]
        self.train_groups = self.groups[:2]
        self.fixed = {name: [[value] for _ in self.rows] for name, value in
                      (("logistic", .2), ("boost", .3), ("focus", .4), ("neural", .5))}
        self.context = {name: [list(g) for g in groups] for name, groups in self.fixed.items()}
        self.context["logistic"] = [[.9] for _ in self.rows]

    def test_variants_keep_non_services_fixed_and_specialists_only_see_services(self):
        baseline = self.v7._blend(self.fixed, self.groups)
        for method in ("context", "specialist", "positive", "hard"):
            def fake(train, held, train_groups, held_groups, **kwargs):
                self.assertEqual([r["vertical"] for r in held], ["Services"])
                self.assertEqual(len(train), 1 if method == "specialist" else 2)
                return [[.8] for _ in held_groups]
            with self.subTest(method=method), patch.object(self.v7, "_neural_fit", side_effect=fake):
                result = self.v7._services_variant(method, self.train, self.rows,
                            self.train_groups, self.groups, self.fixed, self.context)
                self.assertEqual(result[0], baseline[0])
                self.assertEqual(result[2], baseline[2])
                self.assertNotEqual(result[1], baseline[1])

    def test_cached_specialist_alignment_without_files(self):
        def fake_cache(root, fingerprint, fold, component, train, held, train_groups, held_groups, fit):
            return self.v7._checked(fit(), held, held_groups, component)
        with patch.object(self.v7, "_cache_component", side_effect=fake_cache), \
             patch.object(self.v7, "_neural_fit", return_value=[[.8]]):
            result = self.v7._services_variant("positive", self.train, self.rows,
                        self.train_groups, self.groups, self.fixed, self.context,
                        cache_root=object(), fingerprint="synthetic")
        self.assertEqual(len(result), len(self.rows))

    def test_exact_service_blends_and_flat_weights_through_fit(self):
        rows = [self.rows[1], self.rows[0], self.rows[1], self.rows[2]]
        groups = [self.groups[1], self.groups[0], [], self.groups[2]]
        fixed = {name: [list(values[1]), list(values[0]), [], list(values[2])]
                 for name, values in self.fixed.items()}
        context = {name: [list(g) for g in values] for name, values in fixed.items()}
        context["logistic"] = [[.9], [.9], [], [.9]]
        baseline = self.v7._blend(fixed, groups)
        for method in ("context", "specialist", "positive", "hard"):
            calls = []

            def fit(training, prediction, training_groups, prediction_groups, **kwargs):
                calls.append((training, prediction, training_groups, prediction_groups, kwargs))
                return [[.8], []]

            with self.subTest(method=method), patch.object(self.v7, "_neural_fit", side_effect=fit):
                out = self.v7._services_variant(method, self.train, rows, self.train_groups,
                                                groups, fixed, context)
                self.assertEqual([out[1], out[3]], [baseline[1], baseline[3]])
                self.assertEqual(out[2], [])
                neural_score = {"context": .5, "specialist": .65,
                                "positive": .8, "hard": .8}[method]
                self.assertAlmostEqual(out[0][0], .125 * .9 + .125 * .3
                                       + .25 * .4 + .5 * neural_score)
                if method == "context":
                    self.assertEqual(calls, [])
                else:
                    self.assertEqual([r["vertical"] for r in calls[0][1]], ["Services", "Services"])
                    self.assertEqual(calls[0][3], [groups[0], []])
                    self.assertIs(calls[0][4]["v7"], True)
                    self.assertEqual(calls[0][4]["sample_weights"],
                                     None if method == "specialist" else [1., 1.5])

    def test_all_predictor_inputs_strip_held_labels_and_ids(self):
        train = [dict(r, chat_id="train") for r in self.train]
        held = [dict(r, chat_id="held") for r in self.rows]
        calls = []

        def check(training, prediction, train_groups, groups):
            self.assertTrue(all(set(r) == {"payload", "vertical", "target"} for r in training))
            self.assertTrue(all(set(r) == {"payload", "vertical"} for r in prediction))
            calls.append(len(prediction))
            return [[.4] * len(g) for g in groups]

        def legacy(training, prediction, train_groups, groups, *_args):
            values = check(training, prediction, train_groups, groups)
            return {"logistic": values, "boost": values}

        def direct_cache(root, fp, fold, name, training, prediction, train_groups, groups, fit):
            return fit()

        with patch.object(self.v7, "_cache_component", side_effect=direct_cache), \
             patch.object(self.v7.v3, "_fit_fold", side_effect=legacy), \
             patch.object(self.v7.focus, "fit_predict", side_effect=check), \
             patch.object(self.v7.neural, "fit_predict", side_effect=lambda *a, **k: check(*a)), \
             patch.object(self.v7.v7_services, "logistic", side_effect=lambda *a, **k: check(*a)):
            basics, fixed, context = self.v7._fit_variants(train, held, self.train_groups,
                                                          self.groups, None, "x", 0)
            self.v7._services_variant("positive", train, held, self.train_groups,
                                      self.groups, fixed, context)
        self.assertGreaterEqual(len(calls), 6)
        self.assertEqual(calls[-1], 1)

    def test_evaluate_five_fold_assembly_without_io_or_gpu(self):
        rows = [dict(row(messages(f"Предлагаю {500 + i} рублей"),
                         vertical="Services" if i % 2 else "Goods",
                         target=f"{500 + i} рублей"), chat_id=str(i)) for i in range(10)]
        folds = [i % 5 for i in range(len(rows))]
        seen = []

        def fake(training, prediction, train_groups, groups, **kwargs):
            self.assertTrue(all(set(r) == {"payload", "vertical", "target"} for r in training))
            self.assertTrue(all(set(r) == {"payload", "vertical"} for r in prediction))
            self.assertTrue({r["payload"] for r in training}.isdisjoint(
                            r["payload"] for r in prediction))
            seen.append((len(training), len(prediction)))
            return [[.7] * len(g) for g in groups]

        def legacy(training, prediction, train_groups, groups, *_args):
            values = fake(training, prediction, train_groups, groups)
            return {"logistic": values, "boost": values}

        def cache(root, fp, fold, name, training, prediction, train_groups, groups, fit):
            return self.v7._checked(fit(), prediction, groups, name)

        with patch.object(self.v7, "_safe_cache_root", return_value=None), \
             patch.object(self.v7, "_source_fingerprint", return_value={"synthetic": True}), \
             patch.object(self.v7.solution, "fold_ids", return_value=folds), \
             patch.object(self.v7, "_cache_component", side_effect=cache), \
             patch.object(self.v7.v3, "_fit_fold", side_effect=legacy), \
             patch.object(self.v7.focus, "fit_predict", side_effect=fake), \
             patch.object(self.v7.neural, "fit_predict", side_effect=fake), \
             patch.object(self.v7.v7_services, "logistic", side_effect=fake), \
             patch("builtins.print"):
            scores = self.v7.evaluate(rows)
        self.assertEqual(set(scores), {"v5", "chronology", "neural", "fixed", "context",
                                       "specialist", "positive", "hard"})
        self.assertGreaterEqual(len(seen), 5 * 9)
        self.assertTrue(all(held <= 2 for _, held in seen))


class RealCacheTests(unittest.TestCase):
    def setUp(self):
        from approaches.v7 import v7
        self.v7 = v7
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(v7, "CACHE", self.root))
        self.stack.enter_context(patch.object(v7, "_source_fingerprint", return_value={"synthetic": 1}))
        self.stack.enter_context(patch("builtins.print"))
        self.calls = []

        def fake(training, prediction, train_groups, groups, **kwargs):
            self.assertTrue(all(set(r) == {"payload", "vertical", "target"} for r in training))
            self.assertTrue(all(set(r) == {"payload", "vertical"} for r in prediction))
            self.calls.append((len(training), len(prediction)))
            # Distinct candidate scores and deterministic row-dependent offset.
            result = []
            for item, group in zip(prediction, groups):
                offset = (sum(map(ord, item["payload"])) % 7) / 1000
                result.append([({1100: .80, 2200: .81, 2300: .66, 3300: .82,
                                 4400: .10}.get(int(c.value), .15) + offset)
                               for c in group])
            return result

        def legacy(training, prediction, train_groups, groups, *_args):
            values = fake(training, prediction, train_groups, groups)
            return {"logistic": values, "boost": values}

        self.stack.enter_context(patch.object(v7.v3, "_fit_fold", side_effect=legacy))
        self.stack.enter_context(patch.object(v7.focus, "fit_predict", side_effect=fake))
        self.stack.enter_context(patch.object(v7.neural, "fit_predict", side_effect=fake))
        self.stack.enter_context(patch.object(v7.v7_services, "logistic", side_effect=fake))

    @staticmethod
    def item(identifier, text, vertical, target):
        return dict(row(messages(text), vertical=vertical, target=target), chat_id=identifier)

    def test_validate_real_cache_scores_invalidation_and_corruption(self):
        train = [self.item("shared", "Предлагаю 9900 рублей", "Goods", "NONE"),
                 self.item("other", "Предлагаю 1100 рублей", "Goods", "NONE")]
        val = [self.item("shared", "Предлагаю 1100 рублей", "Goods", "1100 рублей"),
               self.item("s1", "Предлагаю 3300 рублей", "Services", "3300 рублей"),
               self.item("g1", "Предлагаю 2200 рублей или 2300 рублей", "Goods", "2200 рублей"),
               self.item("r1", "Привет", "Realty", "6500 рублей"),
               self.item("overlap", "Предлагаю 1100 рублей", "Goods", "NONE"),
               self.item("s2", "Предлагаю 4400 рублей", "Services", "4400 рублей")]
        self.assertEqual(self.v7._clean_indices(train, val), [1, 2, 3, 5])
        groups = self.v7.v4._prepare(self.v7._features(val))
        self.assertEqual(len(groups[2]), 2)
        self.assertEqual(groups[3], [])
        expected_full = {"Goods": .8, "Realty": 0., "Transport": 0.,
                         "Services": 2 / 3, "macro": (.8 + 2 / 3) / 4}
        expected_clean = {"Goods": 1., "Realty": 0., "Transport": 0.,
                          "Services": 2 / 3, "macro": (1. + 2 / 3) / 4}
        cold = self.v7.validate(train, val, "hard", cache_dir=self.root)
        self.assertEqual(set(cold), {"v5", "fixed", "hard"})
        for result in cold.values():
            self.assertEqual(result["full"], expected_full)
            self.assertEqual(result["excluding_overlap"], expected_clean)
        initial = len(self.calls)
        self.assertGreater(initial, 0)
        self.assertEqual(self.v7.validate(train, val, "hard", cache_dir=self.root), cold)
        self.assertEqual(len(self.calls), initial)

        altered_train = [dict(x) for x in train]
        altered_train[0]["target"] = "9900 рублей"
        self.v7.validate(altered_train, val, "hard", cache_dir=self.root)
        self.assertGreater(len(self.calls), initial)
        after_train = len(self.calls)
        altered_val = [dict(x) for x in val]
        altered_val[2]["target"] = "2300 рублей"
        self.v7.validate(train, altered_val, "hard", cache_dir=self.root)
        self.assertGreater(len(self.calls), after_train)

        fingerprint = self.v7._fingerprint(train + val,
            self.v7.v4._prepare(self.v7._features(train + val)),
            [0] * len(train) + [1] * len(val), {"synthetic": 1})
        paths = list((self.root / fingerprint).glob("*.json"))
        self.assertTrue(paths)
        cache = paths[0]
        payload = json.loads(cache.read_text(encoding="utf-8"))
        payload["sha256"] = "0" * 64
        cache.write_text(json.dumps(payload), encoding="utf-8")
        before = len(self.calls)
        with self.assertRaises(ValueError):
            self.v7.validate(train, val, "hard", cache_dir=self.root)
        self.assertEqual(len(self.calls), before)

    def test_actual_oof_cache_and_transitive_folds(self):
        rows = [self.item("joined", "Предлагаю 1100 рублей", "Goods", "1100 рублей"),
                self.item("joined", "Предлагаю 2200 рублей", "Services", "NONE"),
                self.item("second", "Предлагаю 2200 рублей", "Services", "NONE")]
        rows += [self.item("unique" + str(i), f"Предлагаю {3300 + i} рублей",
                           "Goods" if i % 2 else "Services", "NONE") for i in range(12)]
        folds = self.v7.solution.fold_ids(rows)
        self.assertEqual(folds[0], folds[1])
        self.assertEqual(folds[1], folds[2])
        self.assertEqual(set(folds), set(range(5)))
        groups = self.v7.v4._prepare(self.v7._features(rows))
        fp = self.v7._fingerprint(rows, groups, folds, {"synthetic": 1})
        changed_folds = list(folds)
        changed_folds[3] = (changed_folds[3] + 1) % 5
        fp_changed = self.v7._fingerprint(rows, groups, changed_folds, {"synthetic": 1})
        self.assertNotEqual(fp, fp_changed)
        cache_fits = []

        def direct_fit():
            cache_fits.append(True)
            return [[.1 + (i % 5) * .1 + j * .01 for j in range(len(group))]
                    for i, group in enumerate(groups)]

        cached = self.v7._cache_component(self.root, fp, 0, "fold-probe",
                                          rows, rows, groups, groups, direct_fit)
        self.assertEqual(self.v7._cache_component(self.root, fp, 0, "fold-probe",
                         rows, rows, groups, groups, direct_fit), cached)
        self.assertEqual(len(cache_fits), 1)
        self.assertEqual(self.v7._cache_component(self.root, fp_changed, 0, "fold-probe",
                         rows, rows, groups, groups, direct_fit), cached)
        self.assertEqual(len(cache_fits), 2)
        cold = self.v7.evaluate(rows, cache_dir=self.root)
        initial = len(self.calls)
        self.assertGreater(initial, 0)
        self.assertEqual(self.v7.evaluate(rows, cache_dir=self.root), cold)
        self.assertEqual(len(self.calls), initial)
        changed = [dict(x) for x in rows]
        changed[3]["target"] = "3300 рублей"
        changed_ids = self.v7.solution.fold_ids(changed)
        self.assertNotEqual(fp, self.v7._fingerprint(changed, groups, changed_ids, {"synthetic": 1}))
        self.v7.evaluate(changed, cache_dir=self.root)
        self.assertGreater(len(self.calls), initial)

    def test_oof_identity_and_original_order_predictions_cold_and_warm(self):
        rows = [self.item("joined", "Предлагаю 1100 рублей", "Goods", "NONE"),
                self.item("joined", "Предлагаю 2201 рублей", "Services", "NONE"),
                self.item("second", "Предлагаю 2201 рублей", "Goods", "NONE")]
        for i in range(12):
            text = ("Привет" if i == 3 else
                    "Предлагаю 3302 рублей или 9002 рублей" if i == 2 else
                    f"Предлагаю {3300 + i} рублей")
            rows.append(self.item(f"unique{i}", text,
                                  "Goods" if i % 2 else "Services", "NONE"))
        folds = self.v7.solution.fold_ids(rows)
        self.assertEqual(len(set(folds[:3])), 1)
        self.assertEqual(set(folds), set(range(5)))
        groups = self.v7.v4._prepare(self.v7._features(rows))
        self.assertEqual([c.text for c in groups[5]], ["3302 рублей", "9002 рублей"])
        self.assertEqual(groups[6], [])
        key = lambda item: (item["payload"], item["vertical"])
        lookup = {key(item): i for i, item in enumerate(rows)}
        self.assertEqual(len(lookup), len(rows))
        seen = []

        def fake(training, prediction, train_groups, held_groups, **kwargs):
            self.assertTrue(all(set(r) == {"payload", "vertical", "target"} for r in training))
            self.assertTrue(all(set(r) == {"payload", "vertical"} for r in prediction))
            ti = [lookup[key(item)] for item in training]
            hi = [lookup[key(item)] for item in prediction]
            possibilities = []
            for fold in range(5):
                train = [i for i, f in enumerate(folds) if f != fold]
                held = [i for i, f in enumerate(folds) if f == fold]
                service_train = [i for i in train if rows[i]["vertical"] == "Services"]
                service_held = [i for i in held if rows[i]["vertical"] == "Services"]
                if (ti, hi) in ((train, held), (train, service_held), (service_train, service_held)):
                    possibilities.append(fold)
            self.assertEqual(len(possibilities), 1, (ti, hi, possibilities))
            self.assertEqual(train_groups, [groups[i] for i in ti])
            self.assertEqual(held_groups, [groups[i] for i in hi])
            for item, i in zip(training, ti):
                self.assertEqual(item["target"], rows[i]["target"])
            seen.append(possibilities[0])
            return [[(.90 if c.value == 9002 else .70 if c.value % 2 == 0 else .10)
                     for c in group] for group in held_groups]

        def legacy(training, prediction, train_groups, held_groups, *_args):
            values = fake(training, prediction, train_groups, held_groups)
            return {"logistic": values, "boost": values}

        expected = ["1100 рублей", "NONE", "NONE", "3300 рублей", "NONE",
                    "9002 рублей", "NONE", "3304 рублей", "NONE", "3306 рублей",
                    "NONE", "3308 рублей", "NONE", "3310 рублей", "NONE"]
        original_predict = self.v7._predict
        predictions = []

        def capture(items, candidate_groups, probabilities):
            self.assertEqual([key(r) for r in items], [key(r) for r in rows])
            result = original_predict(items, candidate_groups, probabilities)
            predictions.append(result)
            return result

        with patch.object(self.v7.v3, "_fit_fold", side_effect=legacy), \
             patch.object(self.v7.focus, "fit_predict", side_effect=fake), \
             patch.object(self.v7.neural, "fit_predict", side_effect=fake), \
             patch.object(self.v7.v7_services, "logistic", side_effect=fake), \
             patch.object(self.v7, "_predict", side_effect=capture):
            self.v7.evaluate(rows, cache_dir=self.root)
            self.assertEqual(predictions, [expected] * 8)
            self.assertEqual({fold: seen.count(fold) for fold in range(5)}, {i: 9 for i in range(5)})
            calls = len(seen)
            predictions.clear()
            self.v7.evaluate(rows, cache_dir=self.root)
            self.assertEqual(predictions, [expected] * 8)
            self.assertEqual(len(seen), calls)


if __name__ == "__main__":
    unittest.main()
