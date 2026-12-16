"""Synthetic regression tests for the V3 candidate and learner APIs."""

import json
import math
import unittest
from unittest.mock import patch

from approaches.v3 import boost
from approaches.v1 import prices
from approaches.v3 import spans
from approaches.v3 import v3


def row(text, target=None, vertical="Goods"):
    result = {"vertical": vertical, "payload": json.dumps(
        [{"side": False, "text": text}], ensure_ascii=False)}
    if target is not None:
        result["target"] = target
    return result


def groups(rows):
    return [spans.candidates(json.loads(item["payload"]), item["vertical"])
            for item in rows]


class NoTargetRead(dict):
    def __getitem__(self, key):
        if key == "target":
            raise AssertionError("prediction target was read")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "target":
            raise AssertionError("prediction target was read")
        return super().get(key, default)


class CandidateTests(unittest.TestCase):
    def test_originals_and_buyer_source_slices_and_dot_variants(self):
        messages = [{"side": True, "text": "Продам за 9000 руб."},
                    {"side": False, "text": "За 1200 руб. заберу, бюджет 5 тыс."},
                    {"side": False, "text": "дам5000 руб."}]
        original = prices.candidates(messages, "Goods")
        actual = spans.candidates(messages, "Goods")
        self.assertTrue(original)
        self.assertEqual(actual[:len(original)], original)
        for candidate in actual:
            self.assertIs(messages[candidate.index]["side"], False)
            self.assertEqual(candidate.text, messages[candidate.index]["text"][candidate.start:candidate.end])
        for dotted, undotted in (("1200 руб.", "1200 руб"),
                                 ("5 тыс.", "5 тыс"),
                                 ("5000 руб.", "5000 руб")):
            with self.subTest(dotted=dotted):
                matches = {c.text: c for c in actual if c.text in (dotted, undotted)}
                self.assertEqual(set(matches), {dotted, undotted})
                self.assertEqual(matches[dotted].value, matches[undotted].value)
        self.assertIn("5000 руб.", [c.text for c in actual[len(original):]])


class ConversionTests(unittest.TestCase):
    def test_thresholds_empty_and_order(self):
        one = prices.Candidate("10", 0, 0, 2, 10, 0.9)
        two = prices.Candidate("20", 0, 3, 5, 20, 0.8)
        rows = [row("10 20"), row("nothing"), row("10 20", vertical="Realty")]
        candidates = [[one, two], [], [one, two]]
        probabilities = [[0.4, 0.4], [], [0.8, 0.8]]
        self.assertEqual(v3._convert(rows, candidates, probabilities, 0.4),
                         ["NONE", "NONE", "20"])
        self.assertEqual(v3._convert(rows, candidates, probabilities,
                                     {"Goods": 0.3, "Realty": 0.8}),
                         ["20", "NONE", "NONE"])
        self.assertEqual(v3._convert([], [], [], 0.4), [])


class EndToEndPredictionTests(unittest.TestCase):
    def test_synthetic_final_predictions(self):
        # Independent examples cover positive offers, ranges, and non-price amounts.
        training_examples = [
            ("Готов купить за 3200 рублей", "3200 рублей"),
            ("Отдам за покупку 4500 рублей", "4500 рублей"),
            ("Мой бюджет 6300 рублей", "6300 рублей"),
            ("Куплю за 2700 рублей", "2700 рублей"),
            ("Предлагаю 7300 рублей", "7300 рублей"),
            ("Заплачу 5600 рублей", "5600 рублей"),
            ("Бюджет 4,5 тыс рублей", "4,5 тыс рублей"),
            ("Могу дать 3,2 тыс рублей", "3,2 тыс рублей"),
            ("За 5100 рублей возьму, либо за 3900 рублей", "5100 рублей"),
            ("Готов на 6700 рублей, потом предлагаю 4200 рублей", "6700 рублей"),
            ("Могу предложить от 2100 до 3600 рублей", "3600 рублей"),
            ("Мой бюджет от 4100 до 5900 рублей", "5900 рублей"),
            ("Сделаете скидку 800 рублей?", "NONE"),
            ("Можно скидку 700 рублей?", "NONE"),
            ("Доставка стоит 400 рублей?", "NONE"),
            ("За пересылку 600 рублей?", "NONE"),
            ("Обмен с доплатой 900 рублей?", "NONE"),
            ("На обмен доплата 1100 рублей", "NONE"),
            ("Здравствуйте, ещё продаётся?", "NONE"),
        ]
        train = [row(text, target) for text, target in training_examples]
        cases = [
            ("maximum not last", [{"side": False, "text":
                "Могу заплатить 8600 рублей, либо 5400 рублей"}], "8600 рублей"),
            ("range endpoint", [{"side": False, "text":
                "За товар предлагаю от 2400 до 4800 рублей"}], "4800 рублей"),
            ("seller only", [{"side": True, "text": "Продам за 9900 рублей"},
                {"side": False, "text": "Здравствуйте"}], "NONE"),
            ("decimal comma and case", [{"side": False, "text":
                "Мой бюджет 6,5 ТыС рублей"}], "6,5 ТыС рублей"),
            ("discount only", [{"side": False, "text":
                "Предоставите скидку в 1300 рублей?"}], "NONE"),
            ("delivery only", [{"side": False, "text":
                "Стоимость доставки 1200 рублей?"}], "NONE"),
            ("exchange only", [{"side": False, "text":
                "Рассмотрю обмен, моя доплата 1400 рублей"}], "NONE"),
        ]
        inputs = [{"vertical": "Goods", "payload": json.dumps(messages, ensure_ascii=False)}
                  for _, messages, _ in cases]
        train_candidates = v3._prepare(train, spans)
        candidates = v3._prepare(inputs, spans)
        probabilities = v3._fit_fold(train, inputs, train_candidates, candidates, True)
        predictions = v3._selected_predictions(inputs, candidates, probabilities)
        self.assertEqual(len(predictions), len(cases))
        for (name, _messages, expected), actual in zip(cases, predictions):
            with self.subTest(case=name):
                self.assertEqual(actual, expected)


class LearnerTests(unittest.TestCase):
    def test_logistic_probability_unflattening(self):
        candidate = prices.Candidate("10", 0, 0, 2, 10, 0.9)

        class Vectorizer:
            def transform(self, features):
                return list(features)

        class Matrix:
            def __init__(self, values):
                self.values = values

            def __getitem__(self, index):
                self_column = index[1]
                if self_column != 1:
                    raise AssertionError("wrong positive class")
                return self.values

        class Classifier:
            classes_ = [0, 1]

            def predict_proba(self, features):
                return Matrix([feature["prob"] for feature in features])

        prepared = [([candidate, candidate], [{"prob": 0.1}, {"prob": 0.7}]),
                    ([], []), ([candidate], [{"prob": 0.3}])]
        self.assertEqual(v3._probabilities((Vectorizer(), Classifier()), prepared),
                         [[0.1, 0.7], [], [0.3]])
        self.assertEqual(v3._probabilities((None, 0.25), prepared),
                         [[0.25, 0.25], [], [0.25]])
        self.assertEqual(v3._probabilities((None, 0.25), [([], [])]), [[]])

    def test_fold_blend_and_invalid_boost_alignment(self):
        rows = [row("За 1200 руб."), row("Привет"), row("За 5 тыс.")]
        candidates = groups(rows)
        logistic = [[0.2] * len(candidates[0]), [], [0.8] * len(candidates[2])]
        boosted = [[0.6] * len(candidates[0]), [], [0.4] * len(candidates[2])]
        with patch.object(v3, "_logistic_prepare", return_value=[]), \
             patch.object(v3.selector, "_fit", return_value=None), \
             patch.object(v3, "_probabilities", return_value=logistic), \
             patch.object(boost, "fit_predict", return_value=boosted) as predict:
            result = v3._fit_fold([], rows, [], candidates, True)
            self.assertEqual(result["logistic"], logistic)
            self.assertEqual(result["boost"], boosted)
            for left, right, blend in zip(logistic, boosted, result["blend"]):
                self.assertEqual(len(blend), len(left))
                for a, b, value in zip(left, right, blend):
                    self.assertAlmostEqual(value, (a + b) / 2)
            predict.assert_called_once_with([], rows, [], candidates)
            for malformed in (boosted[:-1], [[], [], boosted[2]]):
                predict.return_value = malformed
                with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                    v3._fit_fold([], rows, [], candidates, True)
            predict.reset_mock()
            self.assertEqual(v3._fit_fold([], rows, [], candidates, False),
                             {"logistic": logistic})
            predict.assert_not_called()

    def test_actual_learners_are_deterministic_and_ignore_prediction_targets(self):
        train = [row("За 1200 руб. заберу", "1200 руб."),
                 row("За 2300 руб. заберу", "NONE"),
                 row("Бюджет 5 тыс.", "5 тыс."),
                 row("Бюджет 8 тыс.", "NONE")]
        plain = [row("За 1400 руб. заберу"), row("Привет"), row("Бюджет 7 тыс.")]
        protected = [NoTargetRead(item, target="poison") for item in plain]
        train_candidates, candidates = groups(train), groups(plain)
        self.assertGreater(sum(map(len, train_candidates)), 0)
        self.assertTrue(any(c.text == r["target"] for r, group in zip(train, train_candidates)
                            for c in group))
        self.assertTrue(any(c.text != r["target"] for r, group in zip(train, train_candidates)
                            for c in group))
        first = v3._fit_fold(train, protected, train_candidates, candidates, True)
        second = v3._fit_fold(train, plain, train_candidates, candidates, True)
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"logistic", "boost", "blend"})
        for probabilities in first.values():
            self.assertEqual(list(map(len, probabilities)), list(map(len, candidates)))
            self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1
                                for group in probabilities for p in group))
        for left, right, blended in zip(first["logistic"], first["boost"], first["blend"]):
            for a, b, value in zip(left, right, blended):
                self.assertAlmostEqual(value, (a + b) / 2)
        direct = boost.fit_predict(train, protected, train_candidates, candidates)
        self.assertEqual(direct, first["boost"])
        reversed_candidates = [list(reversed(group)) for group in candidates]
        reversed_result = boost.fit_predict(train, protected, train_candidates, reversed_candidates)
        for original_group, reversed_group in zip(first["boost"], reversed_result):
            self.assertEqual(len(original_group), len(reversed_group))
            for original, reordered in zip(original_group, reversed(reversed_group)):
                self.assertAlmostEqual(original, reordered)
        for predictions in first.values():
            converted = v3._convert(plain, candidates, predictions, 0.4)
            self.assertEqual(len(converted), len(plain))
            self.assertEqual(converted[1], "NONE")
            for answer, group in zip(converted, candidates):
                self.assertIn(answer, ["NONE"] + [c.text for c in group])

    def test_boost_empty_and_one_class_training(self):
        prediction = [NoTargetRead(row("За 1200 руб."), target="forbidden"), row("Привет")]
        candidates = groups(prediction)
        self.assertTrue(candidates[0])
        self.assertEqual(boost.fit_predict([], prediction, [], candidates),
                         [[0.0] * len(candidates[0]), []])
        train = [row("За 1200 руб.", "NONE")]
        self.assertEqual(boost.fit_predict(train, prediction, groups(train), candidates),
                         [[0.0] * len(candidates[0]), []])
        self.assertEqual(boost.fit_predict(train, [row("Привет")], groups(train), [[]]), [[]])


if __name__ == "__main__":
    unittest.main()
