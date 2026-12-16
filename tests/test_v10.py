"""Synthetic V10 regressions: aggregate audit, verifier and constant model paths."""

import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from approaches.v1 import prices
from approaches.v10 import v10_audit
from approaches.v10 import v10_model
from approaches.v10 import v10_verify


def make_row(text, *, target="NONE", vertical="Services", identifier="synthetic"):
    return {
        "chat_id": identifier,
        "vertical": vertical,
        "target": target,
        "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False),
    }


def candidate(text, message, value=500):
    start = message.index(text)
    return prices.Candidate(text, 0, start, start + len(text), value, 1.0)


class ProtectedHeldRow(dict):
    """Held target and identifiers must never participate in verification."""

    _forbidden = {"target", "chat_id", "id"}

    def __getitem__(self, key):
        if key in self._forbidden:
            raise AssertionError(f"held label/identifier accessed: {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self._forbidden:
            raise AssertionError(f"held label/identifier accessed: {key}")
        return super().get(key, default)


class MockProbabilities:
    def __getitem__(self, key):
        if key != (slice(None), 1):
            raise AssertionError(f"unexpected classifier probability selection: {key}")
        return [0.3, 0.30, 0.30001]


class AuditTests(unittest.TestCase):
    def test_seller_repeat_has_digit_boundaries_and_returns_aggregate(self):
        text = "За 500 рублей"
        row = make_row(text, target="500")
        row["payload"] = json.dumps([
            {"side": True, "text": "Продавец называл 1500 и 2500 рублей"},
            {"side": False, "text": text},
        ], ensure_ascii=False)
        item = prices.Candidate("500", 1, text.index("500"), text.index("500") + 3,
                                500, 1.0)

        result = v10_audit.audit([row], [[item]], [[0.9]])

        self.assertEqual(result["counts"], {"tp": 1})
        features = result["candidate_context_by_outcome"]["tp"]
        self.assertEqual(features["seller_same_text_before"], 0)
        self.assertEqual(features["seller_same_text_before_legacy_substring"], 1)
        self.assertEqual(features["rows"], 1)
        # The function returns summary dictionaries, never per-row diagnostics.
        self.assertNotIn("rows", result)
        self.assertNotIn("payload", json.dumps(result))

    def test_audit_rejects_misalignment_bad_probability_and_non_services(self):
        row = make_row("За 500 рублей", target="500 рублей")
        item = candidate("500", "За 500 рублей")
        with self.assertRaises(ValueError):
            v10_audit.audit([row], [[item]], [])
        for probability in (float("nan"), float("inf"), -0.01, 1.01, "0.9"):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                v10_audit.audit([row], [[item]], [[probability]])
        with self.assertRaises(ValueError):
            v10_audit.audit([dict(row, vertical="Goods")], [[item]], [[0.9]])


class VerifierTests(unittest.TestCase):
    def test_v5_threshold_and_classifier_keep_threshold_are_strict(self):
        train_texts = ["Мой бюджет 500 рублей", "Предлагаю 800 рублей",
                       "Мой бюджет 1200 рублей", "Предлагаю 1800 рублей"]
        train_rows = [make_row(text, target=("500" if i % 2 == 0 else "NONE"))
                      for i, text in enumerate(train_texts)]
        train_groups = [[candidate(next(part for part in text.split() if part.isdigit()), text)]
                        for text in train_texts]
        train_scores = [[0.9], [0.9], [0.9], [0.9]]

        held_texts = ["Мой бюджет 2400 рублей или 3400 рублей",
                      "Предлагаю 2600 рублей или 3600 рублей",
                      "Мой бюджет 2800 рублей или 3800 рублей"]
        held_rows = [ProtectedHeldRow(make_row(text, target="poison", identifier="secret"))
                     for text in held_texts]
        held_groups = [[candidate(text.split()[2], text), candidate(text.split()[5], text)]
                       for text in held_texts]

        # Exercise the actual fit but make its posterior deterministic at, below,
        # and above the declared strict decision threshold.
        with patch("sklearn.linear_model.LogisticRegression.predict_proba",
                   return_value=MockProbabilities()):
            result = v10_verify.verify(train_rows, train_groups, train_scores,
                                       held_rows, held_groups,
                                       [[0.9, 0.8], [0.9, 0.8], [0.9, 0.8]])
        self.assertEqual(result, ["NONE", "NONE", held_groups[2][0].text])

        # V5 remains a strict > 0.25 winner rule before the verifier is applied.
        self.assertEqual(v10_verify._winner(held_groups[0], [0.25]), ("NONE", None))
        self.assertEqual(v10_verify._winner(held_groups[0], [math.nextafter(0.25, 1.0)])[0],
                         held_groups[0][0].text)

    def test_one_class_fallback_keeps_v5_unconditionally(self):
        train_row = make_row("Мой бюджет 500 рублей", target="NONE")
        train_group = [candidate("500", "Мой бюджет 500 рублей")]
        held = make_row("Предлагаю 700 рублей", target="poison")
        held_candidate = candidate("700", "Предлагаю 700 рублей")
        with patch("sklearn.linear_model.LogisticRegression.fit",
                   side_effect=AssertionError("fallback must not fit")):
            result = v10_verify.verify([train_row], [train_group], [[0.8]],
                                       [held], [[held_candidate]], [[0.8]])
        self.assertEqual(result, ["700"])

    def test_verifier_validates_alignment_probability_and_vertical(self):
        row = make_row("Мой бюджет 500 рублей", target="500")
        item = candidate("500", "Мой бюджет 500 рублей")
        valid = ([row], [[item]], [[0.9]])
        for rows, groups, scores in (
                ([row, row], [[item]], [[0.9]]),
                (valid[0], valid[1], [[float("nan")]]),
                (valid[0], valid[1], [[-0.01]]),
                ([dict(row, vertical="Goods")], valid[1], valid[2])):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                v10_verify.verify(*valid, rows, groups, scores)

    def test_toy_real_cpu_fit_returns_only_v5_winner_or_none(self):
        train_rows, train_groups, train_scores = [], [], []
        for i, (text, target) in enumerate((
                ("Мой бюджет 500 рублей, готов купить", "500"),
                ("Предлагаю 700 рублей за услугу", "NONE"),
                ("Мой максимум 900 рублей", "900"),
                ("Цена 1100 рублей?", "NONE"),
        )):
            number = next(part for part in text.split() if part.isdigit())
            train_rows.append(make_row(text, target=target, identifier=str(i)))
            train_groups.append([candidate(number, text)])
            train_scores.append([0.9])
        held_text = "Мой бюджет 1300 рублей, готов купить"
        held_candidate = candidate("1300", held_text)
        held_row = ProtectedHeldRow(make_row(held_text, target="wrong", identifier="private"))

        answers = v10_verify.verify(train_rows, train_groups, train_scores,
                                    [held_row], [[held_candidate]], [[0.9]])

        self.assertEqual(len(answers), 1)
        self.assertIn(answers[0], {"NONE", held_candidate.text})


class ModelTests(unittest.TestCase):
    def test_constant_one_class_and_empty_predictions_do_not_touch_runtime(self):
        row = make_row("За 500 рублей", target="500")
        item = candidate("500", "За 500 рублей")
        with (patch("approaches.v5.neural._runtime", side_effect=AssertionError("no runtime")),
              patch("approaches.v10.prepare_v10.load_base", side_effect=AssertionError("no assets"))):
            self.assertEqual(v10_model.fit_predict([row], [make_row("За 700 рублей")],
                                                  [[item]], [[candidate("700", "За 700 рублей")]]),
                             [[1.0]])
            self.assertEqual(v10_model.fit_predict([], [make_row("За 700 рублей")],
                                                  [], [[candidate("700", "За 700 рублей")]]),
                             [[0.0]])
            self.assertEqual(v10_model.fit_predict([], [make_row("Привет")], [], [[]]), [[]])

    def test_model_rejects_bad_inputs_and_only_accepts_services_held_rows(self):
        with self.assertRaises(ValueError):
            v10_model.fit_predict([], [make_row("Привет")], [], [])
        with self.assertRaises(ValueError):
            v10_model.fit_predict([], [make_row("Привет", vertical="Goods")], [], [[]])
        with self.assertRaises(ValueError):
            v10_model.fit_predict([], [make_row("Привет")], [], [[]], progress=object())
        with self.assertRaises(ValueError):
            v10_model.fit_predict([{"vertical": "Services"}], [], [[]], [])


if __name__ == "__main__":
    unittest.main()
