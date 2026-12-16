"""Synthetic out-of-fold and inference regression tests."""

import json
import unittest
from unittest.mock import patch

from approaches.v1 import prices
from approaches.v2 import selector


def row(chat_id, text, target=None):
    result = {"chat_id": chat_id, "vertical": "Goods",
              "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False)}
    if target is not None:
        result["target"] = target
    return result


class SelectorTests(unittest.TestCase):
    def test_cross_validate_refits_vocabulary_without_held_out_features(self):
        rows = [row(str(i), f"{token} за {1200 + i} руб. заберу",
                    f"{1200 + i} руб." if i % 3 == 0 else "NONE")
                for i, token in enumerate(("alphaonly", "alphaonly", "alphaonly",
                                           "betaonly", "betaonly", "betaonly"))]
        folds = [0, 0, 0, 1, 1, 1]
        fitted = []
        real_fit = selector._fit

        def capture_fit(training_rows, prepared):
            model = real_fit(training_rows, prepared)
            fitted.append(model)
            return model

        with patch.object(selector, "_fit", side_effect=capture_fit):
            original = selector.cross_validate(rows, folds)
        self.assertEqual(len(fitted), 2)
        for (vectorizer, classifier), present, absent in zip(
                fitted, ("betaonly", "alphaonly"), ("alphaonly", "betaonly")):
            self.assertIsNotNone(vectorizer)
            self.assertIn(f"left:w:{present}", vectorizer.vocabulary_)
            self.assertNotIn(f"left:w:{absent}", vectorizer.vocabulary_)
            self.assertFalse(isinstance(classifier, float))
        changed = [dict(item) for item in rows]
        for item in changed[:3]:
            item["target"] = "NONE" if item["target"] != "NONE" else "unmatched"
        self.assertEqual(selector.cross_validate(changed, folds)[:3], original[:3])

    def test_cross_validate_fits_only_training_rows_and_preserves_order(self):
        rows = [row("a", "За 1200 руб. заберу", "1200 руб."),
                row("b", "За 2300 руб. заберу", "NONE"),
                row("c", "За 3400 руб. заберу", "3400 руб."),
                row("d", "За 4500 руб. заберу", "NONE")]
        folds = [1, 0, 1, 0]
        with patch.object(selector, "_fit", wraps=selector._fit) as fit:
            predictions = selector.cross_validate(rows, folds)
        self.assertEqual([[r["chat_id"] for r in call.args[0]] for call in fit.call_args_list],
                         [["a", "c"], ["b", "d"]])
        self.assertEqual(predictions, ["NONE", "2300 руб.", "NONE", "4500 руб."])
        changed = [dict(item) for item in rows]
        for index in (0, 2):
            changed[index]["target"] = "NONE"
        changed_predictions = selector.cross_validate(changed, folds)
        self.assertEqual([changed_predictions[i] for i in (0, 2)],
                         [predictions[i] for i in (0, 2)])

    def test_predict_unlabeled_input_exact_original_text_and_no_candidates(self):
        train = [row("train", "За 1200 руб. заберу", "1200 руб.")]
        inputs = [row("x", "Бюджет 12,5к"), row("y", "Привет")]
        self.assertEqual(selector.predict(train, inputs), ["12,5к", "NONE"])
        self.assertTrue(all("target" not in item for item in inputs))

    def test_threshold_is_strict_and_ties_use_value(self):
        candidates = [prices.Candidate("10", 0, 0, 2, 10, 0.9),
                      prices.Candidate("20", 0, 3, 5, 20, 0.8)]
        self.assertEqual(selector._choose([], []), "NONE")
        self.assertEqual(selector._choose(candidates, [selector.THRESHOLD, 0.0]), "NONE")
        self.assertEqual(selector._choose(candidates, [selector.THRESHOLD + 0.01, 0.0]), "10")
        self.assertEqual(selector._choose(candidates, [0.8, 0.8]), "20")
        self.assertEqual(selector._choose(candidates, [0.9, 0.8]), "10")

    def test_invalid_folds_rejected(self):
        rows = [row("a", "Привет", "NONE")]
        for folds in ([], [-1], [5], ["0"]):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                selector.cross_validate(rows, folds)


if __name__ == "__main__":
    unittest.main()
