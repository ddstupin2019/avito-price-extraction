"""Synthetic public-contract tests; no project data files are used."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from approaches.v1.prices import baseline
from approaches.common.solution import score, write_answer


def row(chat_id, vertical, target):
    return {
        "chat_id": chat_id,
        "vertical": vertical,
        "payload": json.dumps([]),
        "target": target,
    }


def message(side, text):
    return {"side": side, "text": text}


class ScoreContractTests(unittest.TestCase):
    def test_exact_f1_and_equal_vertical_macro_weight(self):
        rows = [
            row("1", "Goods", "13 тысяч"),
            row("2", "Goods", "NONE"),
            row("3", "Goods", "8.5к"),
            row("4", "Goods", "шесть сотен"),
            row("5", "Goods", "NONE"),
            row("6", "Transport", "100"),
            row("7", "Realty", "200"),
            row("8", "Realty", "300"),
            row("9", "Services", "400"),
            row("10", "Services", "500"),
        ]
        predictions = [
            "13 тысяч", "1 лям", "8к", "NONE", "NONE",
            "100", "200", "wrong", "400", "wrong",
        ]
        result = score(rows, predictions)
        self.assertEqual(set(result), {"Goods", "Realty", "Transport", "Services", "macro"})
        for key in result:
            self.assertIsInstance(result[key], float)
        self.assertAlmostEqual(result["Goods"], 1 / 3)
        self.assertAlmostEqual(result["Transport"], 1.0)
        self.assertAlmostEqual(result["Realty"], 0.5)
        self.assertAlmostEqual(result["Services"], 0.5)
        self.assertAlmostEqual(result["macro"], (1 / 3 + 1 + 0.5 + 0.5) / 4)

    def test_empty_denominators_are_zero(self):
        result = score([row("1", "Goods", "NONE")], ["NONE"])
        self.assertEqual(
            result,
            {"Goods": 0.0, "Realty": 0.0, "Transport": 0.0, "Services": 0.0, "macro": 0.0},
        )

    def test_equivalent_numeric_values_are_not_exact_text_matches(self):
        result = score([row("1", "Goods", "12,5к")], ["12500"])
        self.assertEqual(result["Goods"], 0.0)


class AnswerContractTests(unittest.TestCase):
    def test_synthetic_answer_round_trips_ids_and_comma_prices(self):
        rows = [row("007", "Goods", "NONE"), row("012", "Services", "NONE")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answer.csv"
            write_answer(path, rows, ["13 тысяч", "12,5к"])
            with path.open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, ["chat_id", "target_price"])
                output = list(reader)
        self.assertCountEqual(
            output,
            [
                {"chat_id": "007", "target_price": "13 тысяч"},
                {"chat_id": "012", "target_price": "12,5к"},
            ],
        )

    def test_none_is_a_valid_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answer.csv"
            write_answer(path, [row("008", "Goods", "NONE")], ["NONE"])
            with path.open(encoding="utf-8", newline="") as file:
                self.assertEqual(list(csv.DictReader(file)), [{"chat_id": "008", "target_price": "NONE"}])

    def test_empty_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            write_answer(Path(directory) / "answer.csv", [row("1", "Goods", "NONE")], [""])

    def test_duplicate_chat_ids_are_rejected(self):
        rows = [row("007", "Goods", "NONE"), row("007", "Services", "NONE")]
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            write_answer(Path(directory) / "answer.csv", rows, ["NONE", "NONE"])

    def test_short_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            write_answer(Path(directory) / "answer.csv", [row("1", "Goods", "NONE")], [])

    def test_extra_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            write_answer(Path(directory) / "answer.csv", [], ["NONE"])


class PriceContractTests(unittest.TestCase):
    def test_highest_buyer_offer_from_task(self):
        messages = [
            message(False, "За 12 тысяч заберу."),
            message(True, "Могу за 14."),
            message(False, "Ну максимум 13 тысяч."),
        ]
        self.assertEqual(baseline(messages, "Goods"), "13 тысяч")

    def test_seller_price_without_buyer_offer_is_none(self):
        messages = [
            message(False, "Торг возможен?"),
            message(True, "За 14 тысяч отдам"),
            message(False, "Дорого"),
        ]
        self.assertEqual(baseline(messages, "Goods"), "NONE")

    def test_buyer_budget_counts_despite_seller_refusal(self):
        messages = [
            message(False, "У меня максимум 12 тысяч"),
            message(True, "Нет, не продам"),
        ]
        self.assertEqual(baseline(messages, "Goods"), "12 тысяч")

    def test_range_uses_upper_bound(self):
        messages = [message(False, "Мой бюджет от 10 до 12 тысяч")]
        self.assertEqual(baseline(messages, "Goods"), "12 тысяч")

    def test_price_format_is_preserved(self):
        messages = [message(False, "За 12,5к заберу")]
        self.assertEqual(baseline(messages, "Goods"), "12,5к")

    def test_discount_alone_is_not_purchase_price(self):
        messages = [message(False, "Сделаете скидку 1000 рублей?")]
        self.assertEqual(baseline(messages, "Goods"), "NONE")

    def test_delivery_cost_alone_is_not_purchase_price(self):
        messages = [message(False, "Доставка стоит 500 рублей?")]
        self.assertEqual(baseline(messages, "Goods"), "NONE")

    def test_exchange_surcharge_alone_is_not_purchase_price(self):
        messages = [message(False, "При обмене доплачу 5 тысяч")]
        self.assertEqual(baseline(messages, "Goods"), "NONE")


if __name__ == "__main__":
    unittest.main()
