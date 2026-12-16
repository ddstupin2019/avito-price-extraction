"""Synthetic V4 regressions; no project CSV files or persisted models are used."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from approaches.v4 import focus
from approaches.v3 import spans
from approaches.v3 import v3
from approaches.v4 import v4


def row(chat_id, messages, target=None, vertical="Goods"):
    result = {"chat_id": chat_id, "vertical": vertical,
              "payload": json.dumps(messages, ensure_ascii=False)}
    if target is not None:
        result["target"] = target
    return result


def buyer(chat_id, text, target=None, vertical="Goods"):
    return row(chat_id, [{"side": False, "text": text}], target, vertical)


class NoTargetRead(dict):
    def __getitem__(self, key):
        if key == "target":
            raise AssertionError("prediction target was read")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "target":
            raise AssertionError("prediction target was read")
        return super().get(key, default)

    def __contains__(self, key):
        if key == "target":
            raise AssertionError("prediction target was checked")
        return super().__contains__(key)


def training_rows():
    examples = [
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
    return [buyer(str(i), text, target) for i, (text, target) in enumerate(examples)]


class V4PredictionTests(unittest.TestCase):
    def test_real_learners_final_outputs_and_reference_mean(self):
        train = training_rows()
        cases = [
            (buyer("max", "Могу заплатить 8600 рублей, либо 5400 рублей"), "8600 рублей"),
            (buyer("range", "За товар предлагаю от 2400 до 4800 рублей"), "4800 рублей"),
            (row("seller", [{"side": True, "text": "Продам за 9900 рублей"},
                            {"side": False, "text": "Здравствуйте"}]), "NONE"),
            (buyer("format", "Мой бюджет 6,5 ТыС рублей"), "6,5 ТыС рублей"),
            (buyer("discount", "Предоставите скидку в 1300 рублей?"), "NONE"),
            (buyer("delivery", "Стоимость доставки 1200 рублей?"), "NONE"),
            (buyer("exchange", "Рассмотрю обмен, моя доплата 1400 рублей"), "NONE"),
        ]
        rows = [item for item, _ in cases]
        train_groups = v3._prepare(train, spans)
        groups = v3._prepare(rows, spans)
        v3_blend = v3._fit_fold(train, rows, train_groups, groups, True)["blend"]
        focused = focus.fit_predict(train, rows, train_groups, groups)
        self.assertEqual(list(map(len, v3_blend)), list(map(len, groups)))
        self.assertEqual(list(map(len, focused)), list(map(len, groups)))
        mean = [[(a + b) / 2 for a, b in zip(left, right)]
                for left, right in zip(v3_blend, focused)]
        reference = v3._convert(rows, groups, mean, v3.THRESHOLDS)
        actual = v4.predict(train, rows)
        self.assertIsInstance(actual, list)
        self.assertEqual(len(actual), len(rows))
        self.assertTrue(all(isinstance(value, str) for value in actual))
        self.assertEqual(actual, reference)
        for (item, expected), value in zip(cases, actual):
            with self.subTest(case=item["chat_id"]):
                self.assertEqual(value, expected)

        # Both truly missing labels and poisoned labels must be safe.
        protected = [NoTargetRead(item, target="poison") for item in rows]
        self.assertEqual(v4.predict(train, protected), actual)
        self.assertEqual(v4.predict(train, rows), actual)
        self.assertEqual(v4.predict(train, list(reversed(rows))), list(reversed(actual)))

    def test_empty_groups_and_no_positive_training(self):
        rows = [buyer("offer", "За 1200 рублей заберу"),
                buyer("empty", "Здравствуйте"),
                row("seller", [{"side": True, "text": "Продам за 9000 рублей"}]),
                buyer("offer2", "Бюджет 5000 рублей")]
        negative = [buyer("train", "За 3200 рублей", "NONE"),
                    buyer("train-empty", "Здравствуйте", "NONE")]
        self.assertTrue(v3._prepare(rows, spans)[0])
        self.assertEqual(v4.predict(negative, rows), ["NONE"] * len(rows))
        self.assertEqual(v4.predict([], rows), ["NONE"] * len(rows))
        self.assertEqual(v4.predict(negative, []), [])
        self.assertEqual(v4.predict([], []), [])
        self.assertEqual(v4.predict(training_rows(), rows[1:3]), ["NONE", "NONE"])

    def test_probability_blend_and_frozen_vertical_thresholds(self):
        self.assertEqual(v3.THRESHOLDS, {
            "Goods": 0.45, "Realty": 0.45, "Transport": 0.50, "Services": 0.25,
        })
        # Controlled probabilities make averaging and each threshold observable.
        rows = [buyer("goods", "За 1200 рублей", vertical="Goods"),
                buyer("empty", "Привет"),
                buyer("services", "За 2300 рублей", vertical="Services"),
                buyer("transport", "За 3400 рублей", vertical="Transport")]
        groups = v3._prepare(rows, spans)
        self.assertTrue(all(groups[i] for i in (0, 2, 3)))
        self.assertEqual(groups[1], [])
        # Identical candidate scores in each row avoid assumptions about extraction order.
        left = [[0.8] * len(groups[0]), [], [0.0] * len(groups[2]),
                [0.8] * len(groups[3])]
        right = [[0.0] * len(groups[0]), [], [0.6] * len(groups[2]),
                 [0.2] * len(groups[3])]
        mean = [[(a + b) / 2 for a, b in zip(x, y)] for x, y in zip(left, right)]
        reference = v3._convert(rows, groups, mean, v3.THRESHOLDS)
        self.assertEqual(reference[0:2], ["NONE", "NONE"])
        self.assertNotEqual(reference[2], "NONE")
        self.assertEqual(reference[3], "NONE")  # strict > 0.50
        thresholds_before = dict(v3.THRESHOLDS)
        with patch.object(v3, "_fit_fold", return_value={"blend": left}) as old, \
             patch.object(focus, "fit_predict", return_value=right) as new:
            actual = v4.predict(training_rows(), rows)
        self.assertEqual(actual, reference)
        self.assertEqual(v3.THRESHOLDS, thresholds_before)
        self.assertEqual(old.call_count, 1)
        self.assertEqual(new.call_count, 1)

    def test_alignment_and_nonfinite_probabilities_are_rejected(self):
        rows = [buyer("offer", "За 1200 рублей"), buyer("empty", "Привет")]
        groups = v3._prepare(rows, spans)
        self.assertTrue(groups[0])
        self.assertEqual(groups[1], [])
        valid = [[0.4] * len(groups[0]), []]
        invalid = [valid[:-1], valid + [[]], [valid[0][:-1], []],
                   [valid[0] + [0.2], []], [valid[0], [0.2]],
                   [[float("nan")] * len(groups[0]), []],
                   [[float("inf")] * len(groups[0]), []],
                   [[float("-inf")] * len(groups[0]), []]]
        for source in ("v3", "focus"):
            for bad in invalid:
                with self.subTest(source=source, bad=bad):
                    base = bad if source == "v3" else valid
                    extra = bad if source == "focus" else valid
                    with patch.object(v3, "_fit_fold", return_value={"blend": base}), \
                         patch.object(focus, "fit_predict", return_value=extra), \
                         self.assertRaises(ValueError):
                        v4.predict([], rows)

        other = [[0.8] * len(groups[0]), []]
        with patch.object(v3, "_fit_fold", return_value={"blend": valid}), \
             patch.object(focus, "fit_predict", return_value=other):
            _, combined = v4._fit_fold([], rows, [], groups)
        self.assertEqual(combined, [[(a + b) / 2 for a, b in zip(left, right)]
                                    for left, right in zip(valid, other)])

    def test_synthetic_predict_cli_csv_roundtrip(self):
        train = training_rows()
        rows = [buyer("007", "Могу заплатить 8600 рублей, либо 5400 рублей"),
                buyer("012", "Мой бюджет 6,5 ТыС рублей"),
                buyer("099", "Стоимость доставки 1200 рублей?")]
        expected = ["8600 рублей", "6,5 ТыС рублей", "NONE"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path, test_path, output = (root / "train.csv", root / "test.csv",
                                             root / "answer.csv")
            for path, data, fields in (
                (train_path, train, ["chat_id", "vertical", "payload", "target"]),
                (test_path, rows, ["chat_id", "vertical", "payload"]),
            ):
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(data)
            command = [sys.executable, "-B", "-m", "approaches.v4.v4", "predict",
                       "--train", str(train_path), "--test", str(test_path),
                       "--output", str(output)]
            result = subprocess.run(command, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
            with output.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ["chat_id", "target_price"])
                self.assertEqual(list(reader), [
                    {"chat_id": item["chat_id"], "target_price": prediction}
                    for item, prediction in zip(rows, expected)
                ])


if __name__ == "__main__":
    unittest.main()
