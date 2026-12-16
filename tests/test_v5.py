"""Synthetic CPU-only V5 regressions; never read the project datasets."""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from approaches.v5 import neural
from approaches.v1 import prices
from approaches.v3 import v3
from approaches.v4 import v4
from approaches.v5 import v5


def row(identifier, text, *, side=False, vertical="Goods", target=None):
    result = {"chat_id": identifier, "vertical": vertical,
              "payload": json.dumps([{"side": side, "text": text}], ensure_ascii=False)}
    if target is not None:
        result["target"] = target
    return result


class ProtectedRow(dict):
    def __getitem__(self, key):
        if key in ("target", "chat_id"):
            raise AssertionError(f"prediction feature accessed {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("target", "chat_id"):
            raise AssertionError(f"prediction feature accessed {key}")
        return super().get(key, default)

    def __contains__(self, key):
        if key in ("target", "chat_id"):
            raise AssertionError(f"prediction feature checked {key}")
        return super().__contains__(key)


class Tokenizer:
    cls_token_id, sep_token_id, mask_token_id = 101, 102, 103

    def encode(self, text, add_special_tokens=False, truncation=False):
        return [ord(char) + 200 for char in text]


class V5Tests(unittest.TestCase):
    def test_blend_real_arithmetic_alignment_and_strict_threshold(self):
        rows = [row("a", "За 1200 рублей"), row("empty", "Привет"),
                row("b", "За 3400 рублей", vertical="Transport")]
        groups = v5._prepare(rows)
        self.assertTrue(groups[0] and groups[2])
        self.assertEqual(groups[1], [])
        base = [[0.2 + 0.1 * (i % 3) for i in range(len(groups[0]))], [],
                [0.8] * len(groups[2])]
        other = [[0.8 - 0.1 * (i % 3) for i in range(len(groups[0]))], [],
                 [0.2] * len(groups[2])]
        self.assertEqual(v5.NEURAL_WEIGHT, 0.5)
        with patch.object(v4, "_fit_fold", return_value=({}, base)) as old, \
             patch.object(v5, "_neural_fit_predict", return_value=other) as new:
            original, blended = v5._fit_fold([], rows, [], groups)
        old.assert_called_once_with([], rows, [], groups)
        new.assert_called_once_with([], rows, [], groups)
        self.assertEqual(original, base)
        for a_group, b_group, out_group in zip(base, other, blended):
            self.assertEqual(len(out_group), len(a_group))
            for a, b, actual in zip(a_group, b_group, out_group):
                self.assertAlmostEqual(actual, (a + b) / 2)
        self.assertEqual(blended[2], [0.5] * len(groups[2]))
        predictions = v5._predictions(rows, groups, blended)
        self.assertNotEqual(predictions[0], "NONE")
        self.assertEqual(predictions[1:], ["NONE", "NONE"])
        just_above = math.nextafter(0.5, 1.0)
        self.assertNotEqual(v5._predictions(rows[2:], groups[2:],
                             [[just_above] * len(groups[2])])[0], "NONE")
        self.assertEqual(v3.THRESHOLDS, {"Goods": 0.45, "Realty": 0.45,
                                         "Transport": 0.5, "Services": 0.25})

    def test_reject_bad_model_probabilities_and_group_shapes(self):
        rows = [row("a", "За 1200 рублей"), row("b", "Привет")]
        groups = v5._prepare(rows)
        self.assertTrue(groups[0])
        valid = [[0.5] * len(groups[0]), []]
        bad_values = [float("nan"), float("inf"), float("-inf"), -0.01, 1.01, "bad"]
        invalid = [valid[:-1], valid + [[]], [valid[0][:-1], []],
                   [valid[0] + [0.3], []], [valid[0], [0.4]]]
        invalid += [[[value] * len(groups[0]), []] for value in bad_values]
        for source in ("v4", "neural"):
            for bad in invalid:
                with self.subTest(source=source, bad=bad), \
                     patch.object(v4, "_fit_fold", return_value=({}, bad if source == "v4" else valid)), \
                     patch.object(v5, "_neural_fit_predict", return_value=bad if source == "neural" else valid), \
                     self.assertRaises(ValueError):
                    v5._fit_fold([], rows, [], groups)
        with self.assertRaises(ValueError):
            v5._fit_fold([], rows, [], groups[:-1])
        with self.assertRaises(ValueError):
            v5._fit_fold([{}], [], [], [])

    def test_prediction_label_isolation_order_and_exact_buyer_slices(self):
        rows = [row("comma", "Мой бюджет 6,5 ТыС рублей"),
                row("empty", "Здравствуйте"),
                row("range", "За товар предлагаю от 2400 до 4800 рублей"),
                row("seller", "Продам за 9900 рублей", side=True)]
        expected = ["6,5 ТыС рублей", "NONE", "4800 рублей", "NONE"]

        def fixed(_train, held, _train_groups, groups):
            return [[0.9 if c.text in ("6,5 ТыС рублей", "4800 рублей") else 0.1
                     for c in group] for group in groups]

        def comparator(*args):
            return {}, fixed(*args)

        protected = [ProtectedRow(item, target="poison") for item in rows]
        with patch.object(v4, "_fit_fold", side_effect=comparator), \
             patch.object(v5, "_neural_fit_predict", side_effect=fixed):
            self.assertEqual(v5.predict([], rows), expected)
            self.assertEqual(v5.predict([], protected), expected)
            self.assertEqual(v5.predict([], list(reversed(protected))), list(reversed(expected)))
        groups = v5._prepare(rows)
        self.assertEqual(groups[1], [])
        self.assertEqual(groups[3], [])
        for item, group in zip(rows, groups):
            messages = json.loads(item["payload"])
            for candidate in group:
                message = messages[candidate.index]
                self.assertIs(message["side"], False)
                self.assertEqual(message["text"][candidate.start:candidate.end], candidate.text)

    def test_neural_label_free_features_constant_and_regroup(self):
        rows = [row("a", "За 1200 рублей"), row("empty", "Привет"),
                row("b", "За 3300 рублей и 2200 рублей")]
        protected = [ProtectedRow(item, target="not a feature") for item in rows]
        groups = v5._prepare(rows)
        self.assertGreater(len(groups[2]), 1)
        self.assertEqual(neural._prepare(rows, groups, Tokenizer()),
                         neural._prepare(protected, groups, Tokenizer()))
        reversed_groups = [list(reversed(group)) for group in groups]
        reversed_features = neural._prepare(protected, reversed_groups, Tokenizer())
        original_features = neural._prepare(protected, groups, Tokenizer())
        expected = []
        offset = 0
        for group in groups:
            expected.extend(reversed(original_features[offset:offset + len(group)]))
            offset += len(group)
        self.assertEqual(reversed_features, expected)
        flat = list(range(sum(map(len, groups))))
        grouped = neural._regroup(flat, groups)
        self.assertEqual([x for group in grouped for x in group], flat)
        self.assertEqual(list(map(len, grouped)), list(map(len, groups)))
        with self.assertRaises(AssertionError):
            neural._regroup(flat + [999], groups)
        with patch.object(neural, "_runtime", side_effect=AssertionError("CUDA forbidden")):
            self.assertEqual(neural.fit_predict([], protected, [], groups),
                             [[0.0] * len(group) for group in groups])
            c = prices.Candidate("10", 0, 0, 2, 10, 1.0)
            self.assertEqual(neural.fit_predict([{"target": "10"}], protected,
                                                [[c]], groups),
                             [[1.0] * len(group) for group in groups])
            self.assertEqual(neural.fit_predict([], [], [], []), [])
            self.assertEqual(neural.fit_predict([], rows[1:2], [], [[]]), [[]])
            with self.assertRaises(ValueError):
                neural.fit_predict([{}], rows, [[c]], groups)
            with self.assertRaises(ValueError):
                neural.fit_predict([], rows, [], groups[:-1])

    def test_output_guard_before_read_and_again_before_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, test, output = root / "train.csv", root / "test.csv", root / "answer.csv"
            train.write_text("synthetic train", encoding="utf-8")
            test.write_text("synthetic test", encoding="utf-8")
            for destination in (train, test, root / "val.csv"):
                with self.subTest(destination=destination), \
                     patch.object(v5.solution, "read_rows") as read, self.assertRaises(ValueError):
                    v5._predict(train, test, destination)
                read.assert_not_called()
            alias = root / "alias.csv"
            os.link(train, alias)
            with patch.object(v5.solution, "read_rows") as read, self.assertRaises(ValueError):
                v5._predict(train, test, alias)
            read.assert_not_called()
            with patch.object(v5.solution, "read_rows", return_value=[]), \
                 patch.object(v5, "predict", return_value=[]), \
                 patch.object(v5.selector, "_validate_output", side_effect=[None, ValueError("changed")]) as guard, \
                 patch.object(v5.solution, "write_answer") as write, self.assertRaises(ValueError):
                v5._predict(train, test, output)
            self.assertEqual(guard.call_count, 2)
            write.assert_not_called()
            self.assertEqual(train.read_text(encoding="utf-8"), "synthetic train")
            self.assertEqual(test.read_text(encoding="utf-8"), "synthetic test")

    def test_actual_cli_with_temporary_synthetic_csv_and_constant_models(self):
        # Empty training exercises both real models' zero-class CPU paths; no stubs or GPU.
        rows = [row("007", "Бюджет 6,5 тыс рублей"), row("012", "Привет"),
                row("099", "Продам за 9900 рублей", side=True)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, test, output = root / "train.csv", root / "test.csv", root / "answer.csv"
            for path, data, fields in ((train, [], ["chat_id", "vertical", "payload", "target"]),
                                       (test, rows, ["chat_id", "vertical", "payload"])):
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(data)
            command = [sys.executable, "-B", "-m", "approaches.v5.v5", "predict",
                       "--train", str(train), "--test", str(test), "--output", str(output)]
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            result = subprocess.run(command, capture_output=True, timeout=60, env=environment)
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
            with output.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ["chat_id", "target_price"])
                self.assertEqual(list(reader), [{"chat_id": item["chat_id"], "target_price": "NONE"}
                                                for item in rows])


if __name__ == "__main__":
    unittest.main()
