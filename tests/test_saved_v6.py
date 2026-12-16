"""Synthetic contracts for independent V6 training and saved-model prediction."""

import csv
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


TRAIN_ROWS = [
    {"chat_id": "001", "vertical": "Goods", "payload": "[]", "target": "NONE"},
]
TEST_ROWS = [
    {"chat_id": "007", "vertical": "Goods", "payload": "[]", "target": "secret", "extra": "secret"},
    {"chat_id": "012", "vertical": "Services", "payload": "[]", "target": "secret", "extra": "secret"},
]


def write_rows(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class SavedV6ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train_path = self.root / "train.csv"
        self.test_path = self.root / "test.csv"
        self.model = self.root / "model"
        self.output = self.root / "answer.csv"
        write_rows(self.train_path, TRAIN_ROWS, list(TRAIN_ROWS[0]))
        write_rows(self.test_path, TEST_ROWS, list(TEST_ROWS[0]))

    def modules(self, entry):
        cli = importlib.import_module(entry)
        saved = importlib.import_module("approaches.v6.saved")
        return cli, saved

    def train_args(self):
        return ["--train", str(self.train_path), "--model", str(self.model)]

    def predict_args(self):
        return ["--test", str(self.test_path), "--model", str(self.model),
                "--output", str(self.output)]

    def assert_rejected(self, cli, args):
        try:
            result = cli.main(args)
        except SystemExit as exc:
            self.assertIsNotNone(exc.code)
            self.assertNotEqual(exc.code, 0)
        else:
            self.assertIsInstance(result, int)
            self.assertNotEqual(result, 0)

    def test_train_calls_saved_train_with_rows_and_path(self):
        cli, saved = self.modules("train")
        with patch.object(saved, "train") as train:
            self.assertEqual(cli.main(self.train_args()), 0)
        train.assert_called_once_with(TRAIN_ROWS, self.model)

    def test_predict_without_train_data_preserves_output_strings(self):
        cli, saved = self.modules("predict")
        self.train_path.unlink()
        with patch.object(saved, "predict", return_value=["12,5к", "NONE"]):
            self.assertEqual(cli.main(self.predict_args()), 0)
        with self.output.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, ["chat_id", "target_price"])
            self.assertEqual(list(reader), [
                {"chat_id": "007", "target_price": "12,5к"},
                {"chat_id": "012", "target_price": "NONE"},
            ])

    def test_predict_strips_held_targets_ids_and_extra_fields(self):
        cli, saved = self.modules("predict")
        with patch.object(saved, "predict", return_value=["NONE", "NONE"]) as predict:
            self.assertEqual(cli.main(self.predict_args()), 0)
        predict.assert_called_once_with(
            [{"vertical": row["vertical"], "payload": row["payload"]} for row in TEST_ROWS],
            self.model,
        )

    def test_train_defaults_are_relative_to_working_directory(self):
        cli, saved = self.modules("train")
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch.object(saved, "train") as train, patch("sys.argv", ["train.py"]):
                self.assertEqual(cli.main(), 0)
            train.assert_called_once()
            self.assertEqual(train.call_args.args[0], TRAIN_ROWS)
            self.assertIsInstance(train.call_args.args[1], Path)
            self.assertEqual(train.call_args.args[1].resolve(), self.root / "generated/v6/model")
        finally:
            os.chdir(previous)

    def test_predict_defaults_are_relative_to_working_directory(self):
        cli, saved = self.modules("predict")
        self.train_path.unlink()
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch.object(saved, "predict", return_value=["NONE", "NONE"]) as predict:
                with patch("sys.argv", ["predict.py"]):
                    self.assertEqual(cli.main(), 0)
            self.assertTrue(Path("generated/v6/answer.csv").is_file())
            self.assertIsInstance(predict.call_args.args[1], Path)
            self.assertEqual(predict.call_args.args[1].resolve(), self.root / "generated/v6/model")
        finally:
            os.chdir(previous)

    def test_existing_model_directory_rejected_before_training(self):
        cli, saved = self.modules("train")
        self.model.mkdir()
        with patch.object(saved, "train") as train:
            self.assert_rejected(cli, self.train_args())
        train.assert_not_called()

    def test_blank_train_target_rejected_before_training(self):
        cli, saved = self.modules("train")
        for value in ("", "   "):
            with self.subTest(value=value):
                write_rows(self.train_path, [{**TRAIN_ROWS[0], "target": value}], list(TRAIN_ROWS[0]))
                with patch.object(saved, "train") as train:
                    self.assert_rejected(cli, self.train_args())
                train.assert_not_called()

    def test_repeated_train_ids_are_passed_to_training_in_order(self):
        cli, saved = self.modules("train")
        rows = [
            {**TRAIN_ROWS[0], "payload": '[{"text":"first","side":true}]'},
            {**TRAIN_ROWS[0], "payload": '[{"text":"second","side":true}]', "target": "12"},
        ]
        write_rows(self.train_path, rows, list(TRAIN_ROWS[0]))
        with patch.object(saved, "train") as train:
            self.assertEqual(cli.main(self.train_args()), 0)
        train.assert_called_once_with(rows, self.model)

    def test_duplicate_prediction_ids_rejected_before_prediction(self):
        cli, saved = self.modules("predict")
        write_rows(self.test_path, [TEST_ROWS[0], TEST_ROWS[0]], list(TEST_ROWS[0]))
        with patch.object(saved, "predict") as predict:
            self.assert_rejected(cli, self.predict_args())
        predict.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_existing_output_rejected_before_prediction(self):
        cli, saved = self.modules("predict")
        self.output.write_text("existing", encoding="utf-8")
        with patch.object(saved, "predict") as predict:
            self.assert_rejected(cli, self.predict_args())
        predict.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing")

    def test_output_inside_model_bundle_rejected_before_prediction(self):
        cli, saved = self.modules("predict")
        bundled_output = self.model / "predictions.csv"
        args = ["--test", str(self.test_path), "--model", str(self.model),
                "--output", str(bundled_output)]
        with patch.object(saved, "predict") as predict:
            self.assert_rejected(cli, args)
        predict.assert_not_called()
        self.assertFalse(bundled_output.exists())

    def test_racing_output_creation_is_not_overwritten(self):
        cli, saved = self.modules("predict")

        def create_output(*args, **kwargs):
            self.output.write_text("racing writer", encoding="utf-8")
            return ["NONE", "NONE"]

        with patch.object(saved, "predict", side_effect=create_output) as predict:
            self.assert_rejected(cli, self.predict_args())
        predict.assert_called_once()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "racing writer")


if __name__ == "__main__":
    unittest.main()
