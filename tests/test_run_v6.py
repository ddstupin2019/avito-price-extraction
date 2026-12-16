"""Synthetic contracts for the V6 CSV entry point; no model fitting or data files."""

import csv
import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from approaches.v6 import v6

GENERATED = Path(__file__).resolve().parents[1] / "generated"
PAYLOAD = json.dumps([{"side": False, "text": 'За 12,5к, "да"'}], ensure_ascii=False)
TRAIN = [{"chat_id": "001", "vertical": "Goods", "payload": PAYLOAD, "target": "NONE"}]
TEST = [
    {"chat_id": "007", "vertical": "Goods", "payload": PAYLOAD, "target": "leak"},
    {"chat_id": "012", "vertical": "Services", "payload": "[]", "target": "leak"},
]


def write_rows(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class RunV6ContractTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("run_v6")
        GENERATED.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=GENERATED, prefix="test run v6 ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = self.root / "input files" / "training.csv"
        self.test = self.root / "input files" / "inference.csv"
        self.output = self.root / "output files" / "answer.csv"
        self.fields = ["chat_id", "vertical", "payload", "target"]
        write_rows(self.train, TRAIN, self.fields)
        write_rows(self.test, TEST, self.fields)
        self.predict = self.enterContext(patch.object(v6, "predict", return_value=["12,5к", "NONE"]))

    def args(self, output=None):
        return ["--train", str(self.train), "--test", str(self.test),
                "--output", str(output or self.output)]

    def assert_rejected(self, args):
        try:
            result = self.module.main(args)
        except SystemExit as exc:
            self.assertNotEqual(exc.code, 0)
            self.assertIsNotNone(exc.code)
        else:
            self.assertIsInstance(result, int)
            self.assertNotEqual(result, 0)

    def test_explicit_paths_round_trip_ids_none_and_comma(self):
        self.assertEqual(self.module.main(self.args()), 0)
        with self.output.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, ["chat_id", "target_price"])
            self.assertEqual(list(reader), [
                {"chat_id": "007", "target_price": "12,5к"},
                {"chat_id": "012", "target_price": "NONE"},
            ])

    def test_predict_receives_training_and_only_payload_vertical(self):
        self.assertEqual(self.module.main(self.args()), 0)
        self.predict.assert_called_once_with(
            TRAIN,
            [{"vertical": row["vertical"], "payload": row["payload"]} for row in TEST],
            method="hybrid",
        )

    def test_defaults_are_relative_to_working_directory(self):
        write_rows(self.root / "train.csv", TRAIN, self.fields)
        write_rows(self.root / "test.csv", TEST, self.fields)
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch("sys.argv", ["run_v6"]):
                self.assertEqual(self.module.main(), 0)
        finally:
            os.chdir(previous)
        self.assertTrue((self.root / "generated" / "v6" / "answer.csv").is_file())
        self.predict.assert_called_once()

    def test_existing_destination_is_unchanged_and_predict_is_not_called(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_text("existing", encoding="utf-8")
        self.assert_rejected(self.args())
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing")
        self.predict.assert_not_called()

    def test_destination_created_during_fit_is_not_overwritten(self):
        def create_destination(*args, **kwargs):
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text("created during fit", encoding="utf-8")
            return ["12,5к", "NONE"]

        self.predict.side_effect = create_destination
        self.assert_rejected(self.args())
        self.predict.assert_called_once()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "created during fit")

    def test_input_collisions_are_rejected_before_predict(self):
        for path in (self.train, self.test):
            with self.subTest(path=path):
                before = path.read_bytes()
                self.assert_rejected(self.args(path))
                self.assertEqual(path.read_bytes(), before)
                self.predict.assert_not_called()

    def test_duplicate_test_ids_are_rejected_before_predict(self):
        write_rows(self.test, [TEST[0], TEST[0]], self.fields)
        self.assert_rejected(self.args())
        self.predict.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_blank_training_target_is_rejected_before_predict(self):
        for target in ("", "   "):
            with self.subTest(target=target):
                write_rows(self.train, [{**TRAIN[0], "target": target}], self.fields)
                self.assert_rejected(self.args())
                self.predict.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_missing_training_target_is_rejected_before_predict(self):
        fields = ["chat_id", "vertical", "payload"]
        write_rows(self.train, [{key: TRAIN[0][key] for key in fields}], fields)
        self.assert_rejected(self.args())
        self.predict.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
