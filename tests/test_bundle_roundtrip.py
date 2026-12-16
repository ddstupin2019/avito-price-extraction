"""CPU-only integration checks for the saved V6 bundle on synthetic rows."""

import csv
import gzip
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from approaches.common import solution
from approaches.v2 import selector
from approaches.v3 import boost, v3
from approaches.v4 import focus
from approaches.v5 import neural
from approaches.v6 import saved, v6, v6_base, v6_meta
import predict as predict_cli


def row(i, vertical, target=None):
    value = {"chat_id": str(i), "vertical": vertical,
             "payload": json.dumps([{"side": False, "text": "Предлагаю 100 рублей или 200 рублей " + chr(0x430 + i % 32) + chr(0x430 + i // 32)}], ensure_ascii=False)}
    if target is not None:
        value["target"] = target
    return value


def oof(rows, groups, folds, **kwargs):
    # Deterministic aligned stand-in only for expensive base OOF training.
    return {name: [[0.7 if j % 2 == 0 else 0.3 for j in range(len(g))]
                   for g in groups] for name in v6.BASE_NAMES}


def fake_train(rows, groups, path):
    path.write_bytes(b"synthetic checkpoint, never loaded")
    return {"kind": "trained", "metadata_size": 35}


def fake_predict(rows, groups, path, state):
    assert path.read_bytes() == b"synthetic checkpoint, never loaded"
    return [[0.6 if j % 2 == 0 else 0.4 for j in range(len(g))] for g in groups]


class BundleRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.model = cls.root / "model"
        cls.train = [row(i, ("Goods", "Services", "Realty", "Transport")[i % 4],
                         ("100 рублей", "200 рублей", "NONE")[i % 3]) for i in range(40)]
        cls.rows = [row(100, "Goods"), row(101, "Services"), row(102, "Realty"),
                    {"chat_id": "103", "vertical": "Transport", "payload": "[]"}]
        with patch.object(v6_base, "oof", side_effect=oof), \
             patch.object(neural, "train_checkpoint", side_effect=fake_train):
            saved.train(cls.train, cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_origins_folds_and_trained_components(self):
        root = Path(__file__).resolve().parents[1]
        for module, path in ((saved, "approaches/v6/saved.py"), (v6, "approaches/v6/v6.py"),
                             (boost, "approaches/v3/boost.py"), (focus, "approaches/v4/focus.py"),
                             (neural, "approaches/v5/neural.py"), (selector, "approaches/v2/selector.py")):
            self.assertEqual(Path(module.__file__).resolve(), root / path)
        self.assertEqual(set(solution.fold_ids(self.train)), set(range(5)))
        _, state = saved._verified(self.model)
        self.assertEqual(state["boost"]["kind"], "trained")
        self.assertEqual(state["neural"]["kind"], "trained")
        for name in ("logistic", "focus", "gate", "selector"):
            self.assertNotEqual(state[name].get("kind"), "constant", name)

    def test_legacy_equivalence_and_no_fit_on_apply(self):
        def real_bases(train, rows, train_groups, groups):
            model = selector._fit(train, v3._logistic_prepare(train, train_groups))
            return {"logistic": v3._probabilities(model, v3._logistic_prepare(rows, groups)),
                    "boost": boost.fit_predict(train, rows, train_groups, groups),
                    "focus": focus.fit_predict(train, rows, train_groups, groups),
                    "neural": fake_predict(rows, groups, self.model / "neural.safetensors", {})}

        with patch.object(v6_base, "oof", side_effect=oof), \
             patch.object(v6_base, "fit_predict", side_effect=real_bases):
            expected = v6.predict(self.train, self.rows, "hybrid")
        with ExitStack() as stack:
            stack.enter_context(patch.object(neural, "predict_checkpoint", side_effect=fake_predict))
            for module, name in ((selector, "_fit"), (focus, "fit_model"), (boost, "fit_model"),
                                 (focus, "_fit_prepared"), (v6_meta, "_fit"),
                                 (v6_meta, "fit_gate"), (neural, "train_checkpoint")):
                stack.enter_context(patch.object(module, name, side_effect=AssertionError("fit during apply")))
            actual = saved.predict(self.rows, self.model)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[-1], "NONE")
        for item, value in zip(self.rows, actual):
            self.assertTrue(value == "NONE" or value in item["payload"])

    def test_malformed_state_with_valid_checksum(self):
        state_path = self.model / "state.json.gz"
        manifest_path = self.model / "manifest.json"
        original_state = state_path.read_bytes()
        original_manifest = manifest_path.read_bytes()
        try:
            state = json.loads(gzip.decompress(original_state))
            state["gate"]["schema"] = 999
            state_path.write_bytes(gzip.compress(saved._json(state)))
            manifest = json.loads(original_manifest)
            manifest["inventory"]["state.json.gz"] = {
                "bytes": state_path.stat().st_size, "sha256": saved._hash(state_path)}
            manifest_path.write_bytes(saved._json(manifest))
            with patch.object(neural, "predict_checkpoint", side_effect=fake_predict):
                with self.assertRaises(ValueError):
                    saved.predict(self.rows, self.model)
        finally:
            state_path.write_bytes(original_state)
            manifest_path.write_bytes(original_manifest)

    def test_integrity_version_and_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            saved.train(self.train, self.model)
        manifest_path = self.model / "manifest.json"
        original = manifest_path.read_bytes()
        try:
            for key, value in (("schema", 99), ("recipe", "wrong"), ("environment", {})):
                with self.subTest(key=key):
                    manifest = json.loads(original)
                    manifest[key] = value
                    manifest_path.write_bytes(saved._json(manifest))
                    with self.assertRaises(ValueError):
                        saved.predict(self.rows, self.model)
            manifest_path.write_bytes(original)
            artifact = self.model / "neural.safetensors"
            data = artifact.read_bytes()
            try:
                artifact.write_bytes(b"x" * len(data))
                with self.assertRaises(ValueError):
                    saved.predict(self.rows, self.model)
            finally:
                artifact.write_bytes(data)
        finally:
            manifest_path.write_bytes(original)

    def test_actual_cli_output_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "test.csv", root / "answer.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["chat_id", "vertical", "payload"])
                writer.writeheader()
                writer.writerows(self.rows)
            args = ["--test", str(source), "--model", str(self.model), "--output", str(output)]
            with patch.object(neural, "predict_checkpoint", side_effect=fake_predict):
                self.assertEqual(predict_cli.main(args), 0)
                before = output.read_bytes()
                self.assertNotEqual(predict_cli.main(args), 0)
            self.assertEqual(output.read_bytes(), before)
            with output.open(encoding="utf-8", newline="") as handle:
                values = list(csv.DictReader(handle))
            self.assertEqual([x["chat_id"] for x in values], [x["chat_id"] for x in self.rows])
            self.assertTrue(all(set(x) == {"chat_id", "target_price"} for x in values))

    def test_constant_bundle(self):
        rows = [row(i, "Goods", "NONE") for i in range(10)]
        destination = self.root / "constant"
        with patch.object(v6_base, "oof", side_effect=oof), \
             patch.object(neural, "_runtime", side_effect=AssertionError("CUDA called")):
            saved.train(rows, destination)
            _, state = saved._verified(destination)
            self.assertEqual(state["boost"], {"kind": "constant", "value": 0.0})
            self.assertEqual(state["neural"], {"kind": "constant", "value": 0.0})
            self.assertFalse((destination / "boost.cbm").exists())
            self.assertFalse((destination / "neural.safetensors").exists())
            self.assertEqual(saved.predict(self.rows, destination), ["NONE"] * len(self.rows))


if __name__ == "__main__":
    unittest.main()
