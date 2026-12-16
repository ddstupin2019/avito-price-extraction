"""Synthetic CPU regressions for independently fitted V3/V4/V6 components."""

import json
import tempfile
import unittest
from pathlib import Path

from approaches.v1.prices import Candidate
from approaches.v3 import boost
from approaches.v4 import focus
from approaches.v6 import v6_meta


def _row(text, target=None):
    row = {"vertical": "Goods", "payload": json.dumps(
        [{"side": False, "text": text}], ensure_ascii=False)}
    if target is not None:
        row["target"] = target
    return row


class FittedBasesTests(unittest.TestCase):
    def setUp(self):
        self.train = [_row("100 200", "100"), _row("100 200", "200"),
                      _row("100 200", "100"), _row("100 200", "200")]
        self.rows = [_row("100 200"), _row("200 100")]
        # Candidate positions vary with the text; explicit groups keep source spans valid.
        self.train_groups = [[Candidate("100", 0, 0, 3, 100, .9, ("offer",)),
                              Candidate("200", 0, 4, 7, 200, .8, ("offer",))]
                             for _ in self.train]
        self.groups = [[Candidate("100", 0, 0, 3, 100, .9, ("offer",)),
                        Candidate("200", 0, 4, 7, 200, .8, ("offer",))],
                       [Candidate("200", 0, 0, 3, 200, .8, ("offer",)),
                        Candidate("100", 0, 4, 7, 100, .9, ("offer",))]]

    @staticmethod
    def assert_nested_close(test, left, right):
        test.assertEqual(list(map(len, left)), list(map(len, right)))
        for a_group, b_group in zip(left, right):
            for a, b in zip(a_group, b_group):
                test.assertAlmostEqual(a, b, places=7)

    def test_boost_fit_predict_and_native_cpu_roundtrip(self):
        model = boost.fit_model(self.train, self.train_groups)
        direct = boost.predict_model(model, self.rows, self.groups)
        legacy = boost.fit_predict(self.train, self.rows, self.train_groups, self.groups)
        self.assert_nested_close(self, direct, legacy)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.native"
            state = boost.save_model(model, path)
            self.assertEqual(state, {"kind": "trained"})
            self.assertTrue(path.is_file())
            restored = boost.load_model(path, state)
            self.assert_nested_close(self, direct,
                                     boost.predict_model(restored, self.rows, self.groups))
            constant_path = Path(directory) / "constant.cbm"
            constant = boost.fit_model([], [])
            constant_state = boost.save_model(constant, constant_path)
            self.assertEqual(constant_state, {"kind": "constant", "value": 0.0})
            self.assertFalse(constant_path.exists())
            self.assertEqual(boost.load_model(constant_path, constant_state), 0.0)
            self.assertEqual(boost.predict_model(0.0, self.rows, self.groups),
                             [[0.0, 0.0], [0.0, 0.0]])

    def test_focus_fit_predict_and_constant(self):
        model = focus.fit_model(self.train, self.train_groups)
        direct = focus.predict_model(model, self.rows, self.groups)
        legacy = focus.fit_predict(self.train, self.rows, self.train_groups, self.groups)
        self.assert_nested_close(self, direct, legacy)
        constant = focus.fit_model([], [])
        self.assertEqual(constant, 0.0)
        self.assertEqual(focus.predict_model(constant, self.rows, self.groups),
                         [[0.0, 0.0], [0.0, 0.0]])

    def test_v6_gate_fit_apply_equivalence(self):
        scores = {name: [[0.8, 0.2] if row["target"] == "100" else [0.2, 0.8]
                         for row in self.train]
                  for name in ("logistic", "boost", "focus", "neural")}
        prediction_scores = {name: [[0.8, 0.2], [0.2, 0.8]]
                             for name in scores}
        pair = v6_meta.fit_gate(self.train, self.train_groups, scores)
        actual = v6_meta.apply_gate(pair, self.rows, self.groups, prediction_scores)
        expected = v6_meta.predict("gate", self.train, self.train_groups, scores,
                                   self.rows, self.groups, prediction_scores)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
