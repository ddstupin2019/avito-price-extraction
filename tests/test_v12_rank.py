"""Synthetic tests: no data, other model fits, network, or GPU."""
import json
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np
from scipy.sparse import csr_matrix

from approaches.v1 import prices
from approaches.v6 import v6
from approaches.v9 import v9
from approaches.v12 import v12_rank as rank


def row(text, target="NONE"):
    return {"vertical": "Services", "target": target,
            "payload": json.dumps([{"side": False, "text": text}])}


class Protected(dict):
    def __getitem__(self, key):
        if key in ("target", "chat_id"):
            raise AssertionError("held label or ID read")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("target", "chat_id"):
            raise AssertionError("held label or ID read")
        return super().get(key, default)


class RankTests(unittest.TestCase):
    def test_cli_parses_before_work_and_no_args_runs(self):
        with mock.patch.object(rank, "low_priority") as priority, \
             mock.patch.object(rank.v12, "_read_training", return_value=[]) as read_training, \
             mock.patch.object(rank, "evaluate", return_value={"status": "synthetic"}) as evaluate:
            for args, code in ((["--help"], 0), (["--invalid"], 2), (["unexpected"], 2)):
                with self.subTest(args=args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exit_info:
                        rank.main(args)
                    self.assertEqual(exit_info.exception.code, code)
                    priority.assert_not_called()
                    read_training.assert_not_called()
                    evaluate.assert_not_called()
            with redirect_stdout(io.StringIO()) as output:
                rank.main([])
            priority.assert_called_once_with()
            read_training.assert_called_once_with()
            evaluate.assert_called_once_with([])
            self.assertEqual(json.loads(output.getvalue()), {"status": "synthetic"})

    def test_import_preserves_process_environment(self):
        code = ("import os; before = dict(os.environ); from approaches.v12 import v12_rank; "
                "assert dict(os.environ) == before")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, env=os.environ.copy())

    def test_low_priority_in_child_process(self):
        subprocess.run([sys.executable, "-B", "-c", "from approaches.v12 import v12_rank; v12_rank.low_priority()"],
                       check=True, env=os.environ.copy())

    def test_gradient_and_stability(self):
        matrix = csr_matrix([[0., 0.], [1., 2.], [0., 0.], [-1., 3.], [2., -1.]])
        starts = np.array([0, 2]); targets = np.array([1, 4])
        weights = np.array([0.3, -0.5])
        loss, grad = rank._objective(weights, matrix, starts, targets)
        for i in range(2):
            step = np.zeros(2); step[i] = 1e-6
            numeric = (rank._objective(weights + step, matrix, starts, targets)[0] -
                       rank._objective(weights - step, matrix, starts, targets)[0]) / 2e-6
            self.assertAlmostEqual(grad[i], numeric, places=7)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(np.isfinite(rank._objective(weights * 10000, matrix, starts, targets)[0]))

    def test_distinct_mean_and_none(self):
        c = prices.Candidate("100", 0, 0, 3, 100, 1.0)
        d = prices.Candidate("200", 0, 4, 7, 200, 1.0)
        matrix, starts, names = rank.Ranker._matrix(csr_matrix([[2.], [4.], [8.]]), [[c, c, d], []])
        self.assertEqual(starts.tolist(), [0, 3])
        self.assertEqual(names, [None, "100", "200", None])
        self.assertEqual(matrix.toarray().ravel().tolist(), [0, 3, 8, 0])

    def test_fit_held_no_label_and_repeat_mass(self):
        train = [row("готов заплатить 100 рублей", "100"), row("цена 200 рублей?", "NONE"),
                 row("готов заплатить 300 рублей", "300"), row("нет числа", "NONE"),
                 row("готов 400 рублей", "999")]
        groups = v6._groups(train)
        held = [row("готов заплатить 100 рублей и 100 рублей"), row("нет числа")]
        held_groups = v6._groups(held)
        self.assertGreaterEqual(len(held_groups[0]), 2)
        model = rank.Ranker().fit(train, groups)
        scores = model.predict([Protected(x) for x in held], held_groups)
        self.assertEqual([len(x) for x in scores], [len(x) for x in held_groups])
        self.assertTrue(0 < sum(scores[0]) < 1)
        self.assertEqual(scores[1], [])
        self.assertTrue(all(0 <= p <= 1 for p in scores[0]))

    def test_threshold_sums_repeated_text(self):
        c = prices.Candidate("100", 0, 0, 3, 100, 1.0)
        self.assertEqual(v9.predict_text("Services", [c, c], [0.165, 0.165]), "NONE")
        self.assertEqual(v9.predict_text("Services", [c, c], [0.17, 0.17]), "100")

    def test_empty_training_rejected(self):
        r = row("нет числа")
        with self.assertRaises(ValueError):
            rank.Ranker().fit([r], [[]])

    def test_non_services_rejected_even_without_candidates(self):
        r = row("нет числа")
        r["vertical"] = "Other"
        with self.assertRaises(ValueError):
            rank.Ranker().fit([r], [[]])


if __name__ == "__main__":
    unittest.main()
