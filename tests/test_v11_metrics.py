"""CPU-only synthetic tests for V11 aggregate metrics."""

import json
import unittest

from approaches.v10 import v10
from approaches.v11 import v11_metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"vertical": "Services", "target": value,
             "chat_id": f"synthetic-{index}",
             "payload": json.dumps([{"side": False, "text": f"synthetic row {index}"}])}
            for index, value in enumerate(("10", "20", "NONE", "40", "50"))
        ]
        self.folds = [0, 1, 2, 3, 4]
        self.predictions = {
            "v5": ["10", "NONE", "30", "40", "50"],
            "services_only": ["10", "20", "NONE", "41", "50"],
            "general": ["NONE", "20", "30", "40", "NONE"],
            "adapted": ["10", "20", "NONE", "40", "51"],
        }
        self.clusters = v10._clusters(self.rows, list(range(len(self.rows))))

    def test_exact_metrics_comparisons_and_no_predictions_returned(self):
        result = v11_metrics.summarize(
            self.rows, self.folds, self.predictions, self.clusters)
        method = result["methods"]["services_only"]
        self.assertEqual((method["P"], method["T"], method["C"]), (4, 4, 3))
        self.assertEqual((method["FP"], method["FN"], method["wrong"]), (0, 0, 1))
        self.assertEqual(method["f1"], 0.75)
        self.assertEqual(method["precision"], 0.75)
        self.assertEqual(method["recall"], 0.75)
        self.assertEqual(method["vs_general"]["paired"],
                         {"fixes": 3, "regressions": 1, "changed": 4})
        self.assertEqual(len(method["vs_general"]["folds"]), 5)
        self.assertEqual(method["vs_general"]["delta_ci95"],
                         v10._bootstrap(self.rows,
                                        {"v5": self.predictions["general"],
                                         "measured": self.predictions["services_only"]},
                                        self.clusters)["measured"])
        self.assertEqual(result["bootstrap"]["samples"], 2000)
        self.assertNotIn("predictions", result)
        self.assertNotIn("synthetic-", repr(result))
        self.assertNotIn("synthetic row", repr(result))
        self.assertNotIn("rows", result)

    def test_rejects_misaligned_inputs_and_bad_cluster_partition(self):
        with self.assertRaises(ValueError):
            v11_metrics.summarize(self.rows, self.folds[:-1], self.predictions, self.clusters)
        with self.assertRaises(ValueError):
            v11_metrics.summarize(self.rows, self.folds,
                                  {**self.predictions, "adapted": ["10"]}, self.clusters)
        with self.assertRaises(ValueError):
            v11_metrics.summarize(self.rows, self.folds, self.predictions, [[0], [1]])


if __name__ == "__main__":
    unittest.main()
