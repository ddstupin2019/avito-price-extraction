"""Synthetic, CPU-only contract tests for paired V10 validation predictions."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from approaches.common import solution
from approaches.v6 import v6_base
from approaches.v10 import v10_model
from approaches.v10 import v10_validate


def make_row(identifier, text, *, vertical="Services", target="NONE"):
    return {
        "chat_id": identifier,
        "vertical": vertical,
        "target": target,
        "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False),
    }


class ProtectedHeldRow(dict):
    """Fail if inference tries to inspect a held label or identifier."""

    def __getitem__(self, key):
        if key in {"target", "chat_id", "id"}:
            raise AssertionError(f"held target/identifier accessed: {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in {"target", "chat_id", "id"}:
            raise AssertionError(f"held target/identifier accessed: {key}")
        return super().get(key, default)


class V10ValidationPairTests(unittest.TestCase):
    def test_pair_is_v5_services_control_and_changes_only_neural(self):
        train_rows = [
            make_row("train-a", "Куплю услугу за 1000 рублей", target="1000"),
            make_row("train-b", "Предлагаю услугу за 2000 рублей", target="NONE"),
        ]
        rows = [
            ProtectedHeldRow(make_row("held-a", "Куплю услугу за 3000 рублей",
                                      vertical="Services", target="poison")),
            ProtectedHeldRow(make_row("held-b", "Товар стоит 4000 рублей",
                                      vertical="Goods", target="poison")),
            ProtectedHeldRow(make_row("held-c", "Продам вещь за 5000 рублей",
                                      vertical="Goods", target="poison")),
        ]
        cache_dir = Path("synthetic-cache-never-created")

        # All model work is mocked: this test must never load a dataset, fit a
        # real model, initialize a runtime, or use a GPU.
        base_probabilities = {
            "logistic": [[0.0], [0.0], [0.0]],
            "boost": [[0.0], [0.0], [0.0]],
            "focus": [[0.0], [0.0], [0.0]],
            "neural": [[1.0], [1.0], [1.0]],
        }
        strong_probabilities = [[0.0]]
        base_call = []
        strong_call = []

        def fake_base(train, held, train_candidates, held_candidates):
            base_call.append((train, held, train_candidates, held_candidates))
            return {name: [list(values) for values in rows_]
                    for name, rows_ in base_probabilities.items()}

        def fake_oof(train, train_candidates, folds, *, cache_dir):
            return {name: [[0.5] * len(group) for group in train_candidates]
                    for name in base_probabilities}

        def fake_strong(train, held, train_candidates, held_candidates, **kwargs):
            strong_call.append((train, held, train_candidates, held_candidates, kwargs))
            return [list(values) for values in strong_probabilities]

        with (patch.object(solution, "read_rows",
                           side_effect=AssertionError("must not read any dataset")),
              patch.object(v10_validate.v6, "_modules", return_value=(v6_base, object())),
              patch.object(v6_base, "oof", side_effect=fake_oof),
              patch.object(v6_base, "fit_predict", side_effect=fake_base),
              patch.object(v10_validate.v6, "_predict_meta", return_value=["NONE"] * len(rows)),
              patch.object(v10_model, "fit_predict", side_effect=fake_strong)):
            hybrid, strong_hybrid = v10_validate.predict_pair(
                train_rows, rows, cache_dir=cache_dir
            )

        self.assertEqual(len(base_call), 1)
        self.assertEqual(len(strong_call), 1)
        base_train, base_held, _, _ = base_call[0]
        strong_train, strong_held, _, _, _ = strong_call[0]

        # Labels remain available for training. IDs are removed from every
        # model input; held targets are removed before either inference call.
        self.assertEqual(len(base_train), len(train_rows))
        self.assertTrue(all("target" in row for row in base_train))
        self.assertEqual([row["target"] for row in base_train],
                         [row["target"] for row in train_rows])
        self.assertTrue(all("chat_id" not in row for row in base_train))
        self.assertEqual(strong_train, base_train)
        self.assertTrue(all("target" not in row for row in base_held))
        self.assertTrue(all("chat_id" not in row for row in base_held))
        self.assertEqual(strong_held, [base_held[0]])
        self.assertTrue(all(set(row) <= {"payload", "vertical", "target"}
                            for row in base_train))
        self.assertTrue(all(set(row) <= {"payload", "vertical"}
                            for row in base_held))

        # The strong variant is an ablation/replacement of the neural base,
        # not a reweighting or replacement of any other V5 component.
        self.assertEqual(hybrid[1:], strong_hybrid[1:])
        self.assertNotEqual(hybrid[0], strong_hybrid[0])
        self.assertEqual(hybrid[0], base_call[0][3][0][0].text)
        self.assertEqual(strong_hybrid[0], "NONE")

    def test_report_excludes_id_or_normalized_payload_overlap(self):
        train_rows = [
            make_row("shared-id", "training-only 1111"),
            make_row("payload-owner", "shared-payload 2222"),
        ]
        rows = [
            make_row("shared-id", "different-payload 3333"),
            make_row("new-id", "shared-payload 2222"),
            make_row("clean-id", "clean validation 4444", vertical="Goods"),
        ]

        report = v10_validate._report(train_rows, rows, ["NONE"] * 3, ["NONE"] * 3)

        self.assertEqual(report["overlap"], {
            "excluded": 2,
            "clean_rows": 1,
            "rule": "exclude train ID OR normalized-payload overlap",
        })
        self.assertEqual(report["full"]["rows"], 3)
        self.assertEqual(report["overlap_clean"]["rows"], 1)
        self.assertEqual(report["overlap_clean"]["nonservices"], {
            "compared": 1, "changed": 0, "unchanged": True,
        })
        self.assertEqual(report["overlap_clean"]["services_paired"]["rows"], 0)
        self.assertEqual(report["overlap_clean"]["methods"]["hybrid"]["scores"]["Goods"], 0.0)

if __name__ == "__main__":
    unittest.main()
