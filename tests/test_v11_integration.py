"""Synthetic end-to-end V11 driver tests; no data files or accelerator required."""

import json
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from approaches.v1 import prices
from approaches.common import solution
from approaches.v10 import v10
from approaches.v11 import v11
from approaches.v11 import v11_model


def synthetic_rows():
    rows, groups, folds = [], [], []
    # Each fold contains Services and non-Services, with two candidates per row.
    for fold in range(5):
        for kind in ("Services", "Goods"):
            n = 1000 + len(rows) * 2
            text = f"Synthetic amount {n} or {n + 1}"
            rows.append({"chat_id": f"private-id-{n}", "vertical": kind,
                         "payload": json.dumps([{"side": False, "text": text}]),
                         "target": str(n)})
            group = []
            for value in (n, n + 1):
                s = str(value)
                start = text.index(s)
                group.append(prices.Candidate(s, 0, start, start + len(s), value, 1.0))
            groups.append(group)
            folds.append(fold)
    return rows, groups, folds


class SyntheticDriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.out = self.root / "out"
        self.rows, self.groups, self.folds = synthetic_rows()
        self.events = []
        self.models = []
        self.device = {"uuid_sha256": "1" * 64, "logical_device": 0,
                       "driver_version": "synthetic-driver-1"}
        self.base_fingerprint = "a" * 64
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        p = self.stack.enter_context
        p(patch.object(v11, "ROOT", self.root))
        p(patch.object(v11, "REPORT_DIR", self.out))
        p(patch.object(v11, "BASE_CACHE", self.root / "base"))
        p(patch.object(v11, "_offline"))
        p(patch.object(v11, "_sources", return_value={"synthetic": "source"}))
        p(patch.object(v11, "_runtime", side_effect=lambda: {
            "synthetic": "runtime", "device": dict(self.device)}))
        p(patch.object(v11, "_assets", return_value={"synthetic": "assets"}))
        p(patch.object(v11, "_progress"))
        p(patch.object(solution, "read_rows", side_effect=AssertionError("real data read")))
        p(patch.object(solution, "fold_ids", return_value=self.folds))
        p(patch.object(v11.v6, "_groups", return_value=self.groups))
        p(patch.object(v11, "_base_scores", side_effect=self.base_scores))
        p(patch.object(v11, "_base_identity", side_effect=lambda: nullcontext(
            {"fingerprint": self.base_fingerprint})))
        p(patch.object(v10, "BOOTSTRAP_SAMPLES", 5))

        # All hardware and heavyweight model boundaries are replaced. The real
        # fit_fold orchestration and driver/cache/metrics remain under test.
        cuda = SimpleNamespace(is_bf16_supported=lambda: True, empty_cache=lambda: None)
        torch = SimpleNamespace(cuda=cuda)
        p(patch.object(v11_model.neural, "_runtime", return_value=torch))
        p(patch.object(v11_model, "_seed", side_effect=lambda t, seed: self.events.append(("seed", seed))))
        p(patch.object(v11_model.prepare_v10, "load_base", side_effect=self.load_base))
        p(patch.object(v11_model.neural, "_prepare", side_effect=self.prepare))
        p(patch.object(v11_model.neural, "_model", side_effect=self.model))
        p(patch.object(v11_model, "_fit", side_effect=self.fit))
        p(patch.object(v11_model, "_score", side_effect=self.score))
        p(patch.object(v11_model.gc, "collect"))
        self.fit_fold = p(patch.object(v11_model, "fit_fold", wraps=v11_model.fit_fold))

    def base_scores(self, rows, groups, folds):
        self.assertEqual(folds, self.folds)
        return {name: [[0.7] * len(g) for g in groups] for name in v11.v6.BASE_NAMES}

    def load_base(self, torch):
        parameter = SimpleNamespace(requires_grad_=Mock())
        encoder = SimpleNamespace(embeddings=SimpleNamespace(parameters=lambda: [parameter]))
        return object(), encoder

    def prepare(self, rows, groups, tokenizer):
        # A training representation preserves row/group identity for assertions.
        self.events.append(("prepare", [dict(row) for row in rows], list(groups)))
        return [([1], row, candidate, None, [0.0])
                for row, group in zip(rows, groups) for candidate in group]

    def model(self, torch, encoder, size):
        model = SimpleNamespace(state="new")
        model.cuda = lambda: model
        self.models.append(model)
        return model

    def fit(self, torch, model, train, labels, **kwargs):
        self.events.append(("fit", model, list(train), list(labels), dict(kwargs)))
        model.state = kwargs["stage"]

    def score(self, torch, model, held, groups):
        self.events.append(("score", model, model.state, list(held), list(groups)))
        return [[0.8 if i == 0 else 0.2 for i in range(len(group))] for group in groups]

    def test_driver_full_folds_privacy_models_seeds_and_resume(self):
        with self.assertRaisesRegex(RuntimeError, "cache miss"):
            v11.evaluate(self.rows, cache_only=True)
        self.assertEqual(self.fit_fold.call_count, 0)
        report = v11.evaluate(self.rows)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(set(report["seeds"]), {"42", "137"})
        self.assertEqual(report["policy"]["seeds"], [42, 137])
        for result in report["seeds"].values():
            self.assertEqual(set(result["methods"]), {"v5", "general", "adapted", "services_only"})
        self.assertEqual(self.fit_fold.call_count, 10)
        self.assertEqual(len(self.models), 20)
        self.assertEqual(len({id(model) for model in self.models}), 20)
        calls = self.fit_fold.call_args_list
        for k, call in enumerate(calls):
            seed, fold = (42, 137)[k // 5], k % 5
            train, held, train_groups, held_groups = call.args
            train_indices = [i for i, f in enumerate(self.folds) if f != fold]
            held_indices = [i for i, f in enumerate(self.folds)
                            if f == fold and self.rows[i]["vertical"] == "Services"]
            self.assertEqual(call.kwargs["seed"], seed)
            self.assertTrue(callable(call.kwargs["progress"]))
            self.assertEqual(train, [v10._features([self.rows[i]], training=True)[0] for i in train_indices])
            self.assertEqual(held, [v10._features([self.rows[i]])[0] for i in held_indices])
            self.assertEqual(train_groups, [self.groups[i] for i in train_indices])
            self.assertEqual(held_groups, [self.groups[i] for i in held_indices])
            self.assertTrue(all(set(row) == {"payload", "vertical"} for row in held))
            self.assertTrue(all("chat_id" not in row for row in train))

        fits = [e for e in self.events if e[0] == "fit"]
        scores = [e for e in self.events if e[0] == "score"]
        self.assertEqual(len(fits), 30)
        self.assertEqual(len(scores), 30)
        self.assertEqual([e[1] for e in self.events if e[0] == "seed"],
                         [seed for seed in (42, 137) for _ in range(10)])
        for k in range(10):
            general, adapted, specialist = fits[k * 3:k * 3 + 3]
            gs, ads, ss = scores[k * 3:k * 3 + 3]
            seed = (42, 137)[k // 5]
            fold = k % 5
            train_indices = [i for i, f in enumerate(self.folds) if f != fold]
            service_indices = [i for i in train_indices if self.rows[i]["vertical"] == "Services"]
            for event, stage, epochs, scale in ((general, "general", 2, 1.0),
                                                 (adapted, "adapted", 1, 0.25),
                                                 (specialist, "services_only", 2, 1.0)):
                self.assertEqual({key: event[4][key] for key in ("stage", "seed", "epochs", "lr_scale")},
                                 {"stage": stage, "seed": seed, "epochs": epochs, "lr_scale": scale})
            self.assertIs(general[1], adapted[1])
            self.assertIsNot(general[1], specialist[1])
            self.assertEqual([(e[1], e[2]) for e in (gs, ads, ss)],
                             [(general[1], "general"), (general[1], "adapted"),
                              (specialist[1], "services_only")])
            self.assertLess(self.events.index(gs), self.events.index(adapted))
            for event, indices in ((general, train_indices), (adapted, service_indices),
                                   (specialist, service_indices)):
                expected_rows = [v10._features([self.rows[i]], training=True)[0] for i in indices]
                self.assertEqual([x[1] for x in event[2]], [r for r in expected_rows for _ in range(2)])
                self.assertEqual([x[2] for x in event[2]], [c for i in indices for c in self.groups[i]])
                self.assertEqual(event[3], [1, 0] * len(indices))
            for event in (gs, ads, ss):
                self.assertTrue(all(set(x[1]) == {"payload", "vertical"} for x in event[3]))

        paths = list(self.out.iterdir())
        self.assertEqual(len(paths), 10)
        before = {path.name: path.read_bytes() for path in paths}
        event_count = len(self.events)
        self.assertEqual(v11.evaluate(self.rows, cache_only=True), report)
        self.assertEqual(self.fit_fold.call_count, 10)
        self.assertEqual(len(self.events), event_count)
        self.assertEqual({path.name: path.read_bytes() for path in self.out.iterdir()}, before)

        # Missing cache must not trigger fitting in cache-only mode; normal resume
        # creates only the absent fold and leaves every existing byte untouched.
        missing = paths[-1]
        missing.unlink()
        with self.assertRaisesRegex(RuntimeError, "cache miss"):
            v11.evaluate(self.rows, cache_only=True)
        self.assertEqual(self.fit_fold.call_count, 10)
        self.assertEqual(v11.evaluate(self.rows), report)
        self.assertEqual(self.fit_fold.call_count, 11)
        self.assertEqual({path.name: path.read_bytes() for path in self.out.iterdir()}, before)

    def test_cache_integrity_and_exclusive_publication(self):
        v11.evaluate(self.rows)
        path = next(self.out.iterdir())
        original = path.read_bytes()
        saved = json.loads(original)
        v11._publish(path, original)
        self.assertEqual(path.read_bytes(), original)
        saved["probabilities"]["general"][0][0] = 0.123
        corrupt = v11._json(saved)
        path.write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, "checksum"):
            v11.evaluate(self.rows, cache_only=True)
        with self.assertRaisesRegex(ValueError, "checksum"):
            v11.evaluate(self.rows)
        self.assertEqual(path.read_bytes(), corrupt)
        self.assertEqual(self.fit_fold.call_count, 10)
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            v11._publish(path, original)
        self.assertEqual(path.read_bytes(), corrupt)
        # A valid checksum is not enough: metadata and probability shape are
        # independently checked instead of silently refitting or overwriting.
        for field in ("fold", "probabilities"):
            altered = json.loads(original)
            altered.pop("sha256")
            if field == "fold":
                altered["fold"] = (altered["fold"] + 1) % 5
            else:
                altered["probabilities"]["general"][0] = []
            altered["sha256"] = v11._digest(altered)
            contents = v11._json(altered)
            path.write_bytes(contents)
            with self.subTest(field=field), self.assertRaises(ValueError):
                v11.evaluate(self.rows, cache_only=True)
            self.assertEqual(path.read_bytes(), contents)
            self.assertEqual(self.fit_fold.call_count, 10)
        with self.assertRaisesRegex(ValueError, "Only direct"):
            v11._publish(self.root / "outside.json", b"no")
        self.assertFalse((self.root / "outside.json").exists())

    def test_device_or_driver_change_requires_new_cache(self):
        report = v11.evaluate(self.rows)
        self.assertEqual(v11.evaluate(self.rows, cache_only=True), report)
        original = {p.name: p.read_bytes() for p in self.out.iterdir()}
        for field, value in (("uuid_sha256", "2" * 64),
                             ("logical_device", 1),
                             ("driver_version", "synthetic-driver-2")):
            old = self.device[field]
            self.device[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "cache miss"):
                v11.evaluate(self.rows, cache_only=True)
            self.device[field] = old
            self.assertEqual(self.fit_fold.call_count, 10)
            self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, original)
            self.assertEqual(v11.evaluate(self.rows, cache_only=True), report)

    def test_singleton_fingerprint_change_requires_new_cache(self):
        report = v11.evaluate(self.rows)
        self.assertEqual(report["provenance"]["v6_base_fingerprint"], "a" * 64)
        self.assertEqual(v11.evaluate(self.rows, cache_only=True), report)
        original = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.base_fingerprint = "b" * 64
        with self.assertRaisesRegex(RuntimeError, "cache miss"):
            v11.evaluate(self.rows, cache_only=True)
        self.assertEqual(self.fit_fold.call_count, 10)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, original)
        self.base_fingerprint = "a" * 64
        self.assertEqual(v11.evaluate(self.rows, cache_only=True), report)


if __name__ == "__main__":
    unittest.main()
