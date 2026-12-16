"""Synthetic V9 contracts, without model assets, training, or network access."""

import importlib
import json
import math
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from approaches.common import solution


def group(*texts):
    return [SimpleNamespace(text=text) for text in texts]


def synthetic_rows():
    rows = [
        {
            "chat_id": f"chat-{i}",
            "vertical": "Goods",
            "payload": json.dumps([{"side": False, "text": f"Offer {100 + i} rub"}]),
            "target": "NONE",
        }
        for i in range(10)
    ]
    rows.append({**rows[0], "chat_id": "other-id"})
    rows.append({**rows[1], "payload": json.dumps([{"side": False, "text": "Offer 999 rub"}])})
    return rows


class GoldTests(unittest.TestCase):
    def test_methods_are_frozen(self):
        from approaches.v9 import v9_model

        self.assertEqual(v9_model.METHODS, ("listwise", "aux", "interaction"))

    def test_gold_includes_all_exact_repeated_texts(self):
        from approaches.v9 import v9_model

        self.assertEqual(v9_model._gold(group("10", "10 ", "10", "20"), "10"), [1, 3])

    def test_none_supervision_is_null_index_for_nonempty_group(self):
        from approaches.v9 import v9_model

        self.assertEqual(v9_model._gold(group("10"), "NONE"), [0])

    def test_empty_group_has_no_supervision_even_for_none(self):
        from approaches.v9 import v9_model

        self.assertEqual(v9_model._gold([], "NONE"), [])

    def test_missing_positive_is_not_converted_to_none(self):
        from approaches.v9 import v9_model

        self.assertEqual(v9_model._gold(group("10"), "20"), [])


class LossTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch is unavailable")
        from approaches.v9 import v9_model

        self.torch = torch
        self.model = v9_model

    def logits(self):
        return self.torch.tensor([0.3, -0.5, 1.2, -0.7, 0.6],
                                 dtype=self.torch.float64, requires_grad=True)

    def test_listwise_marginal_nll_is_dialogue_mean(self):
        logits = self.logits()
        loss = self.model._loss(self.torch, logits, [2, 1], [[1, 2], [0]],
                                method="listwise")
        first = -math.log((math.exp(-0.5) + math.exp(1.2)) /
                          sum(math.exp(x) for x in (0.3, -0.5, 1.2)))
        second = -math.log(math.exp(-0.7) / (math.exp(-0.7) + math.exp(0.6)))
        self.assertAlmostEqual(loss.item(), (first + second) / 2, places=10)

    def test_listwise_backpropagates_correct_cpu_gradient(self):
        logits = self.logits()
        loss = self.model._loss(self.torch, logits, [2, 1], [[1, 2], [0]],
                                method="listwise")
        loss.backward()
        first = [math.exp(x) for x in (0.3, -0.5, 1.2)]
        second = [math.exp(x) for x in (-0.7, 0.6)]
        expected = [first[0] / sum(first) / 2]
        expected += [(x / sum(first) - x / sum(first[1:])) / 2 for x in first[1:]]
        expected += [(second[0] / sum(second) - 1) / 2, second[1] / sum(second) / 2]
        self.assertEqual(logits.grad.device.type, "cpu")
        for actual, wanted in zip(logits.grad.tolist(), expected):
            self.assertAlmostEqual(actual, wanted, places=10)

    def test_aux_adds_group_mean_multihot_bce_including_none(self):
        logits = self.logits()
        plain = self.model._loss(self.torch, logits, [2, 1], [[1, 2], [0]],
                                 method="listwise")
        aux = self.model._loss(self.torch, logits, [2, 1], [[1, 2], [0]], method="aux")
        def bce(x, target):
            return math.log1p(math.exp(x)) - target * x

        first = sum(bce(x, y) for x, y in zip((0.3, -0.5, 1.2), (0, 1, 1))) / 3
        second = sum(bce(x, y) for x, y in zip((-0.7, 0.6), (1, 0))) / 2
        self.assertAlmostEqual((aux - plain).item(), 0.25 * (first + second) / 2, places=10)
        aux.backward()
        self.assertTrue(self.torch.isfinite(logits.grad).all().item())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_interaction_uses_same_loss_as_listwise(self):
        logits = self.logits()
        args = (self.torch, logits, [2, 1], [[1, 2], [0]])
        plain = self.model._loss(*args, method="listwise")
        interaction = self.model._loss(*args, method="interaction")
        self.assertAlmostEqual(interaction.item(), plain.item(), places=10)


class PredictionTests(unittest.TestCase):
    def test_repeated_exact_text_probability_is_summed(self):
        from approaches.v9 import v9

        self.assertEqual(v9.predict_text("Goods", group("10", "20", "10"),
                                         [0.21, 0.35, 0.21]), "10")

    def test_tied_text_mass_prefers_first_occurrence(self):
        from approaches.v9 import v9

        self.assertEqual(v9.predict_text("Goods", group("20", "10"), [0.45, 0.45]), "20")

    def test_strict_vertical_thresholds(self):
        from approaches.v9 import v9

        for vertical, threshold in (("Services", 0.33), ("Goods", 0.40),
                                    ("Realty", 0.40), ("Transport", 0.40)):
            with self.subTest(vertical=vertical):
                self.assertEqual(v9.predict_text(vertical, group("10"), [threshold]), "NONE")
                self.assertEqual(v9.predict_text(vertical, group("10"),
                                                 [threshold + 0.00001]), "10")

    def test_empty_group_returns_none(self):
        from approaches.v9 import v9

        self.assertEqual(v9.predict_text("Goods", [], []), "NONE")

    def test_invalid_probability_vectors_are_rejected(self):
        from approaches.v9 import v9

        cases = ([0.2], [0.2, 0.3, 0.1], [float("nan"), 0.1],
                 [float("inf"), 0.1], [-0.01, 0.1], [0.6, 0.40002])
        for probs in cases:
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                v9.predict_text("Goods", group("10", "20"), probs)

    def test_probability_mass_tolerance_is_accepted(self):
        from approaches.v9 import v9

        self.assertEqual(v9.predict_text("Goods", group("10", "20"),
                                         [0.6, 0.400005]), "10")


class EvaluationTests(unittest.TestCase):
    def test_grouped_oof_model_boundary_and_aggregate(self):
        """Use empty cache and a zero-probability model; train labels may be visible."""
        from approaches.v9 import v9
        from approaches.v9 import v9_model

        rows = synthetic_rows()
        calls = []

        def fake_fit(train_rows, held_rows, train_candidates, candidates, *, method, seed=42):
            self.assertEqual(len(train_rows), len(train_candidates))
            self.assertEqual(len(held_rows), len(candidates))
            for row in train_rows:
                self.assertNotIn("chat_id", row)
            for row in held_rows:
                self.assertNotIn("chat_id", row)
                self.assertNotIn("target", row)
            train_payloads = {row["payload"] for row in train_rows}
            held_payloads = {row["payload"] for row in held_rows}
            self.assertFalse(train_payloads & held_payloads)
            train_ids = {row["chat_id"] for row in rows if row["payload"] in train_payloads}
            held_ids = {row["chat_id"] for row in rows if row["payload"] in held_payloads}
            self.assertFalse(train_ids & held_ids)
            calls.append((method, seed))
            return [[0.0] * len(candidate_group) for candidate_group in candidates]

        with patch.object(v9_model, "fit_predict", side_effect=fake_fit):
            result = v9.evaluate(rows, methods=("listwise",), seed=17, cache_dir=None)
        predictions = ["NONE"] * len(rows)
        self.assertEqual(result["listwise"]["predictions"], predictions)
        self.assertEqual(result["listwise"]["fold_ids"], solution.fold_ids(rows))
        self.assertEqual(result["listwise"]["aggregate"], solution.evaluate(rows, predictions))
        self.assertEqual(len(calls), len(set(solution.fold_ids(rows))))
        self.assertTrue(all(call == ("listwise", 17) for call in calls))


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch is unavailable")
        from approaches.v9 import v9_model

        self.torch = torch
        self.model_module = v9_model

    def test_microbatch_gradients_match_full_dialogue_mean(self):
        torch = self.torch
        sizes = [1, 2, 10000, 1, 3, 2]
        gold = [[1], [0], [1, 2], [], [2], [1, 2]]
        unit = [4, 2, 3, 0, 5, 1]
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        starts = [sum(size + 1 for size in sizes[:i]) for i in range(len(sizes))]
        model = torch.nn.Module()
        model.register_parameter("logits", torch.nn.Parameter(
            torch.linspace(-0.7, 0.9, sum(size + 1 for size in sizes), dtype=torch.float64)
        ))
        batches = []

        def fake_forward(torch_arg, model_arg, prepared, offsets_arg, sizes_arg, indices):
            self.assertIs(torch_arg, torch)
            self.assertIs(model_arg, model)
            self.assertEqual(offsets_arg, offsets)
            self.assertEqual(sizes_arg, sizes)
            batches.append(list(indices))
            return torch.cat([model.logits[starts[i]:starts[i] + sizes[i] + 1] for i in indices])

        reference = model.logits.detach().clone().requires_grad_()
        losses = []
        for i in unit:
            if gold[i]:
                values = reference[starts[i]:starts[i] + sizes[i] + 1]
                losses.append(torch.logsumexp(values, 0) - torch.logsumexp(values[gold[i]], 0))
        torch.stack(losses).mean().backward()
        with patch.object(self.model_module, "_forward", side_effect=fake_forward):
            result = self.model_module._accumulate(
                torch, model, object(), offsets, sizes, gold, unit, method="listwise"
            )
        self.assertIsNone(result)
        self.assertGreater(len(batches), 1)
        self.assertIn([2], batches)
        self.assertCountEqual([i for batch in batches for i in batch if gold[i]],
                              [i for i in unit if gold[i]])
        self.assertIsNotNone(model.logits.grad)
        self.assertTrue(torch.allclose(model.logits.grad, reference.grad, rtol=1e-8, atol=1e-10))

    def test_no_eligible_group_does_not_backward(self):
        torch = self.torch
        model = torch.nn.Linear(1, 1, dtype=torch.float64)

        def fake_forward(torch_arg, model_arg, prepared, offsets_arg, sizes_arg, indices):
            return model_arg.weight.flatten()[0].expand(sum(sizes_arg[i] + 1 for i in indices))

        with patch.object(self.model_module, "_forward", side_effect=fake_forward):
            result = self.model_module._accumulate(
                torch, model, object(), [0, 1], [1, 2], [[], []], [1, 0], method="listwise"
            )
        self.assertIsNone(result)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))


class CacheTests(unittest.TestCase):
    def run_evaluation(self, cache_dir, environment):
        from approaches.v9 import v9
        from approaches.v9 import v9_model

        calls = []

        def fake_fit(train_rows, rows, train_candidates, candidates, *, method, seed=42):
            calls.append((method, seed))
            return [[0.0] * len(candidate_group) for candidate_group in candidates]

        with (patch.object(v9, "_environment_fingerprint", return_value=environment),
              patch.object(v9_model, "fit_predict", side_effect=fake_fit)):
            result = v9.evaluate(synthetic_rows(), methods=("listwise",), seed=42,
                                 cache_dir=cache_dir)
        return result, calls

    def test_cache_hit_reuses_predictions_without_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            first, first_calls = self.run_evaluation(directory, "synthetic-environment-a")
            second, second_calls = self.run_evaluation(directory, "synthetic-environment-a")
        self.assertTrue(first_calls)
        self.assertEqual(second_calls, [])
        self.assertEqual(second, first)

    def test_environment_change_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            first, first_calls = self.run_evaluation(directory, "synthetic-environment-a")
            second, second_calls = self.run_evaluation(directory, "synthetic-environment-b")
        self.assertTrue(first_calls)
        self.assertEqual(len(second_calls), len(first_calls))
        self.assertEqual(second, first)

    def test_corrupted_cache_is_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            first, first_calls = self.run_evaluation(directory, "synthetic-environment-a")
            files = [path for path in Path(directory).rglob("*") if path.is_file()]
            self.assertTrue(files)
            for path in files:
                path.write_bytes(b"not a cache record")
            second, second_calls = self.run_evaluation(directory, "synthetic-environment-a")
        self.assertTrue(first_calls)
        self.assertEqual(len(second_calls), len(first_calls))
        self.assertEqual(second, first)


class RuntimeOrderTests(unittest.TestCase):
    def run_until_probe(self, runtime_error=None):
        import torch

        from approaches.v5 import neural
        from approaches.v5 import prepare_encoder

        v9 = importlib.import_module("approaches.v9.v9")
        v9_model = importlib.import_module("approaches.v9.v9_model")
        events = []

        class ProbeReached(Exception):
            pass

        def runtime():
            events.append("runtime")
            if runtime_error is not None:
                raise runtime_error
            return torch

        def probe(*args, **kwargs):
            events.append("identity probe")
            raise ProbeReached

        def cuda_value(value):
            def observed(*args, **kwargs):
                events.append("CUDA probe")
                return value
            return observed

        with ExitStack() as stack:
            stack.enter_context(patch.object(neural, "_runtime", side_effect=runtime))
            for name in ("check_directory", "verify_file", "validate_assets"):
                stack.enter_context(patch.object(prepare_encoder, name, side_effect=AssertionError(
                    "model assets must not be accessed"
                )))
            stack.enter_context(patch.object(v9_model, "fit_predict", side_effect=AssertionError(
                "model fitting must not start"
            )))
            for name in ("get_device_properties", "get_device_name", "get_device_capability",
                         "current_device"):
                stack.enter_context(patch.object(torch.cuda, name, side_effect=probe))
            for name, value in (("is_available", True), ("device_count", 1),
                                ("is_initialized", False)):
                stack.enter_context(patch.object(torch.cuda, name, side_effect=cuda_value(value)))
            stack.enter_context(patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError(
                "real GPU initialization is forbidden"
            )))
            expected = ProbeReached if runtime_error is None else RuntimeError
            with self.assertRaises(expected):
                v9.evaluate(synthetic_rows(), methods=("listwise",))
        return events

    def test_default_cache_runtime_precedes_cuda_identity_probe(self):
        events = self.run_until_probe()
        self.assertEqual(events[0], "runtime")
        self.assertIn("identity probe", events)

    def test_preflight_error_prevents_cuda_identity_probe(self):
        self.assertEqual(self.run_until_probe(RuntimeError("synthetic preflight")), ["runtime"])


class InteractionHeadTests(unittest.TestCase):
    def test_permutation_equivariance_and_cross_dialogue_isolation(self):
        """Score layout follows flat [NONE, occurrences...] per dialogue."""
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch is unavailable")
        from approaches.v9 import v9_model

        encoder = torch.nn.Module()
        encoder.config = SimpleNamespace(hidden_size=8)
        model = v9_model._model(torch, encoder, 3, method="interaction")
        model.eval()
        features = torch.arange(5 * 64, dtype=torch.float32).reshape(5, 64) / 100
        with torch.no_grad():
            scores = model.score(features, [3, 2])
            permuted = model.score(features[[2, 0, 1, 3, 4]], [3, 2])
            changed = features.clone()
            changed[3:] += 10
            isolated = model.score(changed, [3, 2])
        self.assertEqual(tuple(scores.shape), (7,))
        self.assertTrue(torch.allclose(permuted[:4], scores[[0, 3, 1, 2]], atol=1e-6))
        self.assertTrue(torch.allclose(permuted[4:], scores[4:], atol=1e-6))
        self.assertTrue(torch.allclose(isolated[:4], scores[:4], atol=1e-6))
