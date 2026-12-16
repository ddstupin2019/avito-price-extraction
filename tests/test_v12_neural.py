"""Independent synthetic CPU-only tests of the V12 neural contracts."""

import copy
import json
import unittest
from contextlib import ExitStack, nullcontext
from unittest.mock import Mock, patch

import torch

from approaches.v1 import prices
from approaches.v12 import v12_neural as subject
from approaches.v9 import v9_model


def row(text, target=None):
    result = {"vertical": "Services", "payload": json.dumps([{"side": False, "text": text}])}
    if target is not None:
        result["target"] = target
    return result


def candidate(text, start=0, value=None):
    return prices.Candidate(text, 0, start, start + len(text),
                            float(text) if value is None else value, 0.73, ("budget",))


class GuardedRow(dict):
    def __init__(self, value, held=False):
        super().__init__(value)
        self.forbidden = {"id", "chat_id", "identifier"} | ({"target"} if held else set())

    def __getitem__(self, key):
        if key in self.forbidden:
            raise AssertionError(f"forbidden field read: {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self.forbidden:
            raise AssertionError(f"forbidden field read: {key}")
        return super().get(key, default)

    def __contains__(self, key):
        if key in self.forbidden:
            raise AssertionError(f"forbidden field checked: {key}")
        return super().__contains__(key)


class TinyChoice(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 1, bias=False)
        self.occurrence = torch.nn.Linear(1, 1, bias=False)
        self.none_logit = torch.nn.Parameter(torch.tensor(0.2))
        with torch.no_grad():
            self.encoder.weight.fill_(0.4)
            self.occurrence.weight.fill_(0.7)

    def encode(self, x):
        return self.encoder(x)

    def cuda(self):
        return self


class NeuralTests(unittest.TestCase):
    def test_masked_labels_are_original_and_numeric_metadata_and_offsets_survive(self):
        original = [row("quote 200 then 300", "200")]
        groups = [[candidate("200", 6), candidate("300", 15)]]
        held = [GuardedRow(row("offer 300"), held=True)]
        held_groups = [[candidate("300", 6)]]
        before = copy.deepcopy((original, groups, dict(held), held_groups))
        runtime = Mock()
        runtime.cuda.is_bf16_supported.return_value = True
        with patch.object(subject.neural, "_runtime", return_value=runtime), \
             patch.object(subject, "_bce_fit", return_value=[[0.37]]) as fit:
            result = subject.fit_predict(original, held, groups, held_groups,
                                         method="masked", seed=42)
        self.assertEqual(result, [[0.37]])
        args, kwargs = fit.call_args
        self.assertEqual(kwargs["labels"], [1, 0])
        self.assertEqual(json.loads(args[1][0]["payload"])[0]["text"], "quote 000 then 000")
        self.assertEqual([c.text for c in args[3][0]], ["000", "000"])
        for old, new in zip(groups[0], args[3][0]):
            self.assertEqual((new.index, new.start, new.end, new.value, new.confidence, new.reasons),
                             (old.index, old.start, old.end, old.value, old.confidence, old.reasons))
        self.assertEqual(json.loads(args[2][0]["payload"])[0]["text"], "offer 000")
        self.assertEqual((original, groups, dict(held), held_groups), before)

    def test_oversize_choice_forward_matches_unsplit_softmax_and_gradients(self):
        sizes = [2, subject.OCCURRENCE_BATCH + 3, 1]
        offsets = v9_model._offsets(sizes)
        data = torch.arange(sum(sizes), dtype=torch.float32).reshape(-1, 1) / 10
        actual_model, reference_model = TinyChoice(), TinyChoice()
        seen = []

        def batch(_torch, prepared, indexes):
            indices = list(indexes)
            seen.append(indices)
            return (prepared[indices],)

        with patch.object(subject.neural, "_batch", side_effect=batch):
            actual = subject._choice_forward(torch, actual_model, data, offsets, sizes, [1, 0, 2])
        expected = torch.cat([torch.cat((reference_model.none_logit.reshape(1),
                            reference_model.occurrence(reference_model.encode(
                                data[offsets[i]:offsets[i] + sizes[i]])).reshape(-1)))
                              for i in [1, 0, 2]])
        torch.testing.assert_close(actual, expected)
        self.assertEqual([len(x) for x in seen], [8, 3, 2, 1])
        ordered_sizes = [sizes[i] for i in [1, 0, 2]]
        gold = [[1, 3], [0], [1]]
        loss = v9_model._loss(torch, actual, ordered_sizes, gold, method="listwise")
        ref_loss = v9_model._loss(torch, expected, ordered_sizes, gold, method="listwise")
        loss.backward()
        ref_loss.backward()
        for actual_p, expected_p in zip(actual_model.parameters(), reference_model.parameters()):
            self.assertIsNotNone(actual_p.grad)
            torch.testing.assert_close(actual_p.grad, expected_p.grad)
        first = actual[:sizes[1] + 1].softmax(0)
        self.assertAlmostEqual(first.sum().item(), 1.0, places=6)
        self.assertGreater(first[0].item(), 0)
        self.assertLess(first[1:].sum().item(), 1)

    def test_choice_fit_filters_unreachable_and_empty_and_preserves_none_mass(self):
        train = [GuardedRow(row("200 200", "200")), GuardedRow(row("300", "999")),
                 GuardedRow(row("400", "NONE")), GuardedRow(row("empty", "NONE"))]
        train_groups = [[candidate("200"), candidate("200", 4)], [candidate("300")],
                        [candidate("400")], []]
        held = [GuardedRow(row("500 600", "hidden"), held=True),
                GuardedRow(row("empty", "hidden"), held=True)]
        held_groups = [[candidate("500"), candidate("600", 4)], []]
        prepared_calls, gold_calls = [], []
        encoder = Mock()
        encoder.embeddings.parameters.return_value = []
        tiny = TinyChoice()

        def prepare(rows, groups, tokenizer):
            prepared_calls.append((copy.deepcopy(rows), groups))
            return [(c.value / 1000, None, None, None, [0.0]) for group in groups for c in group]

        def batch(_torch, prepared, indexes):
            return (torch.tensor([[prepared[i][0]] for i in indexes]),)

        real_loss = v9_model._loss
        def loss(_torch, logits, sizes, gold, *, method):
            gold_calls.extend(zip(sizes, gold))
            return real_loss(_torch, logits, sizes, gold, method=method)

        class Optimizer:
            def __init__(self, groups, **kwargs):
                self.param_groups = groups
            def zero_grad(self, **kwargs):
                tiny.zero_grad()
            def step(self):
                pass

        with ExitStack() as stack:
            for obj, name, kwargs in [
                (subject.neural, "_runtime", {"return_value": torch}),
                (torch.cuda, "is_bf16_supported", {"return_value": True}),
                (torch.cuda, "empty_cache", {}),
                (torch, "autocast", {"side_effect": lambda **kw: nullcontext()}),
                (torch.optim, "AdamW", {"side_effect": Optimizer}),
                (subject.v11_model, "_seed", {}),
                (subject.prepare_v10, "load_base", {"return_value": (object(), encoder)}),
                (subject.neural, "_prepare", {"side_effect": prepare}),
                (subject.neural, "_batch", {"side_effect": batch}),
                (subject.v9_model, "_model", {"return_value": tiny}),
                (subject.v9_model, "_loss", {"side_effect": loss}),
            ]:
                stack.enter_context(patch.object(obj, name, **kwargs))
            result = subject.fit_predict(train, held, train_groups, held_groups,
                                         method="choice", seed=42)
        self.assertEqual(len(prepared_calls), 2)
        self.assertEqual(prepared_calls[0][1], [train_groups[0], train_groups[2]])
        self.assertEqual(prepared_calls[1][1], [held_groups[0]])
        self.assertEqual(set(prepared_calls[1][0][0]), {"payload", "vertical"})
        self.assertEqual(sorted(gold_calls), sorted([(2, [1, 2]), (1, [0])] * subject.EPOCHS))
        expected = torch.tensor([0.2, 0.5 * 0.4 * 0.7, 0.6 * 0.4 * 0.7]).softmax(0)
        self.assertEqual(result[1], [])
        for actual, value in zip(result[0], expected[1:].tolist()):
            self.assertAlmostEqual(actual, value, places=6)
        self.assertAlmostEqual(1 - sum(result[0]), expected[0].item(), places=6)

    def test_each_method_is_single_unblended_branch_with_no_id_or_held_target_reads(self):
        train = [GuardedRow(row("200", "200"))]
        held = [GuardedRow(row("300", "secret"), held=True)]
        train_groups, groups = [[candidate("200")]], [[candidate("300")]]
        runtime = Mock()
        runtime.cuda.is_bf16_supported.return_value = True
        for method in subject.METHODS:
            with self.subTest(method=method), \
                 patch.object(subject.neural, "_runtime", return_value=runtime), \
                 patch.object(subject, "_bce_fit", return_value=[[0.23]]) as bce, \
                 patch.object(subject, "_choice_fit", return_value=[[0.67]]) as choice:
                result = subject.fit_predict(train, held, train_groups, groups,
                                             method=method, seed=137)
                self.assertEqual(result, [[0.67 if method == "choice" else 0.23]])
                self.assertEqual(bce.call_count, int(method != "choice"))
                self.assertEqual(choice.call_count, int(method == "choice"))
                if method == "masked":
                    self.assertEqual(bce.call_args.kwargs["labels"], [1])

    def test_bce_and_masked_real_fit_boundaries_do_not_blend_or_leak(self):
        train = [GuardedRow(row("200 300", "200"))]
        held = [GuardedRow(row("300", "secret"), held=True)]
        train_groups = [[candidate("200"), candidate("300", 4)]]
        held_groups = [[candidate("300")]]
        for method in ("bce", "masked"):
            with self.subTest(method=method), ExitStack() as stack:
                runtime = Mock()
                runtime.cuda.is_bf16_supported.return_value = True
                encoder = Mock()
                encoder.embeddings.parameters.return_value = []
                model = Mock()
                model.cuda.return_value = model
                prepared = []

                def prepare(rows, groups, tokenizer):
                    # The mocked feature API explicitly reads only its allowed fields.
                    payloads = [(r["payload"], r["vertical"]) for r in rows]
                    prepared.append((payloads, groups, rows))
                    return [(0, 0, 0, 0, [0.0]) for g in groups for _ in g]

                for obj, name, kwargs in [
                    (subject.neural, "_runtime", {"return_value": runtime}),
                    (subject.v11_model, "_seed", {}),
                    (subject.prepare_v10, "load_base", {"return_value": (object(), encoder)}),
                    (subject.neural, "_prepare", {"side_effect": prepare}),
                    (subject.neural, "_model", {"return_value": model}),
                    (subject.v11_model, "_fit", {}),
                    (subject.v11_model, "_score", {"return_value": [[0.41]]}),
                    (subject, "_choice_fit", {"side_effect": AssertionError("unexpected blend")}),
                ]:
                    mocked = stack.enter_context(patch.object(obj, name, **kwargs))
                    if name == "_fit":
                        fit = mocked
                    if name == "_score":
                        score = mocked
                result = subject.fit_predict(train, held, train_groups, held_groups,
                                             method=method, seed=42)
                self.assertEqual(result, [[0.41]])
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(fit.call_args.args[3], [1, 0])
                self.assertEqual(score.call_count, 1)
                self.assertEqual(set(prepared[1][2][0]), {"payload", "vertical"})
                self.assertEqual(prepared[0][1][0][0].value, 200)
                self.assertEqual(prepared[0][1][0][1].value, 300)

    def test_choice_rejects_all_unreachable_positives_before_loading_model(self):
        train = [row("200", "300"), row("empty", "NONE")]
        with patch.object(subject.prepare_v10, "load_base", side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(ValueError, "reachable positive"):
                subject._choice_fit(torch, train, [row("400")],
                                    [[candidate("200")], []], [[candidate("400")]],
                                    seed=42, progress=None)


if __name__ == "__main__":
    unittest.main()
