"""Synthetic CPU-only coverage for v5 checkpoint persistence."""
import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from approaches.v1.prices import Candidate
from approaches.v5 import neural


class Tokenizer:
    cls_token_id, sep_token_id, mask_token_id = 1, 2, 3

    def encode(self, text, **kwargs):
        return [4 + ord(char) % 17 for char in text]


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1)
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList([torch.nn.Module()])
        self.encoder.layer[0].attention = torch.nn.Module()
        self.encoder.layer[0].attention.self = torch.nn.Module()
        self.encoder.layer[0].attention.self.query = torch.nn.Linear(1, 1, bias=False)

    def forward(self, input_ids, attention_mask, token_type_ids):
        return SimpleNamespace(last_hidden_state=self.encoder.layer[0].attention.self.query(
            input_ids.float().unsqueeze(-1) / 20))


def examples():
    row = {"vertical": "Goods", "payload": json.dumps([{"side": False, "text": "10 20"}]),
           "target": "10"}
    candidates = [Candidate("10", 0, 0, 2, 10., .5, ()),
                  Candidate("20", 0, 3, 5, 20., .5, ())]
    return row, candidates


@contextmanager
def cpu():
    real_tensor = torch.tensor

    def tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_tensor(*args, **kwargs)

    def runtime():
        torch.manual_seed(neural.SEED)
        return torch

    with ExitStack() as stack:
        for obj, name, kwargs in [
            (neural, "_runtime", {"side_effect": runtime}),
            (neural, "_load_base", {"side_effect": lambda _: (Tokenizer(), Encoder(), {})}),
            (torch.nn.Module, "cuda", {"lambda": True}),
            (torch, "tensor", {"side_effect": tensor}),
            (torch.cuda, "empty_cache", {}), (torch.cuda, "reset_peak_memory_stats", {}),
            (torch.cuda, "synchronize", {}), (torch.cuda, "max_memory_allocated", {"return_value": 0}),
            (torch.cuda, "max_memory_reserved", {"return_value": 0}),
            (torch.cuda, "get_device_name", {"return_value": "mock CPU"}),
        ]:
            if kwargs.pop("lambda", False):
                stack.enter_context(patch.object(obj, name, lambda self: self))
            else:
                stack.enter_context(patch.object(obj, name, **kwargs))
        yield


class NeuralCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "neural.safetensors"

    def test_training_roundtrip_no_fit_and_order(self):
        row, candidates = examples()
        held = [{"vertical": row["vertical"], "payload": row["payload"]}, row]
        groups = [[candidates[1], candidates[0]], []]
        with cpu():
            expected = neural.fit_predict([row], held, [candidates], groups)
            state = neural.train_checkpoint([row], [candidates], self.path)
            self.assertEqual(state, {"kind": "trained", "metadata_size": 35})
            saved = load_file(str(self.path))
            self.assertTrue(any(k.startswith("encoder.") for k in saved))
            self.assertTrue(any(k.startswith("head.") for k in saved))
            with patch.object(neural, "_fit_predict", side_effect=AssertionError("fit during inference")):
                actual = neural.predict_checkpoint(held, groups, self.path, state)
            self.assertEqual(actual, expected)
            self.assertEqual(actual[1], [])
            with self.assertRaises(FileExistsError):
                neural.train_checkpoint([row], [candidates], self.path)

    def test_constant_without_assets_or_file(self):
        row, candidates = examples()
        with patch.object(neural, "_runtime", side_effect=AssertionError("unexpected runtime")):
            state = neural.train_checkpoint([row], [[candidates[0]]], self.path)
            self.assertEqual(state, {"kind": "constant", "value": 1.0})
            self.assertEqual(neural.predict_checkpoint([row, row], [candidates, []], self.path, state),
                             [[1., 1.], []])
            self.assertEqual(neural.train_checkpoint([], [], self.path), {"kind": "constant", "value": 0.0})
        self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError):
            neural.predict_checkpoint([row], [candidates], self.path,
                                      {"kind": "constant", "value": float("nan")})
        with self.assertRaises(ValueError):
            neural.train_checkpoint([], [], self.directory / "other.safetensors")

    def check_bad_tensors_rejected(self, corruption):
        row, candidates = examples()
        with cpu():
            state = neural.train_checkpoint([row], [candidates], self.path)
            # Detach tensors from the file mapping before rewriting it on Windows.
            tensors = {name: tensor.clone() for name, tensor in load_file(str(self.path)).items()}
            key = "head.1.weight"
            if corruption == "missing":
                del tensors[key]
            elif corruption == "extra":
                tensors["extra"] = torch.zeros(1)
            elif corruption == "shape":
                tensors[key] = tensors[key][:-1].contiguous()
            elif corruption == "dtype":
                tensors[key] = tensors[key].double()
            else:
                tensors[key][0, 0] = float("nan")
            save_file(tensors, str(self.path))
            with self.assertRaises(ValueError):
                neural.predict_checkpoint([row], [candidates], self.path, state)

    def test_bad_tensors_missing(self):
        self.check_bad_tensors_rejected("missing")

    def test_bad_tensors_extra(self):
        self.check_bad_tensors_rejected("extra")

    def test_bad_tensors_shape(self):
        self.check_bad_tensors_rejected("shape")

    def test_bad_tensors_dtype(self):
        self.check_bad_tensors_rejected("dtype")

    def test_bad_tensors_nan(self):
        self.check_bad_tensors_rejected("nan")

    def test_invalid_manifest_and_alignment(self):
        for state in ({"kind": "trained", "metadata_size": True},
                      {"kind": "trained", "metadata_size": 34},
                      {"kind": "constant", "value": 2}, {}):
            with self.subTest(state=state), self.assertRaises(ValueError):
                neural.predict_checkpoint([], [], self.path, state)
        with self.assertRaises(ValueError):
            neural.predict_checkpoint([{}], [], self.path, {"kind": "constant", "value": 0})
