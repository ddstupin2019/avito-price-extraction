"""Public asset-loader regressions: stdlib only, no installed assets, network or GPU.

After applying the loader fix and placing this file in repository tests/:
    python -B -m unittest discover -s tests -p test_v10_assets.py -v
Run from the repository root; import the real root module, not a staged loader.
"""

import hashlib
import io
import json
import pickle
import socket
import sys
import unittest
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from approaches.v10 import prepare_v10


class AssetTests(unittest.TestCase):
    def setUp(self):
        for owner, name in ((socket.socket, "connect"), (socket.socket, "connect_ex"),
                            (socket, "getaddrinfo"), (urllib.request.OpenerDirector, "open")):
            guard = patch.object(owner, name, side_effect=AssertionError("Network forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def test_verified_read_is_bounded_and_rejects_replaced_or_truncated_bytes(self):
        good = b"trusted bytes"
        digest = hashlib.sha256(good).hexdigest()
        for data in (good, b"X" + good[1:], good[:-1], good + b"!"):
            source = Mock(wraps=io.BytesIO(data))
            source.__enter__ = Mock(return_value=source)
            source.__exit__ = Mock(return_value=False)
            with self.subTest(data=data), patch.object(prepare_v10, "plain_path"), \
                    patch.object(Path, "open", return_value=source) as opened:
                if data == good:
                    self.assertEqual(prepare_v10.read_verified_file(Path("vocab.txt"), len(good), digest), good)
                else:
                    with self.assertRaises(ValueError):
                        prepare_v10.read_verified_file(Path("vocab.txt"), len(good), digest)
                opened.assert_called_once_with("rb")
                source.read.assert_called_once_with(len(good) + 1)

    def test_captured_snapshot_survives_path_swaps_but_new_capture_fails(self):
        blobs = {"config.json": b'{"hidden_size":4}', "vocab.txt": b"[UNK]\nhello\n",
                 "model.safetensors": b"toy safe bytes"}
        pins = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in blobs.items()}
        filesystem = dict(blobs)

        def opened(path, *args, **kwargs):
            return io.BytesIO(filesystem[path.name])

        with patch.object(prepare_v10, "FILES", pins), patch.object(prepare_v10, "check_directory"), \
                patch.object(prepare_v10, "plain_path"), patch.object(Path, "open", new=opened):
            captured = prepare_v10.read_verified_assets()
            filesystem.update(dict.fromkeys(blobs, b"hostile replacement"))
            self.assertEqual(dict(captured), blobs)
            self.assertTrue(all(type(data) is bytes for data in captured.values()))
            with self.assertRaises(TypeError):
                captured["config.json"] = b"changed"
            with self.assertRaises(ValueError):
                prepare_v10.read_verified_assets()

    def test_duplicate_config_and_invalid_safe_header_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare_v10.read_json({"config.json": b'{"hidden_size":4,"hidden_size":8}'}, "config.json")
        for raw in (b"", b"\x00" * 8, b"\xff" * 8):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                prepare_v10.safetensors_header(io.BytesIO(raw), len(raw))

    def test_download_urls_remain_pinned(self):
        for name in prepare_v10.FILES:
            prepare_v10.check_url(prepare_v10.BASE_URL + name)
        for url in (prepare_v10.BASE_URL + "pytorch_model.bin",
                    prepare_v10.BASE_URL.replace(prepare_v10.REVISION, "main") + "config.json",
                    "https://example.invalid/model.safetensors"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                prepare_v10.check_url(url)

    def test_tokenizer_uses_supplied_vocabulary_bytes_and_explicit_bert_pipeline(self):
        vocab = ("\n".join(["[PAD]", *(f"[unused{i}]" for i in range(1, 100)),
                            "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello"]) + "\n").encode()
        backend = SimpleNamespace()
        tokenizers = ModuleType("tokenizers")
        tokenizers.Tokenizer = Mock(return_value=backend)
        for group, method in (("models", "WordPiece"), ("normalizers", "BertNormalizer"),
                              ("pre_tokenizers", "BertPreTokenizer"), ("processors", "TemplateProcessing"),
                              ("decoders", "WordPiece")):
            setattr(tokenizers, group, SimpleNamespace(**{method: Mock()}))
        transformers = ModuleType("transformers")
        transformers.BertTokenizerFast = Mock()
        with patch.dict(sys.modules, {"tokenizers": tokenizers, "transformers": transformers}), \
                patch("builtins.open", side_effect=AssertionError("Vocabulary reopened")), \
                patch.object(Path, "open", side_effect=AssertionError("Vocabulary reopened")):
            result = prepare_v10.tokenizer_from_bytes(vocab)
        tokenizers.models.WordPiece.assert_called_once_with(
            {word: i for i, word in enumerate(vocab.decode().splitlines())}, unk_token="[UNK]")
        tokenizers.normalizers.BertNormalizer.assert_called_once_with(
            clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True)
        tokenizers.pre_tokenizers.BertPreTokenizer.assert_called_once_with()
        tokenizers.decoders.WordPiece.assert_called_once_with(prefix="##")
        tokenizers.processors.TemplateProcessing.assert_called_once_with(
            single="[CLS]:0 $A:0 [SEP]:0", pair="[CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1",
            special_tokens=[("[CLS]", 101), ("[SEP]", 102)])
        transformers.BertTokenizerFast.assert_called_once_with(
            tokenizer_object=backend, do_lower_case=True, model_max_length=512)
        self.assertIs(result, transformers.BertTokenizerFast.return_value)

    def load_mocked(self, loading=None):
        snapshot = MappingProxyType({"config.json": b'{"hidden_size":4,"vocab_size":6}',
                                     "vocab.txt": b"toy vocab", "model.safetensors": b"toy weights"})
        value = object()
        weights = {"bert.layer.weight": value}
        parameter = SimpleNamespace(dtype="float32", device=SimpleNamespace(type="cpu"), detach=lambda: value)
        encoder = SimpleNamespace(pooler=None, config=SimpleNamespace(pad_token_id=0),
                                  named_parameters=lambda: [("layer.weight", parameter)])
        torch = SimpleNamespace(float32="float32", equal=lambda a, b: a is b,
                                load=Mock(side_effect=AssertionError("Unpickling forbidden")))
        transformers = ModuleType("transformers")
        transformers.BertConfig = SimpleNamespace(from_dict=Mock(return_value=object()))
        transformers.BertModel = SimpleNamespace(from_pretrained=Mock(return_value=(encoder, loading or {})))
        safe = ModuleType("safetensors")
        safe.torch = ModuleType("safetensors.torch")
        safe.torch.load = Mock(return_value=weights)
        tokenizer = object()
        with ExitStack() as stack:
            for owner, name, kwargs in (
                (prepare_v10, "read_verified_assets", {"return_value": snapshot}),
                (prepare_v10, "_verify_snapshot", {"return_value": {}}),
                (prepare_v10, "tokenizer_from_bytes", {"return_value": tokenizer}),
                (Path, "open", {"side_effect": AssertionError("Asset path reopened")}),
                (pickle, "load", {"side_effect": AssertionError("Unpickling forbidden")}),
                (pickle, "loads", {"side_effect": AssertionError("Unpickling forbidden")}),
            ):
                stack.enter_context(patch.object(owner, name, **kwargs))
            stack.enter_context(patch("builtins.open", side_effect=AssertionError("Asset path reopened")))
            stack.enter_context(patch.dict(sys.modules, {
                "transformers": transformers, "safetensors": safe, "safetensors.torch": safe.torch}))
            result = prepare_v10.load_base(torch)
            prepare_v10.read_verified_assets.assert_called_once_with()
            prepare_v10._verify_snapshot.assert_called_once_with(snapshot)
            prepare_v10.tokenizer_from_bytes.assert_called_once_with(snapshot["vocab.txt"])
        transformers.BertConfig.from_dict.assert_called_once_with(json.loads(snapshot["config.json"]))
        safe.torch.load.assert_called_once_with(snapshot["model.safetensors"])
        transformers.BertModel.from_pretrained.assert_called_once_with(
            None, config=transformers.BertConfig.from_dict.return_value, state_dict=weights,
            local_files_only=True, trust_remote_code=False, token=False, use_safetensors=True,
            add_pooling_layer=False, attn_implementation="eager", output_loading_info=True)
        self.assertEqual(result, (tokenizer, encoder))

    def test_loader_consumes_only_captured_bytes_without_path_loading_or_pickle(self):
        self.load_mocked()

    def test_loader_rejects_incomplete_or_unexpected_model_state(self):
        for key in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load_mocked({key: ["not.a.pretraining.head"]})

    def test_failed_capture_prevents_any_model_loading(self):
        with patch.object(prepare_v10, "read_verified_assets", side_effect=ValueError("SHA-256 mismatch")), \
                patch.object(prepare_v10, "tokenizer_from_bytes") as tokenizer, self.assertRaises(ValueError):
            prepare_v10.load_base(SimpleNamespace())
        tokenizer.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
