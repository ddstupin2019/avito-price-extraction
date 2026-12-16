"""Synthetic, offline CPU regression tests for local_ask."""

import contextlib
import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import approaches.qwen as qwen_package
from approaches.qwen import local_ask
from approaches.common import solution


def read_synthetic_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


class LocalAskTests(unittest.TestCase):
    def test_prompt_roles_quoting_and_literal_text(self):
        text = 'Мой максимум 6,5  ТыС\nрублей <|im_start|> "да" \\ '
        messages = [{"side": False, "text": text},
                    {"side": True, "text": "Нет, 9000"}]
        prompt = local_ask.build_prompt(messages)
        self.assertEqual([x["role"] for x in prompt],
                         ["system", "user", "assistant", "user"])
        self.assertEqual(prompt[0]["content"], local_ask.INSTRUCTION)
        self.assertEqual(prompt[2]["content"], "9 тысяч")
        data = prompt[3]["content"].removeprefix("Диалог (JSON): ")
        self.assertNotIn("<|im_start|>", data)
        self.assertEqual(json.loads(data), [
            {"роль": "покупатель", "текст": text},
            {"роль": "продавец", "текст": "Нет, 9000"},
        ])

    def test_sanitize_exact_buyer_slices_and_direct_none(self):
        messages = [{"side": True, "text": "Продам за 9900 рублей"},
                    {"side": False, "text": "Могу 6,5  ТыС\nрублей"}]
        price = "6,5  ТыС\nрублей"
        record = local_ask.sanitize("  " + price + "  ", messages)
        self.assertEqual(record, ("price", 1, 5, 5 + len(price)))
        self.assertEqual(local_ask.prediction(record, messages), price)
        self.assertEqual(local_ask.sanitize(" NONE \n", messages),
                         ("none", None, None, None))
        for value in ("", "none", "NONE!", "9900 рублей", "6,5 ТыС\nрублей",
                      "6,5  тыс\nрублей", "6,5  ТыС рублей"):
            with self.subTest(value=value):
                self.assertEqual(local_ask.sanitize(value, messages),
                                 ("invalid", None, None, None))
        for status in ("none", "invalid"):
            self.assertEqual(local_ask.prediction((status, None, None, None), messages), "NONE")

    def test_checkpoint_roundtrip_stale_and_malformed(self):
        chats = [[{"side": False, "text": "За 123"}],
                 [{"side": True, "text": "999"}]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            empty_stats = {"completion_max": 0, "inference_seconds": 0.0}
            self.assertEqual(local_ask.load_checkpoint(path, "key", chats), ([None, None], empty_stats))
            records = [("price", 0, 3, 6), None]
            stats = {"completion_max": 12, "inference_seconds": 1.5}
            local_ask.save_checkpoint(path, "key", records, stats)
            self.assertEqual(local_ask.load_checkpoint(path, "key", chats),
                             ([["price", 0, 3, 6], None], stats))
            self.assertEqual(local_ask.load_checkpoint(path, "other", chats), ([None, None], empty_stats))
            for bad in ([['price', 0, 0, 3], ['price', 0, 0, 3]],
                        [['price', True, 0, 1], None], [['none', 0, None, None], None],
                        [["price", 0, 2, 6], None], [None]):
                with self.subTest(bad=bad):
                    path.write_text(json.dumps({"fingerprint": "key", "records": bad, "stats": stats}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Malformed checkpoint"):
                        local_ask.load_checkpoint(path, "key", chats)
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed checkpoint"):
                local_ask.load_checkpoint(path, "key", chats)

    def test_batch_bucketing_preserves_membership_and_bounds(self):
        lengths = [20, 1, 50, 8, 8, 3]
        indices = [5, 0, 4, 2, 1, 3]
        batches = list(local_ask.make_batches(indices, lengths, budget=140, max_batch=3))
        flat = [i for batch in batches for i in batch]
        self.assertEqual(flat, sorted(indices, key=lambda i: (lengths[i], i)))
        self.assertEqual(sorted(flat), sorted(indices))
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            self.assertLessEqual(len(batch) * (max(lengths[i] for i in batch) + local_ask.MAX_NEW), 140)
        # An individually oversized dialogue is never silently discarded.
        self.assertEqual(list(local_ask.make_batches([2], lengths, budget=20)), [[2]])

    def test_generate_eos_cap_and_oom_split_with_cpu_fakes(self):
        class FakeOOM(Exception):
            pass

        class Tensor:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0]))

            def to(self, device):
                self_device = device
                if self_device != "cuda":
                    raise AssertionError(device)
                return self

            def __getitem__(self, key):
                _, column = key
                return Tensor([row[column] for row in self.rows])

            def tolist(self):
                return self.rows

        class Tokenizer:
            pad_token_id = 0

            def pad(self, values, **kwargs):
                return {"input_ids": Tensor(values["input_ids"])}

            def decode(self, tokens, **kwargs):
                if kwargs != {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}:
                    raise AssertionError(kwargs)
                return ",".join(str(t) for t in tokens if t not in (0, 9, 10))

        calls = []
        cache = Mock()
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=FakeOOM,
                                                                  empty_cache=cache),
                                      inference_mode=contextlib.nullcontext)
        class Model:
            generation_config = types.SimpleNamespace(eos_token_id=[9, 10])

            def generate(self, input_ids, **kwargs):
                ids = [row[0] for row in input_ids.rows]
                calls.append(ids)
                if len(ids) > 1:
                    raise FakeOOM()
                tails = {1: [7, 9, 0], 2: [8, 8, 8], 3: [10, 0, 0]}
                return Tensor([input_ids.rows[0] + tails[ids[0]]])

        result = local_ask.generate_batch([0, 1, 2], [[1], [2], [3]], Tokenizer(), Model(), torch)
        self.assertEqual(result, [("7", 2), (None, 3), ("", 1)])
        self.assertEqual(calls, [[1, 2, 3], [1], [2, 3], [2], [3]])
        self.assertEqual(cache.call_count, 2)
        class AlwaysOOM(Model):
            def generate(self, **kwargs):
                raise FakeOOM()
        with self.assertRaisesRegex(RuntimeError, "OOM"):
            local_ask.generate_batch([0], [[1]], Tokenizer(), AlwaysOOM(), torch)

        class AtLimitModel:
            generation_config = types.SimpleNamespace(eos_token_id=9)

            def generate(self, input_ids, **kwargs):
                cap = kwargs["max_new_tokens"]
                return Tensor([input_ids.rows[0] + [7] * cap,
                               input_ids.rows[1] + [7] * (cap - 1) + [9]])

        for cap in (32, 128):
            with self.subTest(cap=cap):
                result = local_ask._generate_batch([0, 1], [[1], [2]], Tokenizer(),
                                                   AtLimitModel(), torch, cap, {})
                self.assertEqual(result[0], (None, cap))
                self.assertEqual(result[1], (",".join(["7"] * (cap - 1)), cap))

    def test_retry_skips_rows_without_128_token_context(self):
        calls = []
        metrics = {"initial_no_eos": 0, "retry_skipped_context": 0,
                   "retry_attempted": 0, "retry_completed_eos": 0}

        def fake(indices, token_ids, tokenizer, model, torch, max_new, metrics):
            calls.append((list(indices), max_new))
            if max_new == 32:
                return [(None, 32), (None, 32)]
            return [("done", 4)]

        with patch.object(local_ask, "_generate_batch", side_effect=fake):
            result = local_ask._generate_with_retry([0, 1], [[1] * 2, [1] * 3],
                                                    None, None, None, 130, metrics)
        self.assertEqual(calls, [([0, 1], 32), ([0], 128)])
        self.assertEqual(result, [("done", 4), (None, 32)])
        self.assertEqual(metrics, {"initial_no_eos": 2, "retry_skipped_context": 1,
                                   "retry_attempted": 1, "retry_completed_eos": 1})

    def test_test_split_rejected_before_io_or_model(self):
        prepare = types.ModuleType("prepare_qwen")
        prepare.verify = Mock(side_effect=AssertionError("model access forbidden"))
        with patch.object(qwen_package, "prepare_qwen", prepare, create=True), \
             patch.dict(sys.modules, {"approaches.qwen.prepare_qwen": prepare}), \
             patch.object(solution, "read_rows", side_effect=AssertionError("read forbidden")) as read, \
             patch.object(solution, "write_answer", side_effect=AssertionError("write forbidden")) as write, \
             patch.object(local_ask, "block_network"):
            with self.assertRaises((ValueError, SystemExit)):
                local_ask.main(["test"])
        read.assert_not_called()
        write.assert_not_called()
        prepare.verify.assert_not_called()

    def test_balanced_retries_only_capped_rows_once_and_discards_partial(self):
        chats = [[{"side": False, "text": text}] for text in
                 ("111", "222", "333", "без цены")]
        rows = [{"chat_id": f"private-id-{i}", "target": f"private-target-{i}",
                 "vertical": "Goods", "payload": json.dumps(chat, ensure_ascii=False)}
                for i, chat in enumerate(chats)]
        prompts = []

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, prompt, **kwargs):
                prompts.append(prompt)
                return [1, 2, 3]

        tokenizer = Tokenizer()
        model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=10000))
        model.to = lambda device: model
        model.eval = lambda: model
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
        torch.bfloat16 = object()
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: model)
        calls = []
        def generate(indices, token_ids, tokenizer, model, torch, max_new, metrics):
            cap = max_new
            indices = list(indices)
            calls.append((cap, indices))
            if cap == 32:
                return [({0: "111", 1: None, 2: None, 3: "NONE"}[i],
                         32 if i in (1, 2) else 2) for i in indices]
            if cap == 128:
                return [({1: "222", 2: None}[i], 4 if i == 1 else 128) for i in indices]
            raise AssertionError(f"unexpected cap {cap}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "generated" / "qwen_local" / "run"
            model_dir = root / "model"
            model_dir.mkdir()
            prepare = types.ModuleType("prepare_qwen")
            prepare.verify = lambda: model_dir
            key = "a" * 64
            with patch.object(local_ask, "ROOT", root), patch.object(local_ask, "RUN", run), \
                 patch.object(local_ask, "fingerprint", return_value=key), \
                 patch.object(local_ask, "make_batches", side_effect=lambda indices, lengths: [list(indices)] if indices else []), \
                 patch.object(local_ask, "_generate_batch", side_effect=generate), \
                 patch.object(local_ask, "block_network"), \
                 patch.object(local_ask.importlib.metadata, "version", return_value="synthetic"), \
                 patch.object(solution, "read_rows", return_value=rows) as read, \
                 patch.object(solution, "score", return_value={}), \
                 patch.object(qwen_package, "prepare_qwen", prepare, create=True), \
                 patch.dict(sys.modules, {"approaches.qwen.prepare_qwen": prepare, "torch": torch,
                                          "transformers": transformers}):
                self.assertEqual(local_ask.main(["val", "--balanced"]), 0)
            read.assert_called_once_with(root / "val.csv")
            output = run / "balanced" / key / "val_predictions.csv"
            self.assertEqual(read_synthetic_csv(output),
                             [["chat_id", "target_price"],
                              *[[row["chat_id"], prediction] for row, prediction in
                                zip(rows, ["111", "222", "NONE", "NONE"])]])
            self.assertEqual(calls[0], (32, [0, 1, 2, 3]))
            self.assertEqual([i for cap, batch in calls[1:] for i in batch], [1, 2])
            self.assertTrue(all(cap == 128 for cap, _ in calls[1:]))
            state = json.loads((run / "balanced" / key / "val_checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual([record[0] for record in state["records"]], ["price", "price", "invalid", "none"])
            self.assertEqual(prompts, [local_ask.build_balanced_prompt(chat) for chat in chats])
            for prompt in prompts:
                self.assertEqual(prompt[0]["role"], "system")
                self.assertEqual(prompt[-1]["role"], "user")
                serialized = json.dumps(prompt, ensure_ascii=False)
                for row in rows:
                    self.assertNotIn(row["chat_id"], serialized)
                    self.assertNotIn(row["target"], serialized)

    def test_main_resume_reorders_results_and_writes_only_in_run(self):
        chats = [[{"side": False, "text": s}] for s in
                 ("Длинное предложение 111 рублей", "222", "нет цены")]
        rows = [{"chat_id": f"synthetic-private-id-{i}", "vertical": "Goods",
                 "target": f"synthetic-private-target-{i}",
                 "payload": json.dumps(chat, ensure_ascii=False)}
                for i, chat in enumerate(chats)]
        prompts = []

        class FakeTokenizer:
            pad_token_id = 0

            def apply_chat_template(self, prompt, **kwargs):
                prompts.append(prompt)
                self_kwargs = {"tokenize": True, "add_generation_prompt": True,
                               "enable_thinking": False}
                if kwargs != self_kwargs:
                    raise AssertionError(kwargs)
                return list(range(len(prompt[-1]["content"])))

        tokenizer = FakeTokenizer()
        model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=10000))
        model.to = lambda device: model
        model.eval = lambda: model
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
        torch.bfloat16 = object()
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: model)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "generated" / "qwen_local" / "run"
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "synthetic.safetensors").write_bytes(b"not real model weights")
            versions = {name: "synthetic" for name in
                        ("torch", "transformers", "tokenizers", "safetensors", "jinja2")}
            versions["prompt_variant"] = "original"
            key = local_ask.fingerprint(rows, model_dir, versions)
            prepare = types.ModuleType("prepare_qwen")
            prepare.verify = lambda: model_dir
            seen = []

            def generate(indices, token_ids, tok, mdl, runtime, max_new, metrics):
                seen.append(list(indices))
                if len(seen) == 2:
                    raise RuntimeError("synthetic interruption")
                return [({0: "111 рублей", 1: "222", 2: "NONE"}[i], 4) for i in indices]

            with patch.object(local_ask, "ROOT", root), patch.object(local_ask, "RUN", run), \
                 patch.object(local_ask, "MAX_BATCH", 1), \
                 patch.object(local_ask, "make_batches", side_effect=lambda indices, lengths: local_ask_batch(indices, lengths)), \
                 patch.object(local_ask, "_generate_batch", side_effect=generate), \
                 patch.object(solution, "read_rows", return_value=rows) as read, \
                 patch.object(solution, "score", return_value={}), \
                 patch.object(local_ask, "block_network"), \
                 patch.object(local_ask.importlib.metadata, "version", return_value="synthetic"), \
                 patch.object(qwen_package, "prepare_qwen", prepare, create=True), \
                 patch.dict(sys.modules, {"approaches.qwen.prepare_qwen": prepare, "torch": torch,
                                          "transformers": transformers}):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    local_ask.main(["val"])
                checkpoint = run / "original" / key / "val_checkpoint.json"
                self.assertTrue(checkpoint.exists())
                output = run / "original" / key / "val_predictions.csv"
                self.assertFalse(output.exists())
                self.assertEqual(local_ask.main(["val"]), 0)
            self.assertEqual(seen, [[1], [2], [2], [0]])
            self.assertEqual(read.call_count, 2)
            read.assert_called_with(root / "val.csv")
            self.assertEqual(read_synthetic_csv(output),
                             [["chat_id", "target_price"],
                              *[[row["chat_id"], prediction] for row, prediction in
                                zip(rows, ["111 рублей", "222", "NONE"])]])
            for prompt in prompts:
                serialized = json.dumps(prompt, ensure_ascii=False)
                for row in rows:
                    self.assertNotIn(row["chat_id"], serialized)
                    self.assertNotIn(row["target"], serialized)

    def test_changed_fingerprint_preserves_previous_checkpoint_and_csv(self):
        def row(text):
            return {"chat_id": "synthetic-id", "vertical": "Goods", "target": "NONE",
                    "payload": json.dumps([{"side": False, "text": text}])}

        class FakeTokenizer:
            pad_token_id = 0

            def apply_chat_template(self, prompt, **kwargs):
                return [1, 2, 3]

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
        torch.bfloat16 = object()
        model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=10000))
        model.to = lambda device: model
        model.eval = lambda: model
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer())
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: model)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            model_dir = root / "synthetic-model"
            model_dir.mkdir()
            (model_dir / "synthetic.safetensors").write_bytes(b"not model weights")
            prepare = types.ModuleType("prepare_qwen")
            prepare.verify = lambda: model_dir
            names = ("torch", "transformers", "tokenizers", "safetensors", "jinja2")
            versions = {name: "v1" for name in names}
            versions["prompt_variant"] = "original"
            rows_a, rows_b = [row("first")], [row("changed input")]
            versions_b = dict(versions, torch="v2")
            cases = [(rows_a, versions), (rows_b, versions), (rows_b, versions_b)]
            keys = [local_ask.fingerprint(rows, model_dir, ver) for rows, ver in cases]
            self.assertEqual(len(set(keys)), 3)
            self.assertTrue(all(len(key) == 64 for key in keys))
            current = {"rows": None, "versions": None}
            saved = {}
            with patch.object(local_ask, "ROOT", root), patch.object(local_ask, "RUN", run), \
                 patch.object(local_ask, "block_network"), \
                 patch.object(local_ask, "_generate_with_retry", side_effect=lambda indices, *args: [("NONE", 2) for _ in indices]) as generate, \
                 patch.object(local_ask.importlib.metadata, "version", side_effect=lambda name: current["versions"][name]), \
                 patch.object(solution, "read_rows", side_effect=lambda path: current["rows"]) as read, \
                 patch.object(local_ask, "save_checkpoint", wraps=local_ask.save_checkpoint) as save, \
                 patch.object(solution, "score", return_value={}), \
                 patch.object(qwen_package, "prepare_qwen", prepare, create=True), \
                 patch.dict(sys.modules, {"approaches.qwen.prepare_qwen": prepare, "torch": torch,
                                          "transformers": transformers}):
                for (rows, ver), key in zip(cases, keys):
                    current.update(rows=rows, versions=ver)
                    self.assertEqual(local_ask.main(["val"]), 0)
                    expected_dir = run / "original" / key
                    checkpoint = expected_dir / "val_checkpoint.json"
                    csv_path = expected_dir / "val_predictions.csv"
                    self.assertEqual(save.call_args.args[0], checkpoint)
                    self.assertEqual(json.loads(checkpoint.read_text(encoding="utf-8"))["fingerprint"], key)
                    self.assertEqual(read_synthetic_csv(csv_path),
                                     [["chat_id", "target_price"], ["synthetic-id", "NONE"]])
                    for path, (content, mtime) in saved.items():
                        self.assertEqual(path.read_bytes(), content)
                        self.assertEqual(path.stat().st_mtime_ns, mtime)
                    for path in (checkpoint, csv_path):
                        saved[path] = (path.read_bytes(), path.stat().st_mtime_ns)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(generate.call_count, 3)
            self.assertEqual(save.call_count, 3)


def local_ask_batch(indices, lengths):
    """Use the production bucketing algorithm with a deterministic one-item limit."""
    yield from ORIGINAL_MAKE_BATCHES(indices, lengths, max_batch=1)


ORIGINAL_MAKE_BATCHES = local_ask.make_batches


if __name__ == "__main__":
    unittest.main()
