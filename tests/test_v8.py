"""Synthetic CPU-only regressions for the direct extractive V8 contract."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from approaches.v8 import v8
from approaches.v8 import v8_data
from approaches.v8 import v8_model


class CharTokenizer:
    """One token per Unicode code point, with exact Python string offsets."""

    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0
    model_max_length = 512
    is_fast = True

    def __call__(self, text, **kwargs):
        ids = [ord(c) + 1000 for c in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        if kwargs.get("add_special_tokens", True):
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        if kwargs.get("truncation") and kwargs.get("max_length"):
            ids = ids[:kwargs["max_length"]]
            offsets = offsets[:kwargs["max_length"]]
        result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        return result

    def encode(self, text, add_special_tokens=False, **kwargs):
        return self(text, add_special_tokens=add_special_tokens, **kwargs)["input_ids"]


class SpecialTokenizer(CharTokenizer):
    """Reserved spellings are single tokens; ₽ is an ordinary unknown glyph."""

    unk_token_id = 1
    mask_token_id = 4
    special_map = {"[UNK]": 1, "[MASK]": 4, "[CLS]": 101,
                   "[SEP]": 102, "<reserved>": 777}
    all_special_tokens = list(special_map)
    all_special_ids = list(special_map.values())
    unk_token = "[UNK]"
    mask_token = "[MASK]"
    cls_token = "[CLS]"
    sep_token = "[SEP]"

    def convert_ids_to_tokens(self, ids):
        inverse = {v: k for k, v in self.special_map.items()}
        if isinstance(ids, int):
            return inverse.get(ids, "ordinary")
        return [inverse.get(i, "ordinary") for i in ids]

    def __call__(self, text, **kwargs):
        ids, offsets = [], []
        pos = 0
        while pos < len(text):
            marker = next((s for s in self.special_map if text.startswith(s, pos)), None)
            end = pos + (len(marker) if marker else 1)
            ids.append(self.special_map[marker] if marker else
                       self.unk_token_id if text[pos] == "₽" else ord(text[pos]) + 1000)
            offsets.append((pos, end))
            pos = end
        if kwargs.get("add_special_tokens", True):
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        return result


def item(messages, target="NONE"):
    return {"payload": json.dumps(messages, ensure_ascii=False), "vertical": "Goods",
            "target": target, "chat_id": "do-not-use"}


def msg(text, seller=False):
    return {"side": seller, "text": text}


class ProtectedRow(dict):
    def __getitem__(self, key):
        if key in ("target", "chat_id", "id", "ID"):
            raise AssertionError("held-out label or identifier accessed")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("target", "chat_id", "id", "ID"):
            raise AssertionError("held-out label or identifier accessed")
        return super().get(key, default)

    def __contains__(self, key):
        if key in ("target", "chat_id", "id", "ID"):
            raise AssertionError("held-out label or identifier checked")
        return super().__contains__(key)


def token_for(window, message, position):
    return next(i for i, offset in enumerate(window.offsets)
                if offset is not None and offset[0] == message
                and offset[1] <= position < offset[2])


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer()

    def test_offsets_gold_repeated_exact_and_unicode(self):
        text = "😀 Цена  12,50 ₽; снова 12,50 ₽!"
        messages = [msg("Продавец: 12,50 ₽", True), msg(text)]
        windows = v8_data.build_windows(item(messages, "12,50 ₽"), self.tokenizer, labeled=True)
        self.assertTrue(windows)
        found = set()
        for w in windows:
            self.assertIsInstance(w.ids, list)
            self.assertIsInstance(w.segments, list)
            self.assertEqual(len(w.ids), len(w.segments))
            self.assertEqual(len(w.ids), len(w.offsets))
            self.assertEqual(w.ids[0], self.tokenizer.cls_token_id)
            self.assertIsNone(w.offsets[0])
            for offset in w.offsets:
                if offset is not None:
                    mi, start, end = offset
                    self.assertEqual(mi, 1)
                    self.assertTrue(0 <= start < end <= len(text))
            for start, end in w.gold:
                self.assertEqual(v8_data.extract(messages, w, start, end), "12,50 ₽")
                found.add(w.offsets[start][1])
        self.assertEqual(found, {text.index("12,50 ₽"), text.rindex("12,50 ₽")})

    def test_heldout_secrets_and_none_vs_unreachable(self):
        messages = [msg("ЦЕНА  10,50 ₽")]
        held = ProtectedRow(item(messages, "poison"))
        self.assertTrue(v8_data.build_windows(held, self.tokenizer, labeled=False))
        negative = v8_data.build_windows(item(messages), self.tokenizer, labeled=True)
        self.assertTrue(negative)
        self.assertTrue(all(not w.gold for w in negative))
        self.assertEqual(v8_data.build_windows(item(messages, "missing"), self.tokenizer, labeled=True), [])
        seller_only = [msg("10,50 ₽", True), msg("привет")]
        self.assertEqual(v8_data.build_windows(item(seller_only, "10,50 ₽"), self.tokenizer, labeled=True), [])

    def test_all_standalone_occurrences_exclude_numeric_fragments(self):
        messages = [msg("100; 10; 210; 10")]
        windows = v8_data.build_windows(item(messages, "10"), self.tokenizer, labeled=True)
        starts = {w.offsets[i][1] for w in windows for i, j in w.gold
                  if v8_data.extract(messages, w, i, j) == "10"}
        self.assertEqual(starts, {5, 14})
        fragments = item([msg("100; 210")], "10")
        self.assertEqual(v8_data.build_windows(fragments, self.tokenizer, labeled=True), [])
        protected = ProtectedRow(fragments)
        unlabeled = v8_data.build_windows(protected, self.tokenizer, labeled=False)
        self.assertTrue(unlabeled)
        self.assertTrue(all(not w.gold for w in unlabeled))
        self.assertEqual({offset[1] for w in unlabeled for offset in w.offsets if offset},
                         set(range(len("100; 210"))))

    def test_long_dialogue_reaches_late_positive(self):
        text = "x" * 1400 + "😀 12,50 ₽ конец"
        messages = [msg(text)]
        windows = v8_data.build_windows(item(messages, "12,50 ₽"), self.tokenizer, labeled=True)
        self.assertTrue(windows)
        self.assertTrue(any(v8_data.extract(messages, w, i, j) == "12,50 ₽"
                            for w in windows for i, j in w.gold))

    def test_extract_exact_and_invalid(self):
        messages = [msg("😀 ПрИвЕт  12,50 ₽!"), msg("seller", True), msg("Другая цена")]
        windows = v8_data.build_windows(item(messages), self.tokenizer)
        w = next(w for w in windows if any(o and o[0] == 0 for o in w.offsets))
        text = messages[0]["text"]
        start = token_for(w, 0, text.index("ПрИвЕт"))
        end = token_for(w, 0, text.index("₽"))
        self.assertEqual(v8_data.extract(messages, w, start, end), "ПрИвЕт  12,50 ₽")
        for i, j in ((0, 0), (end, start), (-1, end), (start, len(w.ids))):
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                v8_data.extract(messages, w, i, j)
        for other in (k for k, o in enumerate(w.offsets) if o and o[0] == 2):
            with self.assertRaises(ValueError):
                v8_data.extract(messages, w, start, other)
            break

    def test_max_span_tokens_boundary(self):
        messages = [msg("a" * 30)]
        w = v8_data.build_windows(item(messages), self.tokenizer)[0]
        first = token_for(w, 0, 0)
        last_legal = token_for(w, 0, 23)
        too_long = token_for(w, 0, 24)
        self.assertEqual(v8_data.MAX_SPAN, 24)
        self.assertEqual(v8_data.extract(messages, w, first, last_legal), "a" * 24)
        with self.assertRaises(ValueError):
            v8_data.extract(messages, w, first, too_long)

    def test_natural_unknown_is_eligible_but_literal_specials_are_not(self):
        tokenizer = SpecialTokenizer()
        messages = [msg("Цена 12 ₽")]
        windows = v8_data.build_windows(item(messages, "12 ₽"), tokenizer, labeled=True)
        self.assertTrue(windows)
        w = next(w for w in windows if w.gold)
        currency = token_for(w, 0, messages[0]["text"].index("₽"))
        self.assertEqual(w.ids[currency], tokenizer.unk_token_id)
        self.assertTrue(any(v8_data.extract(messages, w, i, j) == "12 ₽"
                            for i, j in w.gold))

        for marker, token_id in tokenizer.special_map.items():
            with self.subTest(marker=marker):
                text = "a" + marker + "b"
                messages = [msg(text)]
                unlabelled = v8_data.build_windows(item(messages), tokenizer)
                w = unlabelled[0]
                a = token_for(w, 0, 0)
                b = token_for(w, 0, len(text) - 1)
                marked = [i for i, token in enumerate(w.ids)
                          if token == token_id and a < i < b and w.offsets[i] is None]
                self.assertTrue(marked)
                self.assertEqual(v8_data.build_windows(item(messages, marker), tokenizer, labeled=True), [])
                self.assertEqual(v8_data.build_windows(item(messages, text), tokenizer, labeled=True), [])
                with self.assertRaises(ValueError):
                    v8_data.extract(messages, w, a, b)


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.messages = [msg("ab"), msg("seller", True), msg("cd")]
        self.w = v8_data.build_windows(item(self.messages), CharTokenizer())[0]

    def test_mask_and_order_and_cross_message(self):
        w = self.w
        a = token_for(w, 0, 0)
        b = token_for(w, 0, 1)
        c = token_for(w, 2, 0)
        starts = [-100.] * len(w.ids)
        ends = [-100.] * len(w.ids)
        starts[0] = ends[0] = 0.
        starts[a], ends[b] = 8., 7.
        starts[c], ends[c] = 1., 10.
        # A cross-message combination scores 18, but must never win.
        hidden = next(i for i, o in enumerate(w.offsets) if i and o is None)
        starts[hidden] = ends[hidden] = 100.
        result = v8_model.decode(w, starts, ends)
        self.assertIsNotNone(result)
        i, j, margin = result
        self.assertEqual((i, j), (a, b))
        self.assertTrue(math.isfinite(float(margin)))
        self.assertEqual(v8_data.extract(self.messages, w, i, j), "ab")

    def test_decode_does_not_select_overlong_pair(self):
        messages = [msg("a" * 30)]
        w = v8_data.build_windows(item(messages), CharTokenizer())[0]
        first = token_for(w, 0, 0)
        last = token_for(w, 0, 24)
        starts, ends = [-100.] * len(w.ids), [-100.] * len(w.ids)
        starts[0] = ends[0] = 0.
        starts[first], ends[last] = 20., 20.
        result = v8_model.decode(w, starts, ends)
        if result is not None:
            i, j, _ = result
            self.assertLessEqual(j - i + 1, 24)
            v8_data.extract(messages, w, i, j)

    def test_decode_uses_offsets_not_token_id(self):
        w = v8_data.Window([101, 1, 777], [0, 0, 0],
                           [None, (0, 0, 1), None], [])
        result = v8_model.decode(w, [0., 5., 100.], [0., 6., 100.])
        self.assertIsNotNone(result)
        self.assertEqual(result[:2], (1, 1))
        self.assertEqual(v8_data.extract([msg("₽")], w, *result[:2]), "₽")

    def test_null_and_presence_change_margin_or_abstain(self):
        w = self.w
        a = token_for(w, 0, 0)
        start = [-100.] * len(w.ids)
        end = [-100.] * len(w.ids)
        start[0] = end[0] = 0.
        start[a] = end[a] = 4.
        baseline = v8_model.decode(w, start, end)
        self.assertIsNotNone(baseline)
        null_start, null_end = list(start), list(end)
        null_start[0] = null_end[0] = 20.
        null_result = v8_model.decode(w, null_start, null_end)
        self.assertTrue(null_result is None or null_result[2] < baseline[2])
        positive = v8_model.decode(w, start, end, presence_logit=10.)
        negative = v8_model.decode(w, start, end, presence_logit=-10.)
        self.assertIsNotNone(positive)
        self.assertTrue(negative is None or negative[2] < positive[2])


class LossTests(unittest.TestCase):
    def test_unknown_id_with_source_offset_is_trainable(self):
        import torch

        w = v8_data.Window([101, 1, 777], [0, 0, 0],
                           [None, (0, 0, 1), None], [(1, 1)])
        _, _, _, legal = v8_model._batch(torch, [w], 0, "cpu")
        self.assertEqual(legal.tolist(), [[True, True, False]])
        starts = torch.zeros((1, 3), requires_grad=True)
        ends = torch.zeros((1, 3), requires_grad=True)
        loss = v8_model._loss(torch, starts, ends, None, legal, [w], "qa")
        self.assertAlmostEqual(float(loss[0]), math.log(4), places=6)
        loss.sum().backward()
        self.assertLess(float(starts.grad[0, 1]), 0.)
        self.assertEqual(float(starts.grad[0, 2]), 0.)

    def test_padding_and_seller_mask_paired_marginal_and_gradients(self):
        import torch

        positive = SimpleNamespace(ids=[101, 5, 6, 7], segments=[0, 0, 0, 0],
                                   offsets=[None, (0, 0, 1), None, (0, 1, 2)],
                                   gold=[(1, 1), (3, 3)])
        negative = SimpleNamespace(ids=[101, 5], segments=[0, 0],
                                   offsets=[None, (0, 0, 1)], gold=[])
        ids, attention, segments, legal = v8_model._batch(torch, [positive, negative], 0, "cpu")
        self.assertEqual(ids.tolist(), [[101, 5, 6, 7], [101, 5, 0, 0]])
        self.assertEqual(attention.tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])
        self.assertEqual(legal.tolist(), [[True, True, False, True], [True, True, False, False]])
        self.assertEqual(segments.shape, ids.shape)
        starts = torch.zeros((2, 4), dtype=torch.float64, requires_grad=True)
        ends = torch.zeros((2, 4), dtype=torch.float64, requires_grad=True)
        loss = v8_model._loss(torch, starts, ends, None, legal, [positive, negative], "qa")
        self.assertAlmostEqual(float(loss[0]), -math.log(2 / 9))
        self.assertAlmostEqual(float(loss[1]), -math.log(1 / 4))
        loss.sum().backward()
        self.assertEqual(float(starts.grad[0, 2]), 0.)
        self.assertEqual(float(ends.grad[0, 2]), 0.)
        self.assertEqual(float(starts.grad[1, 2]), 0.)
        self.assertTrue(bool(torch.isfinite(starts.grad).all()))

    def test_joint_presence_loss_and_gradients(self):
        import torch

        windows = [SimpleNamespace(ids=[101, 2], segments=[0, 0],
                                   offsets=[None, (0, 0, 1)], gold=[(1, 1)]),
                   SimpleNamespace(ids=[101, 2], segments=[0, 0],
                                   offsets=[None, (0, 0, 1)], gold=[])]
        _, _, _, legal = v8_model._batch(torch, windows, 0, "cpu")
        starts = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
        ends = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
        presence = torch.tensor([2., -1.], dtype=torch.float64, requires_grad=True)
        loss = v8_model._loss(torch, starts, ends, presence, legal, windows, "joint")
        self.assertAlmostEqual(float(loss[0]), .4 * math.log(4) + .2 * math.log1p(math.exp(-2)))
        self.assertAlmostEqual(float(loss[1]), .4 * math.log(4) + .2 * math.log1p(math.exp(-1)))
        loss.sum().backward()
        self.assertLess(float(presence.grad[0]), 0.)
        self.assertGreater(float(presence.grad[1]), 0.)


class FoldCacheTests(unittest.TestCase):
    @staticmethod
    def rows():
        rows = []
        for i in range(18):
            text = "x" * (i + 1) + "|V%02d" % i
            row = item([msg(text)], "V%02d" % i if i % 2 else "NONE")
            row["chat_id"] = "id%d" % i
            rows.append(row)
        # ID link 0--1, and normalized payload link 1--2, transitively.
        rows[1]["chat_id"] = rows[0]["chat_id"]
        rows[2]["payload"] = rows[1]["payload"]
        return rows

    @staticmethod
    def expected_record(row, train, method):
        text = json.loads(row["payload"])[0]["text"]
        start = text.index("|") + 1
        train_code = sum(sum(map(ord, r["target"])) for r in train) % 97
        margin = 1.0 + train_code / 100 + len(text) / 1000 + (0.25 if method == "joint" else 0)
        return [0, start, len(text), margin]

    def test_cold_warm_stale_shifted_index_and_grouped_holdout(self):
        rows = self.rows()
        folds = v8.solution.fold_ids(rows)
        self.assertEqual(len(set(folds[:3])), 1)
        self.assertEqual(set(folds), set(range(5)))
        current = [rows]
        calls = []

        def fake_fit(train, held, *, method, progress=None):
            active = current[0]
            assigned = v8.solution.fold_ids(active)
            self.assertTrue(all(set(r) == {"payload", "vertical", "target"} for r in train))
            self.assertTrue(all(set(r) == {"payload", "vertical"} for r in held))
            # Probe even a guarded view of each actual prediction input.
            for row in held:
                guarded = ProtectedRow(row)
                self.assertTrue(v8_data.build_windows(guarded, CharTokenizer()))
            training = lambda r: {k: r[k] for k in ("payload", "vertical", "target")}
            prediction = lambda r: {k: r[k] for k in ("payload", "vertical")}
            matches = [f for f in range(5)
                       if train == [training(r) for r, fold in zip(active, assigned) if fold != f]
                       and held == [prediction(r) for r, fold in zip(active, assigned) if fold == f]]
            self.assertEqual(len(matches), 1)
            f = matches[0]
            held_ids = {r["chat_id"] for r, fold in zip(active, assigned) if fold == f}
            train_ids = {r["chat_id"] for r, fold in zip(active, assigned) if fold != f}
            self.assertTrue(held_ids.isdisjoint(train_ids))
            self.assertTrue({r["payload"] for r in train}.isdisjoint(r["payload"] for r in held))
            calls.append((method, f))
            return [self.expected_record(row, train, method) for row in held]

        def verify(output, active):
            assigned = v8.solution.fold_ids(active)
            for method in ("qa", "joint"):
                expected = []
                for row, fold in zip(active, assigned):
                    train = [r for r, f in zip(active, assigned) if f != fold]
                    expected.append(self.expected_record(row, train, method))
                self.assertEqual(output[method]["fold_ids"], assigned)
                self.assertEqual(output[method]["oof_records"], expected)
                self.assertEqual(output[method]["predictions"], [
                    json.loads(row["payload"])[0]["text"].split("|")[1] for row in active])

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(v8, "_asset_fingerprint", return_value="synthetic"), \
             patch.object(v8, "_dependency_versions", return_value={"synthetic": "1"}), \
             patch.object(v8_model, "fit_predict", side_effect=fake_fit):
            root = Path(directory)
            cold = v8.evaluate(rows, cache_dir=root)
            verify(cold, rows)
            self.assertEqual(len(calls), 10)
            self.assertEqual(v8.evaluate(rows, cache_dir=root), cold)
            self.assertEqual(len(calls), 10)

            pair = next((a, b) for a in range(5) for b in range(a + 1, 5)
                        if folds.count(a) == folds.count(b))
            paths = [root / ("qa_fold_%d.json" % f) for f in pair]
            contents = [p.read_bytes() for p in paths]
            self.assertNotEqual(contents[0], contents[1])
            paths[0].write_bytes(contents[1])
            paths[1].write_bytes(contents[0])
            self.assertEqual(v8.evaluate(rows, cache_dir=root), cold)
            self.assertEqual(calls[-2:], [("qa", f) for f in pair])
            self.assertEqual(len(calls), 12)
            self.assertEqual(v8.evaluate(rows, cache_dir=root), cold)
            self.assertEqual(len(calls), 12)

            # The cache is indexed by fold, so reversing input must never reuse
            # records at now-shifted global indices.
            shifted = list(reversed(rows))
            current[0] = shifted
            shifted_result = v8.evaluate(shifted, cache_dir=root)
            verify(shifted_result, shifted)
            self.assertEqual(len(calls), 22)
            self.assertEqual(v8.evaluate(shifted, cache_dir=root), shifted_result)
            self.assertEqual(len(calls), 22)

            changed = [dict(r) for r in shifted]
            changed[0]["target"] = "new-label"
            current[0] = changed
            fresh = v8.evaluate(changed, cache_dir=root)
            verify(fresh, changed)
            self.assertEqual(len(calls), 32)
            self.assertNotEqual(fresh["qa"]["oof_records"], shifted_result["qa"]["oof_records"])

            # A shifted valid-looking record array with its old integrity hash
            # must be discarded and recomputed only for that fold.
            changed_folds = v8.solution.fold_ids(changed)
            fold = next(f for f in range(5)
                        if len({r["payload"] for r, assigned in zip(changed, changed_folds)
                                if assigned == f}) >= 2)
            path = root / ("qa_fold_%d.json" % fold)
            cache = json.loads(path.read_text(encoding="utf-8"))
            other = next(i for i, record in enumerate(cache["records"])
                         if record != cache["records"][0])
            cache["records"][0], cache["records"][other] = cache["records"][other], cache["records"][0]
            path.write_text(json.dumps(cache), encoding="utf-8")
            restored = v8.evaluate(changed, cache_dir=root)
            self.assertEqual(restored, fresh)
            self.assertEqual(calls[-1], ("qa", fold))
            self.assertEqual(len(calls), 33)
            self.assertEqual(v8.evaluate(changed, cache_dir=root), fresh)
            self.assertEqual(len(calls), 33)


class PredictTextTests(unittest.TestCase):
    def test_exact_threshold_and_protected_row(self):
        messages = [msg("😀 Предложу  12,50 ₽!")]
        row = ProtectedRow(item(messages))
        text = messages[0]["text"]
        start = text.index("12")
        end = text.index("₽") + 1
        record = (0, start, end, .3)
        self.assertEqual(v8.predict_text(row, record), "12,50 ₽")
        self.assertEqual(v8.predict_text(row, record, threshold=.3), "NONE")
        self.assertEqual(v8.predict_text(row, record, threshold=.31), "NONE")
        self.assertEqual(v8.predict_text(row, None), "NONE")

    def test_reject_invalid_spans(self):
        messages = [msg("buyer"), msg("seller", True)]
        row = ProtectedRow(item(messages))
        for record in ((1, 0, 3, 1.), (-1, 0, 1, 1.), (0, -1, 2, 1.),
                       (0, 1, 1, 1.), (0, 0, 100, 1.)):
            with self.subTest(record=record):
                try:
                    result = v8.predict_text(row, record)
                except ValueError:
                    continue
                self.assertEqual(result, "NONE")


if __name__ == "__main__":
    unittest.main()
