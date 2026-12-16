"""Synthetic Windows cache and grouped OOF driver checks; no data or GPU."""
import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from approaches.v1 import prices
from approaches.v10 import v10_strong as strong


@unittest.skipUnless(os.name == "nt", "Windows reparse protections")
class CacheSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cache = self.base / "strong"
        self.cache.mkdir()
        self.cache_patch = mock.patch.object(strong, "CACHE", self.cache)
        self.cache_patch.start()
        self.root_patch = mock.patch.object(strong, "ROOT", self.base)
        self.root_patch.start()

    def tearDown(self):
        self.cache_patch.stop()
        self.root_patch.stop()
        self.tmp.cleanup()

    def junction(self, link, target):
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, "Cannot create synthetic junction")
        self.addCleanup(lambda: os.rmdir(link) if os.path.lexists(link) else None)

    def test_roundtrip_and_corruption(self):
        path = self.cache / "fold.json"
        values = [[0.25, 0.75]]
        strong._atomic(path, {"fingerprint": "f", "probabilities": values,
                              "checksum": strong._digest(values)})
        self.assertEqual(strong._read_cache(path, "f", [[0, 0]]), values)
        self.assertIsNone(strong._read_cache(path, "wrong", [[0, 0]]))
        self.assertIsNone(strong._read_cache(path, "f", [[0]]))
        path.write_text(json.dumps({"fingerprint": "f", "probabilities": [[0.3, 0.75]],
                                    "checksum": strong._digest(values)}))
        self.assertIsNone(strong._read_cache(path, "f", [[0, 0]]))

    def test_redirected_cache_and_ancestor_refused(self):
        target = self.base / "target"
        target.mkdir()
        direct = self.base / "redirect"
        self.junction(direct, target)
        for cache in (direct, direct / "strong"):
            if cache != direct:
                (target / "strong").mkdir()
            with mock.patch.object(strong, "CACHE", cache):
                with self.assertRaises(strong.UnsafeCachePath):
                    strong._atomic(cache / "status.json", {"state": "bad"})
                with self.assertRaises(strong.UnsafeCachePath):
                    strong._read_cache(cache / "fold.json", "f", [])
        self.assertFalse((target / "status.json").exists())
        self.assertFalse((target / "strong" / "status.json").exists())
        nested_missing = direct / "not-created" / "strong"
        with mock.patch.object(strong, "CACHE", nested_missing):
            with self.assertRaises(strong.UnsafeCachePath):
                strong._atomic(nested_missing / "status.json", {})
        self.assertFalse((target / "not-created").exists())
        with mock.patch.object(strong, "CACHE", direct), \
             mock.patch.object(strong.v10_model, "fit_predict") as fit:
            with self.assertRaises(strong.UnsafeCachePath):
                strong.strong_oof([], [], [], cache_only=True)
            fit.assert_not_called()

    def test_junction_leaf_and_hardlink_refused(self):
        target = self.base / "target"
        target.mkdir()
        junction = self.cache / "status.json"
        self.junction(junction, target)
        with self.assertRaises(strong.UnsafeCachePath):
            strong._atomic(junction, {"state": "bad"})
        with self.assertRaises(strong.UnsafeCachePath):
            strong._read_cache(junction, "f", [])
        outside = self.base / "outside.json"
        outside.write_text("sentinel")
        hardlink = self.cache / "fold.json"
        os.link(outside, hardlink)
        with self.assertRaises(strong.UnsafeCachePath):
            strong._atomic(hardlink, {})
        with self.assertRaises(strong.UnsafeCachePath):
            strong._read_cache(hardlink, "f", [])
        self.assertEqual(outside.read_text(), "sentinel")

    def test_synthetic_reparse_file_refused(self):
        leaf = self.cache / "status.json"
        leaf.write_text("sentinel")
        reparse = SimpleNamespace(st_mode=stat.S_IFREG | 0o600,
                                  st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                  st_nlink=1)
        with mock.patch.object(Path, "lstat", return_value=reparse):
            with self.assertRaises(strong.UnsafeCachePath):
                strong._atomic(leaf, {"state": "bad"})
            with self.assertRaises(strong.UnsafeCachePath):
                strong._read_cache(leaf, "f", [])
        self.assertEqual(leaf.read_text(), "sentinel")

    def test_first_use_creates_checked_directories(self):
        nested = self.base / "new" / "v10" / "strong"
        with mock.patch.object(strong, "CACHE", nested):
            strong._atomic(nested / "status.json", {"state": "running"})
            self.assertEqual(json.loads((nested / "status.json").read_text()),
                             {"state": "running"})

    def test_cache_only_missing_directory_does_not_create(self):
        nested = self.base / "new" / "v10" / "strong"
        with mock.patch.object(strong, "CACHE", nested), \
             mock.patch.object(strong.v10_model, "fit_predict") as fit:
            with self.assertRaises(strong.UnsafeCachePath):
                strong.strong_oof([], [], [], cache_only=True)
            fit.assert_not_called()
        self.assertFalse((self.base / "new").exists())

    def test_cache_only_miss_never_trains(self):
        rows = [{"vertical": "Services", "payload": "[]", "target": "NONE", "chat_id": str(i)}
                for i in range(5)]
        pins = {k: v[1] for k, v in strong.prepare_v10.FILES.items()}
        with mock.patch.object(strong.solution, "fold_ids", return_value=list(range(5))), \
             mock.patch.object(strong, "_file_hash", side_effect=lambda p: pins.get(p.name, "x")), \
             mock.patch.object(strong, "_runtime", return_value={}), \
             mock.patch.object(strong.v10_model, "fit_predict") as fit:
            with self.assertRaisesRegex(RuntimeError, "missing or corrupt"):
                strong.strong_oof(rows, [[] for _ in rows], list(range(5)), cache_only=True)
            fit.assert_not_called()

    def test_synthetic_driver_alignment_and_cache_replay(self):
        rows = [{"vertical": "Services" if i % 2 == 0 else "Goods",
                 "payload": str(i), "target": "NONE", "chat_id": str(i)}
                for i in range(10)]
        candidate = prices.Candidate("1", 0, 0, 1, 1.0, 1.0, ())
        groups = [[candidate] * (i % 3) for i in range(10)]
        folds = [i % 5 for i in range(10)]
        calls = []

        def fake_fit(train_rows, held_rows, train_groups, held_groups, *, progress):
            calls.append(1)
            self.assertTrue(all(set(r) == {"vertical", "payload", "target"} for r in train_rows))
            self.assertTrue(all(set(r) == {"vertical", "payload"} for r in held_rows))
            held_fold = folds[int(held_rows[0]["payload"])]
            self.assertTrue(all(folds[int(r["payload"])] != held_fold for r in train_rows))
            self.assertEqual(len(train_rows), len(train_groups))
            return [[int(r["payload"]) / 10] * len(g) for r, g in zip(held_rows, held_groups)]

        pins = {k: v[1] for k, v in strong.prepare_v10.FILES.items()}
        with mock.patch.object(strong.solution, "fold_ids", return_value=folds), \
             mock.patch.object(strong, "_file_hash", side_effect=lambda p: pins.get(p.name, "x")), \
             mock.patch.object(strong, "_runtime", return_value={}), \
             mock.patch.object(strong.v10_model, "fit_predict", side_effect=fake_fit) as fit:
            expected = [[i / 10] * len(groups[i]) for i in range(0, 10, 2)]
            self.assertEqual(strong.strong_oof(rows, groups, folds), expected)
            self.assertEqual(len(calls), 5)
            fit.reset_mock()
            self.assertEqual(strong.strong_oof(rows, groups, folds, cache_only=True), expected)
            fit.assert_not_called()
            changed_groups = [list(group) for group in groups]
            changed_groups[0].append(candidate)
            with self.assertRaisesRegex(RuntimeError, "missing or corrupt"):
                strong.strong_oof(rows, changed_groups, folds, cache_only=True)
            fit.assert_not_called()
            next(self.cache.glob("fold-0-*.json")).write_text("{broken")
            with self.assertRaisesRegex(RuntimeError, "missing or corrupt"):
                strong.strong_oof(rows, groups, folds, cache_only=True)
            fit.assert_not_called()
            with self.assertRaises(ValueError):
                strong.strong_oof(rows, groups, [0] * 10, cache_only=True)


if __name__ == "__main__":
    unittest.main()
