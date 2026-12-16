"""CPU source/path contracts; no datasets, model assets, GPU or project writes.

Run (Python >= 3.10, matching the application dataclasses):
    python -S -B -m unittest discover -s tests -p test_source_layout.py -v
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from approaches.common import paths

ROOT = Path(__file__).resolve().parents[1]


class SourceLayoutTests(unittest.TestCase):
    def fixture(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        files = {
            "approaches/__init__.py": "",
            "approaches/common/__init__.py": "",
            "approaches/common/paths.py": (ROOT / "approaches/common/paths.py").read_text(encoding="utf-8"),
            "approaches/demo/__init__.py": "from . import initialization\n",
            "approaches/demo/initialization.py": "initialized = True\n",
            "approaches/demo/driver.py": (
                "from . import sibling as renamed\n"
                "import approaches.demo.direct as alias\n"
                "from approaches.demo.symbols import value\n"
                "def delayed():\n    from approaches.demo import delayed\n"
                "import generated.untrusted\n"
                "raise RuntimeError('fingerprinting must not execute sources')\n"),
            "approaches/demo/sibling.py": "from .symbols import value\n",
            "approaches/demo/direct.py": "",
            "approaches/demo/symbols.py": "value = 1\n",
            "approaches/demo/delayed.py": "",
            **{name: "# pin\n" for name in paths.REQUIREMENTS},
        }
        for name, content in files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return root, files

    def test_explicit_relocation_and_portable_names(self):
        self.assertEqual(paths.source_name("v6_base.py"), "approaches/v6/v6_base.py")
        self.assertEqual(paths.source_name("approaches.v10.v10_validate"),
                         "approaches/v10/v10_validate.py")
        self.assertEqual(paths.source_name("tests/test_v12_tabular.py"), "tests/test_v12_tabular.py")
        self.assertEqual(paths.source_names(("v6_base", "v6_base.py")),
                         ("approaches/v6/v6_base.py",))

    def test_path_escape_and_generated_sources_refused(self):
        for name in ("../v6.py", "/v6.py", "C:/v6.py", "approaches/../v6.py",
                     "approaches//v6.py", "approaches/./v6.py", "approaches\\v6.py",
                     "approaches...v6", "generated/code.py", "train.csv", "unknown.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                paths.source_name(name)

    def test_closure_aliases_relative_function_imports_and_initializers(self):
        root, files = self.fixture()
        hashes = paths.source_hashes(("approaches/demo/driver.py",), root=root)
        self.assertEqual(set(hashes), set(files))
        self.assertEqual(list(hashes), sorted(hashes))
        for name, digest in hashes.items():
            self.assertEqual(digest, hashlib.sha256((root / name).read_bytes()).hexdigest())

    def test_requirement_and_transitive_edits_invalidate_hashes(self):
        root, _ = self.fixture()
        seeds = ("approaches/demo/driver.py",)
        before = paths.source_hashes(seeds, root=root)
        for name in ("requirements-v5.txt", "approaches/demo/delayed.py",
                     "approaches/demo/__init__.py", "approaches/common/paths.py"):
            target = root / name
            target.write_bytes(target.read_bytes() + b"\n# provenance edit\n")
            after = paths.source_hashes(seeds, root=root)
            self.assertNotEqual(before[name], after[name])
            before = after

    def test_missing_source_and_requirement_fail_closed(self):
        root, _ = self.fixture()
        (root / "requirements.txt").unlink()
        with self.assertRaises(FileNotFoundError):
            paths.source_hashes(("approaches/demo/driver.py",), root=root)
        with self.assertRaises(FileNotFoundError):
            paths.source_hashes(("v6_base",), root=root, requirements=False)

    def test_optional_provider_not_read_even_when_imported(self):
        root, _ = self.fixture()
        (root / "approaches/demo/delayed.py").unlink()
        hashes = paths.source_hashes(("approaches/demo/driver.py",), root=root,
                                     exclude=("approaches/demo/delayed.py",))
        self.assertNotIn("approaches/demo/delayed.py", hashes)

    def test_missing_package_import_fails_closed(self):
        root, _ = self.fixture()
        target = root / "approaches/demo/driver.py"
        for source in ("import approaches.demo.missing\n", "from approaches.demo.missing import value\n"):
            target.write_text(source, encoding="ascii")
            with self.assertRaises(FileNotFoundError):
                paths.source_hashes(("approaches/demo/driver.py",), root=root)

    def test_reparse_ancestry_refused_before_read(self):
        root, _ = self.fixture()
        original = Path.lstat

        def reparse(path, *args, **kwargs):
            if path == root / "approaches/demo":
                info = original(path, *args, **kwargs)
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return original(path, *args, **kwargs)

        with patch.object(Path, "lstat", reparse), self.assertRaisesRegex(ValueError, "reparse"):
            paths.source_hashes(("approaches/demo/driver.py",), root=root)

    def test_checked_reader_and_change_detection(self):
        root, _ = self.fixture()
        reads = []

        def reader(path):
            reads.append(path)
            return path.read_bytes()

        hashes = paths.source_hashes(("approaches/demo/driver.py",), root=root, read_bytes=reader)
        self.assertEqual(set(reads), {root / name for name in hashes})

        def changed(path):
            data = path.read_bytes()
            path.write_bytes(data + b"\n# concurrent change\n")
            return data

        with self.assertRaisesRegex(ValueError, "changed"):
            paths.source_hashes(("approaches/demo/driver.py",), root=root, read_bytes=changed)

    def test_real_project_driver_enumeration_without_training_imports(self):
        # A child process confines sentinels and imported package attributes. Only
        # unused eager numerical imports are mocked; every source read is real.
        code = r'''
import hashlib, json, sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
sys.modules.update({name: ModuleType(name) for name in
                   ('approaches.v2.selector', 'approaches.v4.focus')})
from approaches.common.paths import ROOT, source_hashes
from approaches.v6 import v6_base
from approaches.v5 import prepare_encoder
from approaches.v7 import v7
from approaches.v8 import v8
from approaches.v9 import v9
from approaches.v91 import v91
from approaches.v10 import v10, v10_strong, v10_validate
from approaches.v11 import v11
from approaches.v12 import v12, v12_tabular
maps = {'v6': source_hashes(v6_base.SOURCES),
        'v10': v10._sources(False), 'strong': v10._sources(True),
        'strong_oof': v10_strong._sources(), 'validation': v10_validate._sources(),
        'v11': v11._sources(), 'role': v12._sources('role'),
        'bce': v12._sources('bce'), 'tabular': v12_tabular._sources()}
torch = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False,
                                             is_available=lambda: False),
                        version=SimpleNamespace(cuda=None))
with patch.dict(sys.modules, {'torch': torch}), \
     patch.object(prepare_encoder, 'check_directory'), \
     patch.object(prepare_encoder, 'validate_assets'), \
     patch.object(prepare_encoder, 'FILES', {}), \
     patch.object(v6_base, 'distribution', return_value=SimpleNamespace(
         version='mock', read_text=lambda name: 'mock')):
    assert v6_base._environment()['sources'] == maps['v6']
with patch.object(v6_base, '_environment', return_value={}), \
     patch.object(v7, 'distribution', return_value=SimpleNamespace(version='mock')):
    maps['v7'] = v7._source_fingerprint()['sources']
for driver, seeds in ((v8, ('solution','v8','v8_model','v8_data','neural','prepare_encoder')),
                      (v9, ('v9','v9_model','solution','v4')),
                      (v91, ('v91','v91_context','neural','v5','v4','solution'))):
    expected = source_hashes(seeds)
    digest = driver._digest(expected) if driver is not v91 else v9._digest(expected)
    assert driver._source_fingerprint() == digest
    maps[driver.__name__] = expected
# Qwen's provenance functions need none of its numerical top-level imports.
numpy, linear, threads = ModuleType('numpy'), ModuleType('sklearn.linear_model'), ModuleType('threadpoolctl')
linear.LogisticRegression = object
threads.threadpool_limits = object
with patch.dict(sys.modules, {'numpy': numpy, 'sklearn.linear_model': linear, 'threadpoolctl': threads}):
    from approaches.qwen import qwen_probe
    maps['qwen'] = qwen_probe._sources(ROOT)
    maps['qwen_v5'] = qwen_probe._v5_sources(ROOT)
assert 'torch' not in sys.modules
for hashes in maps.values():
    for name, digest in hashes.items():
        assert digest == hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), name
print(json.dumps({'maps': maps, 'v6_sources': v6_base.SOURCES}))
'''
        run = subprocess.run([sys.executable, "-S", "-B", "-c", code], cwd=ROOT,
                             capture_output=True, text=True, timeout=90, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        maps = result["maps"]
        for hashes in maps.values():
            self.assertTrue(hashes)
            self.assertTrue(set(paths.REQUIREMENTS) <= set(hashes))
            self.assertIn("approaches/common/paths.py", hashes)
            self.assertTrue(all("/" in name or name in paths.REQUIREMENTS for name in hashes))
        self.assertIn("approaches/v6/v6_base.py", result["v6_sources"])
        self.assertIn("approaches/v5/v5.py", result["v6_sources"])
        self.assertIn("approaches/v6/v6_meta.py", maps["validation"])
        self.assertNotIn("approaches/v10/v10_strong.py", maps["v10"])
        self.assertIn("approaches/v10/v10_strong.py", maps["strong"])
        self.assertIn("approaches/v12/v12_role.py", maps["role"])
        self.assertNotIn("approaches/v12/v12_neural.py", maps["role"])
        self.assertIn("approaches/v12/v12_neural.py", maps["bce"])
        self.assertNotIn("approaches/v12/v12_role.py", maps["bce"])
        self.assertIn("tests/test_v12_tabular.py", maps["tabular"])
        self.assertNotIn("approaches/v12/v12_neural.py", maps["tabular"])
        self.assertIn("approaches/qwen/prepare_qwen.py", maps["qwen"])
        self.assertNotIn("approaches/qwen/qwen_probe.py", maps["qwen_v5"])

    def test_isolated_preparation_roots_from_other_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, suffix in (("prepare_v10", "generated/v10/encoder"),
                                 ("prepare_qwen", "generated/qwen_local/model"),
                                 ("prepare_encoder", "generated/v5_encoder")):
                script = ROOT / paths.source_name(name)
                code = ("import json, runpy; "
                        f"m = runpy.run_path({str(script)!r}); "
                        "print(json.dumps(str(m['DESTINATION'])))")
                run = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code],
                                     cwd=directory, capture_output=True, text=True, timeout=30,
                                     check=False)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(Path(json.loads(run.stdout)), ROOT / suffix)

    def test_qwen_checkpoint_fingerprint_uses_packaged_sources(self):
        from approaches.qwen import local_ask

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "test.safetensors").write_bytes(b"mock weights; never loaded")
            first = local_ask.fingerprint([], model, {})
            with patch.object(paths, "source_hashes", return_value={"source": "changed"}):
                self.assertNotEqual(first, local_ask.fingerprint([], model, {}))


if __name__ == "__main__":
    unittest.main()
