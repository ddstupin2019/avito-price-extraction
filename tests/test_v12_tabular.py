"""Synthetic-only contracts. No real data, real fits, network or test artifacts.

python -B -m unittest discover -s tests -p test_v12_tabular.py -v
"""
import builtins
import importlib.util
import io
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from approaches.v12 import v12_tabular as tabular


def row(identifier, text, target="NONE", vertical="Services", seller=None):
    messages = ([{"side": True, "text": seller}] if seller else [])
    messages.append({"side": False, "text": text})
    return {"chat_id": identifier, "vertical": vertical, "target": target,
            "payload": json.dumps(messages, ensure_ascii=False), "private": "do not use"}


class ProtectedRow(dict):
    def __getitem__(self, key):
        if key in {"target", "chat_id", "id", "private"}:
            raise AssertionError("Protected held field accessed")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in {"target", "chat_id", "id", "private"}:
            raise AssertionError("Protected held field accessed")
        return super().get(key, default)

    def __contains__(self, key):
        if key in {"target", "chat_id", "id", "private"}:
            raise AssertionError("Protected held field checked")
        return super().__contains__(key)


class FakeClassifier:
    instances = []

    def __init__(self, **parameters):
        self.parameters = parameters
        self.fits = 0
        self.__class__.instances.append(self)

    def fit(self, matrix, labels):
        self.fits += 1
        if self.fits != 1:
            raise AssertionError("Repeated fit")
        self.matrix, self.labels = matrix.copy(), list(labels)

    def predict_proba(self, matrix, *, thread_count):
        import numpy as np

        if thread_count != 2 or matrix.shape[1] != self.matrix.shape[1]:
            raise AssertionError("Bad CPU limit or held column schema")
        return np.asarray([[0.6, 0.4] for _ in matrix])


def _fresh_cli_regression():
    """Child-only cold CLI, real dependency imports, synthetic rows/stubbed fits."""
    assert not {"catboost", "numpy", "approaches.v12.v12_role"} & sys.modules.keys()
    state = {"guard_active": False, "fit_boundaries": 0}
    artifacts = {}
    original_open = Path.open
    original_add_hook = sys.addaudithook
    original_load = tabular._load_dependencies
    environment = Path(sys.prefix).resolve()

    def no_external_effects(event, args):
        # platform.system() uses this local OS lookup during cold imports; it
        # neither resolves a remote name nor opens a network connection.
        if ((event.startswith("socket.") and event not in {"socket.__new__", "socket.gethostname"})
                or event in {"subprocess.Popen", "os.system"}):
            raise AssertionError("Unexpected external effect")
        if event == "import" and args[0].split(".")[0] in {"torch", "tensorflow", "cupy"}:
            raise AssertionError("Unexpected accelerator dependency")
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing or path.suffix.casefold() == ".csv":
            raise AssertionError("Real artifact/data IO in synthetic regression")
        if tabular.ROOT / "generated" in path.parents and not path.is_relative_to(environment):
            raise AssertionError("Generated model/data/cache read in synthetic regression")

    # CatBoost asks platform.system() during its cold import. On Windows that
    # performs a local `ver` subprocess lookup; resolve it before the guard so
    # the dependency import remains cold while the synthetic test stays offline.
    platform.system()
    original_add_hook(no_external_effects)

    class MemoryArtifact(io.StringIO):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def close(self):
            artifacts[self.name] = self.getvalue()
            super().close()

    def output_open(path, mode="r", *args, **kwargs):
        if path.parent == tabular.OUTPUT:
            assert state["guard_active"] and mode == "x"
            assert path.name in {"started.json", "progress.jsonl", "report.json"}
            return MemoryArtifact(path.name)
        return original_open(path, mode, *args, **kwargs)

    def install_guard(hook):
        assert hook is tabular._audit
        assert {"catboost", "numpy", "approaches.v12.v12_role"} <= sys.modules.keys()
        original_add_hook(hook)
        state["guard_active"] = True

    def preload():
        packages = original_load()  # No dependency import is mocked or warmed.
        import catboost
        import numpy as np
        from approaches.v12 import v12

        assert Path(catboost.__file__).resolve().is_relative_to(environment)
        assert Path(np.__file__).resolve().is_relative_to(environment)

        def fit_boundary(model, matrix, labels):
            assert state["guard_active"]
            assert matrix.dtype.name == "float32" and set(labels) == {0, 1}
            state["fit_boundaries"] += 1
            return model  # Never call the real CatBoost fit.

        def predict_stub(model, matrix, *, thread_count):
            assert state["guard_active"] and thread_count == 2
            return np.asarray([[0.6, 0.4] for _ in matrix])

        catboost.CatBoostClassifier.fit = fit_boundary
        catboost.CatBoostClassifier.predict_proba = predict_stub
        synthetic = []
        for i in range(15):
            synthetic.extend([row(f"yes{i}", f"Бюджет {5000+i} руб", f"{5000+i} руб"),
                              row(f"no{i}", f"Цена {8000+i} руб?")])
        v12._read_training = lambda: synthetic
        return packages

    with patch.object(tabular, "_load_dependencies", preload), \
         patch.object(tabular, "_output_directory"), patch.object(Path, "open", output_open), \
         patch.object(sys, "addaudithook", install_guard), \
         tabular.redirect_stdout(io.StringIO()), tabular.redirect_stderr(io.StringIO()):
        assert tabular.main(["evaluate"]) == 0
    assert state == {"guard_active": True, "fit_boundaries": 5}
    assert set(artifacts) == {"started.json", "progress.jsonl", "report.json"}
    report = json.loads(artifacts["report.json"])
    assert report["status"] == "complete" and report["services_rows"] == 30
    assert set(report["provenance"]["packages"]) == {"catboost", "numpy", "threadpoolctl"}
    print(json.dumps({"status": "passed", "fit_boundaries": 5, "real_fits": 0,
                      "environment": str(environment)}))


class TabularTests(unittest.TestCase):
    def setUp(self):
        FakeClassifier.instances = []

    def groups(self, rows):
        from approaches.v6 import v6

        return v6._groups(rows)

    def training(self):
        return [row("a", "Мой бюджет 5000 руб", "5000 руб"),
                row("b", "Стоимость 8000 руб?", seller="Цена 8000 руб")]

    def test_import_has_no_io_environment_or_library_side_effects(self):
        path = Path(tabular.__file__)
        source = path.read_text(encoding="utf-8")
        module = importlib.util.module_from_spec(importlib.util.spec_from_file_location("tabular_inert", path))
        before = dict(os.environ)
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name in {"catboost", "numpy", "approaches.v12", "torch", "threadpoolctl"}:
                raise AssertionError("Non-inert import")
            return original(name, *args, **kwargs)

        with patch("builtins.open", side_effect=AssertionError("Import IO")), patch("builtins.__import__", guarded):
            exec(compile(source, str(path), "exec"), module.__dict__)
        self.assertEqual(dict(os.environ), before)

    def test_fresh_cli_preloads_current_environment_without_relaxing_audit(self):
        child = subprocess.run(
            [sys.executable, "-B", "-c",
             "import runpy; runpy.run_path('tests/test_v12_tabular.py', "
             "run_name='tabular_regression')['_fresh_cli_regression']()"],
            cwd=tabular.ROOT, capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(json.loads(child.stdout), {
            "status": "passed", "fit_boundaries": 5, "real_fits": 0,
            "environment": str(Path(sys.prefix).resolve())})

    def test_one_cpu_fit_numeric_training_schema_and_protected_held(self):
        train = self.training()
        held = [row("h", "Предлагаю 4000 руб", seller="Работа 7000 руб"), row("e", "Здравствуйте")]
        train_groups, groups = self.groups(train), self.groups(held)
        protected = [ProtectedRow(item) for item in held]
        with patch("catboost.CatBoostClassifier", FakeClassifier):
            scores = tabular.fit_predict(train, protected, train_groups, groups)
        self.assertEqual(len(FakeClassifier.instances), 1)
        model = FakeClassifier.instances[0]
        self.assertEqual(model.fits, 1)
        self.assertEqual(model.parameters, tabular.PARAMETERS)
        self.assertEqual(model.parameters["task_type"], "CPU")
        self.assertEqual(model.parameters["random_seed"], 42)
        self.assertLessEqual(model.parameters["thread_count"], 2)
        self.assertFalse(model.parameters["allow_writing_files"])
        self.assertFalse(model.parameters["save_snapshot"])
        self.assertFalse(model.parameters["use_best_model"])
        self.assertEqual(model.matrix.dtype.name, "float32")
        self.assertEqual(model.labels, [int(c.text == r["target"]) for r, g in zip(train, train_groups) for c in g])
        self.assertEqual([len(s) for s in scores], [len(g) for g in groups])
        self.assertEqual(scores[-1], [])

    def test_held_only_feature_does_not_change_training_schema(self):
        train, held = self.training(), [row("h", "4000 руб")]
        original = tabular._features

        def features(rows, groups):
            result = original(rows, groups)
            if rows is held:
                for item in result:
                    item["held_only"] = 999
            return result

        with patch.object(tabular, "_features", features), patch("catboost.CatBoostClassifier", FakeClassifier):
            tabular.fit_predict(train, held, self.groups(train), self.groups(held))
        self.assertEqual(FakeClassifier.instances[0].fits, 1)

    def test_fixed_service_dimensions_time_units_budget_seller_features(self):
        from approaches.v1 import prices

        text = "Размер 20x30 см; в 12:30; нужно 3 часа, 4 шт; бюджет 5000 руб за всю работу"
        messages = [{"side": True, "text": "Работа стоит 8000 руб за час"},
                    {"side": False, "text": text}]
        def candidate(raw, value, anchor=None):
            start = text.index(anchor or raw)
            return prices.Candidate(raw, 1, start, start + len(raw), value, 0.5)
        group = [candidate("20", 20), candidate("12", 12), candidate("3", 3, "3 часа"), candidate("4", 4), candidate("5000 руб", 5000)]
        sellers = {0: prices.candidates([{"side": False, "text": messages[0]["text"]}], "Services")}
        features = [tabular._service_features(messages, group, c, sellers) for c in group]
        self.assertEqual(features[0]["service:inside_dimension"], 1)
        self.assertEqual(features[1]["service:inside_clock"], 1)
        self.assertEqual(features[2]["service:quantity_time"], 1)
        self.assertEqual(features[3]["service:quantity_units"], 1)
        self.assertEqual(features[4]["service:budget_left"], 1)
        self.assertEqual(features[4]["service:total_right"], 1)
        self.assertEqual(features[4]["service:seller_previous_lower"], 1)
        self.assertLess(features[4]["service:seller_previous_nearest_log_ratio"], 0)
        self.assertEqual(features[4]["service:seller_previous_rate"], 1)

    def test_numeric_role_features_retained_and_no_row_metadata(self):
        from approaches.v12 import v12_role

        rows = self.training()
        groups = self.groups(rows)
        features = tabular._features(rows, groups)
        role = v12_role._prepare(rows, groups)
        for actual, expected in zip(features, role):
            self.assertTrue(all(actual[k] == v for k, v in expected[2].items()))
            self.assertTrue(all(isinstance(v, (int, float)) and math.isfinite(v) for v in actual.values()))
            self.assertFalse({"target", "chat_id", "payload", "vertical", "private"} & actual.keys())

    def test_rejects_misalignment_non_services_and_single_class_before_fit(self):
        train = self.training()
        held = [row("h", "4000 руб")]
        groups, held_groups = self.groups(train), self.groups(held)
        with patch("catboost.CatBoostClassifier", FakeClassifier):
            for args in ((train, held, [], held_groups), (train, held, groups, []),
                         (train, [dict(held[0], vertical="Goods")], groups, held_groups),
                         ([dict(train[0], vertical="Goods")], held, [groups[0]], held_groups),
                         ([dict(train[0], target="NONE")], held, [groups[0]], held_groups),
                         ([dict(train[0], target="")], held, [groups[0]], held_groups)):
                with self.subTest(args=len(args[0])), self.assertRaises(ValueError):
                    tabular.fit_predict(*args)
        self.assertEqual(FakeClassifier.instances, [])

    def test_strict_threshold_no_repeated_text_probability_sum(self):
        from approaches.v1 import prices
        from approaches.v12 import v12

        c = prices.Candidate("100", 0, 0, 3, 100, 1)
        d = prices.Candidate("200", 0, 4, 7, 200, 1)
        self.assertEqual(v12.select([[c], [c], [c, c], [c, d], []],
                                   [[0.33], [math.nextafter(0.33, 1)], [0.2, 0.2], [0.4, 0.4], []],
                                   tabular.THRESHOLD), ["NONE", "100", "NONE", "200", "NONE"])

    def test_metrics_exact_counts_wrong_amount_counts_as_both_errors(self):
        rows = [row(str(i), "x", target) for i, target in enumerate(("100", "NONE", "200", "300", "NONE"))]
        result = tabular._metrics(rows, ["100", "400", "NONE", "500", "NONE"], list(range(5)))
        for key, value in {"P": 3, "T": 3, "C": 1, "FP": 1, "FN": 1, "wrong": 1,
                           "exact": 2, "TN": 1, "rows": 5}.items():
            self.assertEqual(result[key], value)
        self.assertEqual(result["f1"], 1 / 3)
        self.assertEqual(tabular._metrics(rows, [], [])["f1"], 0)

    def test_full_train_split_views_five_fits_aggregates_only(self):
        from approaches.v12 import v12

        rows = []
        for i in range(15):
            rows.extend([row(f"yes{i}", f"Бюджет {5000+i} руб и {7000+i} руб", f"{5000+i} руб"),
                         row(f"no{i}", f"Цена {8000+i} руб?"),
                         row(f"empty{i}", f"Здравствуйте {'а' * (i+1)}")])
        rows.append(row("goods", "100 руб", "100 руб", vertical="Goods"))
        events = []
        real_views = v12.views

        def guarded_views(*args):
            train, held, train_groups, groups = real_views(*args)
            self.assertTrue(all(set(r) == {"payload", "vertical", "target"} for r in train))
            self.assertTrue(all(set(r) == {"payload", "vertical"} for r in held))
            return train, [ProtectedRow(r) for r in held], train_groups, groups

        with patch.object(v12, "split", wraps=v12.split) as split, patch.object(v12, "views", guarded_views), \
             patch("catboost.CatBoostClassifier", FakeClassifier), \
             patch.object(v12, "_read_cache", side_effect=AssertionError("Cache read")), \
             patch.object(v12, "_publish", side_effect=AssertionError("Cache write")), \
             patch("approaches.v12.v12_role.fit_predict", side_effect=AssertionError("Other model fit")):
            report = tabular.evaluate(rows, progress=events.append)
        split.assert_called_once_with(rows)
        self.assertEqual(len(FakeClassifier.instances), 5)
        self.assertTrue(all(m.fits == 1 for m in FakeClassifier.instances))
        self.assertEqual(report["services_rows"], len(rows) - 1)
        self.assertEqual(report["fit_calls"], 5)
        for subset in ("all", "multi_candidate"):
            for key in ("rows", "P", "T", "C", "FP", "FN", "wrong", "exact", "TN"):
                self.assertEqual(report["metrics"][subset][key], sum(f[subset][key] for f in report["folds"]))
        self.assertEqual(report["metrics"]["multi_candidate"]["rows"], 15)
        self.assertEqual(len(events), 10)
        serialized = json.dumps(report)
        for private in ('"chat_id":', '"payload":', '"target":', '"probabilities":', '"predictions":', "Бюджет", "yes0"):
            self.assertNotIn(private, serialized)

    def test_audit_denies_private_data_caches_network_and_unscoped_writes(self):
        for path in (tabular.ROOT / "val.csv", tabular.ROOT / "test.csv", tabular.ROOT / "answer.csv",
                     tabular.ROOT / "generated" / "v12" / "old.json", tabular.OUTPUT / "report.json",
                     tabular.ROOT / "generated" / "v5_encoder" / "model.safetensors",
                     tabular.ROOT / "generated" / "v10" / "base" / "scores.json",
                     tabular.ROOT / "generated" / "v5_env" / "Lib" / "site-packages" / "catboost" / "core.py"):
            with self.assertRaises(PermissionError):
                tabular._audit("open", (str(path), "r", 0))
        with self.assertRaises(PermissionError):
            tabular._audit("open", (str(tabular.ROOT / "accidental.txt"), "w", os.O_WRONLY))
        with self.assertRaises(PermissionError):
            tabular._audit("socket.connect", ())
        with self.assertRaises(PermissionError):
            tabular._audit("subprocess.Popen", ())
        tabular._audit("open", (str(tabular.ROOT / "train.csv"), "r", 0))
        tabular._audit("open", (str(tabular.OUTPUT / "report.json"), "x", os.O_WRONLY | os.O_CREAT))


if __name__ == "__main__":
    unittest.main()
