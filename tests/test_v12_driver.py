"""Synthetic V12 integration tests; stdlib only, no training/data/assets/GPU.

Run from the project root without writing bytecode or test artifacts:
    python -S -B -m unittest discover -s tests -p test_v12_driver.py -v

Provenance discovery, data loading and the two provider modules are replaced;
unused legacy training imports are blocked too. Splitting, candidate extraction, provider dispatch, selection,
metrics, checked cache I/O and CLI publication use the implemented driver.
All writable files live in a TemporaryDirectory, never the project tree.
"""

import copy
import hashlib
import io
import json
import math
import socket
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from approaches.v1 import prices
from approaches.common import solution
import approaches.v12 as v12_package

# The import closure includes legacy selector/focus training code, although the
# V12 driver never uses it. Empty sentinels keep this file runnable with -S and
# make accidental legacy model use fail. The scoped module-table patch restores
# preexisting modules and removes new imports afterwards, so no stub leaks to
# other tests. The retained v12 object still has the real driver/helper code.
with patch.dict(sys.modules, {"approaches.v2.selector": ModuleType("selector"), "approaches.v4.focus": ModuleType("focus")}):
    from approaches.v12 import v12


def canonical(value):
    """Independent encoding/checksum oracle for deliberately rewritten caches."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("ascii")


def signed_cache(saved):
    body = {key: value for key, value in saved.items() if key != "sha256"}
    return canonical({**body, "sha256": hashlib.sha256(canonical(body)).hexdigest()})


def make_row(identifier, text, target, vertical="Services"):
    return {"chat_id": identifier, "vertical": vertical, "target": target,
            "payload": json.dumps([{"side": False, "text": text}]),
            "id": "private-secondary-id", "extra": "private-extra-field"}


def synthetic_rows():
    rows = []
    # Five equal connected components. Each Goods row connects two distinct
    # Services rows via ID on one side and normalized payload on the other.
    for component in range(5):
        first, second = 1000 + component * 10, 2000 + component * 10
        rows.extend([
            make_row(f"bridge-{component}", f"Budget {first} rub or {second} rub", f"{first} rub"),
            make_row(f"bridge-{component}", f"Offer {first + 1} rub or {second + 1} rub",
                     f"{first + 1} rub", "Goods"),
            make_row(f"service-{component}", f"Offer {first + 1} rub or {second + 1} rub",
                     f"{first + 1} rub"),
        ])
    return rows


class DriverTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="v12-driver-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "generated").mkdir()
        self.out = self.root / "generated" / "v12"
        self.rows = synthetic_rows()
        self.sources = {"synthetic.py": "a" * 64}
        self.runtime = {"device": {"type": "cpu"}, "synthetic": "runtime-1"}
        self.assets = {"synthetic": "assets-1"}
        self.score_builder = lambda groups: [[0.8, 0.2] for _ in groups]
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        enter = self.stack.enter_context
        enter(patch.object(v12, "ROOT", self.root))
        enter(patch.object(v12, "REPORT_DIR", self.out))
        # V12 uses V11's checked read helpers. Rebase their workspace guard too,
        # but leave every checked read/publication implementation intact.
        enter(patch.object(v12.v11, "ROOT", self.root))
        enter(patch.object(v12, "_offline"))
        enter(patch.object(v12, "_sources", side_effect=lambda method: dict(self.sources)))
        enter(patch.object(v12, "_runtime", side_effect=lambda method: copy.deepcopy(self.runtime)))
        enter(patch.object(v12, "_assets", side_effect=lambda method: dict(self.assets)))
        self.read_training = enter(patch.object(v12, "_read_training",
                                               side_effect=AssertionError("real training read")))
        enter(patch.object(solution, "read_rows", side_effect=AssertionError("real data read")))
        enter(patch.object(socket, "socket", side_effect=AssertionError("network forbidden")))
        enter(patch.object(v12.v11, "_runtime", side_effect=AssertionError("hardware forbidden")))
        enter(patch.object(v12.v11, "_assets", side_effect=AssertionError("assets forbidden")))
        checked_open = v12.v11._open_checked

        def temporary_json_only(path):
            path = Path(path).absolute()
            self.assertEqual(path.parent, self.out)
            self.assertEqual(path.suffix, ".json")
            return checked_open(path)

        enter(patch.object(v12.v11, "_open_checked", side_effect=temporary_json_only))
        self.original_groups = v12.v6._groups
        self.group_builder = enter(patch.object(v12.v6, "_groups", wraps=self.original_groups))
        self.role = ModuleType("v12_role")
        self.neural = ModuleType("v12_neural")
        self.role.fit_predict = Mock(side_effect=self.provider)
        self.neural.fit_predict = Mock(side_effect=self.provider)
        enter(patch.object(v12_package, "v12_role", self.role, create=True))
        enter(patch.object(v12_package, "v12_neural", self.neural, create=True))
        enter(patch.dict(sys.modules, {"approaches.v12.v12_role": self.role, "approaches.v12.v12_neural": self.neural,
                                      "torch": None, "transformers": None,
                                      "safetensors": None}))
        self.stderr = io.StringIO()
        enter(redirect_stderr(self.stderr))

    def provider(self, train, held, train_groups, held_groups, **kwargs):
        self.assertTrue(train)
        self.assertTrue(held)
        self.assertEqual(len(train), len(train_groups))
        self.assertEqual(len(held), len(held_groups))
        self.assertTrue(all(set(row) == {"payload", "vertical", "target"} for row in train))
        self.assertTrue(all(set(row) == {"payload", "vertical"} for row in held))
        self.assertTrue(all(row["vertical"] == "Services" for row in train + held))
        return self.score_builder(held_groups)

    def calls(self):
        return self.role.fit_predict.call_count + self.neural.fit_predict.call_count

    def snapshot(self):
        return ({path.name: path.read_bytes() for path in self.out.iterdir()}
                if self.out.exists() else {})

    def evaluate(self, method="bce", **kwargs):
        return v12.evaluate(self.rows, method=method, **kwargs)

    def test_cli_requires_exactly_one_method_before_any_io(self):
        invalid = [[], ["evaluate"], ["evaluate", "--method", "all"],
                   ["evaluate", "--method", "bce", "choice"],
                   ["evaluate", "--method", "bce", "--method", "choice"],
                   ["evaluate", "--method=bce", "--method=bce"],
                   ["evaluate", "--method", "bce", "--method=choice"],
                   ["evaluate", "--method", "role", "--seed", "137"],
                   ["evaluate", "--method", "bce", "--seed", "42", "--seed=42"],
                   ["evaluate", "--method", "bce", "--seed", "0"],
                   ["evaluate", "--meth", "bce"],
                   ["evaluate", "--method", "bce", "--threshold", "0.1"]]
        for argv in invalid:
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as caught:
                v12.main(argv)
            self.assertEqual(caught.exception.code, 2)
        self.read_training.assert_not_called()
        self.assertEqual(self.calls(), 0)
        self.assertFalse(self.out.exists())

    def test_each_cli_invocation_dispatches_only_its_method_and_seed(self):
        self.read_training.side_effect = None
        self.read_training.return_value = self.rows
        for method in ("role", "bce", "choice", "masked"):
            for seed in ((42,) if method == "role" else (42, 137)):
                with self.subTest(method=method, seed=seed):
                    before = self.calls()
                    other = self.neural if method == "role" else self.role
                    other_calls = other.fit_predict.call_count
                    output = io.StringIO()
                    argv = ["evaluate", f"--method={method}", "--seed", str(seed)]
                    with redirect_stdout(output):
                        self.assertEqual(v12.main(argv), 0)
                    self.assertEqual(len(output.getvalue().splitlines()), 1)
                    report = json.loads(output.getvalue())
                    self.assertEqual((report["method"], report["seed"]), (method, seed))
                    self.assertEqual(self.calls() - before, 5)
                    self.assertEqual(other.fit_predict.call_count, other_calls)
                    selected = self.role if method == "role" else self.neural
                    for call in selected.fit_predict.call_args_list[-5:]:
                        if method == "role":
                            self.assertEqual(call.kwargs, {})
                        else:
                            self.assertEqual(set(call.kwargs), {"method", "seed", "progress"})
                            self.assertEqual(call.kwargs["method"], method)
                            self.assertEqual(call.kwargs["seed"], seed)
                            self.assertTrue(callable(call.kwargs["progress"]))
                    report_path = self.root / report.pop("report_path")
                    self.assertEqual(report_path.parent, self.out)
                    self.assertEqual(json.loads(report_path.read_bytes()), report)
                    before_bytes = self.snapshot()
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(v12.main(argv + ["--cache-only"]), 0)
                    self.assertEqual(json.loads(output.getvalue())["method"], method)
                    self.assertEqual(self.calls() - before, 5)
                    self.assertEqual(self.snapshot(), before_bytes)

    def test_all_five_real_grouped_splits_enforce_ordered_whitelists(self):
        full_folds = solution.fold_ids(self.rows)
        services = [row for row in self.rows if row["vertical"] == "Services"]
        groups = self.group_builder(services)
        self.group_builder.reset_mock()
        self.assertEqual(len(groups), 10)
        self.assertTrue(all(len(group) == 2 for group in groups))
        self.assertEqual([group[0].text for group in groups], [row["target"] for row in services])
        self.assertEqual(set(full_folds), {0, 1, 2, 3, 4})
        for start in range(0, 15, 3):
            self.assertEqual(len(set(full_folds[start:start + 3])), 1)
        service_folds = [full_folds[i] for i in range(15) if i % 3 != 1]
        report = self.evaluate()
        self.assertEqual(self.neural.fit_predict.call_count, 5)
        self.role.fit_predict.assert_not_called()
        for fold, call in enumerate(self.neural.fit_predict.call_args_list):
            train, held, train_groups, held_groups = call.args
            train_indices = [i for i, assigned in enumerate(service_folds) if assigned != fold]
            held_indices = [i for i, assigned in enumerate(service_folds) if assigned == fold]
            self.assertEqual(train, [{key: services[i][key] for key in
                                     ("payload", "vertical", "target")} for i in train_indices])
            self.assertEqual(held, [{key: services[i][key] for key in
                                    ("payload", "vertical")} for i in held_indices])
            self.assertEqual(train_groups, [groups[i] for i in train_indices])
            self.assertEqual(held_groups, [groups[i] for i in held_indices])
            self.assertEqual(len(held), 2)
            self.assertEqual(len(train), 8)
        for call in self.group_builder.call_args_list:
            self.assertEqual(call.args[0], services)
        self.assertEqual(report["provenance"]["fold_sizes"], [2] * 5)
        self.assertEqual(report["provenance"]["clusters"], 5)
        self.assertEqual(report["provenance"]["full_train_rows"], 15)
        self.assertEqual(report["provenance"]["services_rows"], 10)

    def test_warm_cache_replays_identical_reports_and_numeric_aligned_outcomes(self):
        fingerprints, alignments = set(), set()
        for method in ("role", "bce", "choice", "masked"):
            with self.subTest(method=method):
                before_calls = self.calls()
                report = self.evaluate(method)
                self.assertEqual(self.calls() - before_calls, 5)
                before_bytes = self.snapshot()
                for cache_only in (True, False):
                    self.assertEqual(self.evaluate(method, cache_only=cache_only), report)
                # Default scored_outcomes must also be cache-only.
                outcomes = v12.scored_outcomes(self.rows, method=method)
                self.assertEqual(self.calls() - before_calls, 5)
                self.assertEqual(self.snapshot(), before_bytes)
                self.assertEqual(outcomes["clusters"], [[i, i + 1] for i in range(0, 10, 2)])
                self.assertEqual(outcomes["multi_candidate"], [1] * 10)
                self.assertEqual(outcomes["fold_ids"],
                                 [f for i, f in enumerate(solution.fold_ids(self.rows)) if i % 3 != 1])
                self.assertEqual(outcomes["outcomes"], [{"P": 1, "T": 1, "C": 1, "exact": 1}] * 10)
                self.assertEqual(set(outcomes), {"schema", "method", "seed", "fingerprint",
                                               "alignment_sha256", "fold_ids", "clusters",
                                               "multi_candidate", "outcomes"})
                for section in ("all", "multi_candidate"):
                    self.assertEqual(report["metrics"][section], {
                        "rows": 10, "P": 10, "T": 10, "C": 10, "FP": 0, "FN": 0,
                        "wrong": 0, "f1": 1.0, "precision": 1.0, "recall": 1.0})
                fingerprints.add(outcomes["fingerprint"])
                alignments.add(outcomes["alignment_sha256"])
        self.assertEqual(len(fingerprints), 4)
        self.assertEqual(len(alignments), 1)

    def test_cache_only_miss_never_calls_either_provider_or_publishes(self):
        for method in ("role", "bce", "choice", "masked"):
            with self.subTest(method=method), self.assertRaisesRegex(RuntimeError, "cache miss"):
                self.evaluate(method, cache_only=True)
            with self.assertRaisesRegex(RuntimeError, "cache miss"):
                v12.scored_outcomes(self.rows, method=method)
        self.assertEqual(self.calls(), 0)
        self.assertFalse(self.out.exists())
        self.evaluate()
        missing = next(self.out.glob("bce-seed-42-fold-4-*.json"))
        missing.unlink()
        before_bytes, before_calls = self.snapshot(), self.calls()
        with self.assertRaisesRegex(RuntimeError, "cache miss"):
            self.evaluate(cache_only=True)
        self.assertEqual(self.calls(), before_calls)
        self.assertEqual(self.snapshot(), before_bytes)

    def test_fingerprint_changes_refuse_old_caches_without_fitting(self):
        report = self.evaluate()
        before_bytes, before_calls = self.snapshot(), self.calls()
        original_folds = solution.fold_ids
        changed_target = copy.deepcopy(self.rows)
        changed_target[0]["target"] = "NONE"
        changed_payload = copy.deepcopy(self.rows)
        changed_payload[0]["payload"] = changed_payload[0]["payload"].replace("1000", "1009")
        cases = [
            ("source", patch.dict(self.sources, {"synthetic.py": "b" * 64}), self.rows, {}),
            ("runtime", patch.dict(self.runtime, {"synthetic": "runtime-2"}), self.rows, {}),
            ("assets", patch.dict(self.assets, {"synthetic": "assets-2"}), self.rows, {}),
            ("fold layout", patch.object(solution, "fold_ids", side_effect=lambda rows:
                                        [(f + 1) % 5 for f in original_folds(rows)]), self.rows, {}),
            ("candidate order", patch.object(v12.v6, "_groups", side_effect=lambda rows:
                                            [list(reversed(g)) for g in self.original_groups(rows)]),
             self.rows, {}),
        ]
        for name, context, rows, kwargs in cases:
            with self.subTest(change=name), context:
                with self.assertRaisesRegex(RuntimeError, "cache miss"):
                    v12.evaluate(rows, method="bce", cache_only=True, **kwargs)
            self.assertEqual(self.snapshot(), before_bytes)
            self.assertEqual(self.calls(), before_calls)
        for name, rows, method, seed in (
                ("row order", list(reversed(self.rows)), "bce", 42),
                ("target", changed_target, "bce", 42),
                ("payload", changed_payload, "bce", 42),
                ("method", self.rows, "masked", 42),
                ("seed", self.rows, "bce", 137)):
            with self.subTest(change=name), self.assertRaisesRegex(RuntimeError, "cache miss"):
                v12.evaluate(rows, method=method, seed=seed, cache_only=True)
            self.assertEqual(self.snapshot(), before_bytes)
            self.assertEqual(self.calls(), before_calls)
        self.assertEqual(self.evaluate(cache_only=True), report)

    def test_corrupt_cached_identity_fingerprint_and_scores_are_never_repaired(self):
        for method in ("bce", "choice"):
            self.evaluate(method)
            path = next(self.out.glob(f"{method}-seed-42-fold-0-*.json"))
            original = path.read_bytes()
            saved = json.loads(original)
            mutations = {
                "identity": lambda item: item["identity"].update(seed=137),
                "fingerprint": lambda item: item.update(fingerprint="0" * 64),
                "schema type": lambda item: item.update(schema=True),
                "row alignment": lambda item: item.update(probabilities=[]),
                "candidate alignment": lambda item: item["probabilities"].__setitem__(0, []),
                "boolean": lambda item: item["probabilities"][0].__setitem__(0, True),
                "negative": lambda item: item["probabilities"][0].__setitem__(0, -0.01),
                "above one": lambda item: item["probabilities"][0].__setitem__(0, 1.01),
                "string": lambda item: item["probabilities"][0].__setitem__(0, "0.8"),
            }
            if method == "choice":
                mutations["choice mass"] = lambda item: item["probabilities"].__setitem__(0, [0.8, 0.8])
            corruptions = {"invalid JSON": b"{", "bad checksum": original.replace(b'"sha256":"',
                                                                                 b'"sha256":"0', 1)}
            for name, value in (("nonfinite NaN", b"NaN"), ("nonfinite infinity", b"Infinity")):
                corruptions[name] = original.replace(b"0.8", value, 1)
            for name, mutate in mutations.items():
                altered = copy.deepcopy(saved)
                mutate(altered)
                corruptions[name] = signed_cache(altered)
            for name, contents in corruptions.items():
                with self.subTest(method=method, corruption=name):
                    path.write_bytes(contents)
                    before_bytes, before_calls = self.snapshot(), self.calls()
                    for cache_only in (True, False):
                        with self.assertRaises(ValueError):
                            self.evaluate(method, cache_only=cache_only)
                    self.assertEqual(self.calls(), before_calls)
                    self.assertEqual(self.snapshot(), before_bytes)
            path.write_bytes(original)
            self.evaluate(method, cache_only=True)

    def test_invalid_provider_scores_are_refused_before_cache_publication(self):
        builders = {
            "not rows": lambda groups: None,
            "missing row": lambda groups: [],
            "extra row": lambda groups: [[0.8, 0.2] for _ in groups] + [[]],
            "missing candidate": lambda groups: [[0.8] for _ in groups],
            "extra candidate": lambda groups: [[0.8, 0.1, 0.1] for _ in groups],
            "not candidate list": lambda groups: ["0.8" for _ in groups],
        }
        for value in (True, "0.8", None, -0.01, 1.01, math.nan, math.inf, -math.inf):
            builders[f"scalar {value!r}"] = lambda groups, value=value: [[value, 0.0] for _ in groups]
        for method in ("role", "bce", "choice", "masked"):
            for name, builder in builders.items():
                with self.subTest(method=method, corruption=name):
                    self.score_builder = builder
                    before_calls = self.calls()
                    with self.assertRaises(ValueError):
                        self.evaluate(method)
                    self.assertEqual(self.calls() - before_calls, 1)
                    self.assertEqual(self.snapshot(), {})
        self.score_builder = lambda groups: [[0.8, 0.8] for _ in groups]
        with self.assertRaisesRegex(ValueError, "mass exceeds one"):
            self.evaluate("choice")
        self.assertEqual(self.snapshot(), {})

    def test_fixed_thresholds_strict_boundary_and_method_specific_ties(self):
        # Expected values are literal contract oracles, not another call to the
        # driver's chooser (or v3/v9) to compute the expected answer.
        first = prices.Candidate("100", 0, 0, 3, 100, 1.0)
        larger = prices.Candidate("200", 0, 4, 7, 200, 1.0)
        repeat = prices.Candidate("100", 1, 0, 3, 100, 1.0)
        thresholds = {"role": 0.33, "bce": 0.25, "choice": 0.33, "masked": 0.25}
        self.assertEqual(v12.THRESHOLDS, thresholds)
        for method, threshold in thresholds.items():
            groups = [[first], [first], [first], [first, larger],
                      [first, repeat, larger], []]
            values = [[math.nextafter(threshold, 0.0)], [threshold],
                      [math.nextafter(threshold, 1.0)], [0.4, 0.4], [0.2, 0.2, 0.35], []]
            expected = ["NONE", "NONE", "100", "100" if method == "choice" else "200",
                        "100" if method == "choice" else "200", "NONE"]
            with self.subTest(method=method):
                self.assertEqual(v12._predictions(groups, values, method), expected)
                # Exercise the fixed boundary through complete OOF assembly and
                # metrics too: every occurrence equals the fixed threshold.
                self.score_builder = lambda groups, t=threshold: [[t] * len(g) for g in groups]
                report = self.evaluate(method)
                self.assertEqual(report["policy"]["threshold"], threshold)
                self.assertFalse(report["policy"]["ensemble"])
                self.assertFalse(report["policy"]["post_hoc_tuning"])
                self.assertEqual(report["metrics"]["all"]["P"], 0)
                self.assertEqual(report["metrics"]["all"]["FN"], 10)
                self.assertEqual(report["metrics"]["all"]["f1"], 0.0)
        self.assertEqual(self.calls(), 20)

    def test_occurrence_tiebreak_priority_is_value_confidence_message_then_offset(self):
        # Equal numeric values but different exact texts make all tie levels
        # observable, including stable order when every priority is identical.
        def candidate(text, value=100, confidence=1.0, index=0, start=0):
            return prices.Candidate(text, index, start, start + len(text), value, confidence)

        cases = [
            ([candidate("100", confidence=9, index=9, start=9), candidate("200", value=200)], "200"),
            ([candidate("0100", confidence=0.9, index=9, start=9), candidate("100")], "100"),
            ([candidate("0100", start=9), candidate("100", index=1)], "100"),
            ([candidate("0100"), candidate("100", start=1)], "100"),
            ([candidate("0100"), candidate("100")], "0100"),
        ]
        for method in ("role", "bce", "masked"):
            for group, expected in cases:
                with self.subTest(method=method, expected=expected, group=group):
                    self.assertEqual(v12._predictions([group], [[0.8, 0.8]], method), [expected])
        self.assertEqual(self.calls(), 0)


if __name__ == "__main__":
    unittest.main()
