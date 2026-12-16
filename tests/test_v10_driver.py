"""CPU-only regression contracts for the V10 driver and strong provider."""

import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from approaches.v1 import prices
from approaches.common import solution
from approaches.v6 import v6
from approaches.v6 import v6_base
from approaches.v10 import v10
from approaches.v10 import v10_strong


def fixture():
    rows, groups = [], []
    for i in range(30):
        text = f"100 100 200 unique-marker-{i}"
        rows.append({"chat_id": f"private-id-{i}",
                     "vertical": "Goods" if i % 3 == 0 else "Services",
                     "payload": json.dumps([{"side": False, "text": text}]),
                     "target": "100"})
        groups.append([prices.Candidate(t, 0, start, start + 3, int(t), 1.0)
                       for t, start in (("100", 0), ("100", 4), ("200", 8))])
    # Cross-vertical ID component must remain together in the full assignment.
    rows[1]['chat_id'] = rows[0]['chat_id']
    return rows, groups


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.groups = fixture()
        self.folds = solution.fold_ids(self.rows)
        self.services = [i for i, row in enumerate(self.rows) if row['vertical'] == 'Services']
        self.assertEqual(set(self.folds), set(range(5)))
        self.assertEqual({self.folds[i] for i in self.services}, set(range(5)))
        self.assertEqual(self.folds[0], self.folds[1])

    def test_grouped_nested_driver_alignment_privacy_and_veto(self):
        rows, groups, folds = self.rows, self.groups, self.folds
        oof_calls, verifier_calls, measured = [], [], []

        def fake_oof(given_rows, given_groups, given_folds, *, outer=None, cache_dir=None):
            self.assertEqual(given_rows, rows)
            self.assertEqual(given_groups, groups)
            self.assertEqual(given_folds, folds)
            oof_calls.append(outer)
            return {name: [[] if outer is not None and folds[i] == outer else
                           ([0.8, 0.7, 0.1] if outer is None else
                            [0.4 + outer / 100, 0.3, 0.1])
                           for i in range(len(rows))] for name in v6.BASE_NAMES}

        def fake_verify(train, train_groups, train_scores, held, held_groups, held_scores):
            outer = folds[next(i for i, row in enumerate(rows) if row['payload'] == held[0]['payload'])]
            train_indexes = [i for i in self.services if folds[i] != outer]
            held_indexes = [i for i in self.services if folds[i] == outer]
            self.assertEqual(train, [v10._features([rows[i]], training=True)[0] for i in train_indexes])
            self.assertEqual(held, [v10._features([rows[i]])[0] for i in held_indexes])
            self.assertEqual(train_groups, [groups[i] for i in train_indexes])
            self.assertEqual(held_groups, [groups[i] for i in held_indexes])
            for scores in train_scores:
                self.assertAlmostEqual(scores[0], 0.4 + outer / 100)
            for scores in held_scores:
                self.assertAlmostEqual(scores[0], 0.8)
            verifier_calls.append(outer)
            return ['100'] * len(held)

        strong_values = [[0.15, 0.15, 0.9], [0.14, 0.151, 0.9],
                         [0.0, 0.0, 0.9], [0.151, 0.0, 0.9]]
        raw = [strong_values[i % 4] for i in range(len(self.services))]
        original_metrics = v10._metrics

        def capture_metrics(service_rows, predictions):
            if len(service_rows) == len(self.services):
                measured.append(list(predictions))
            return original_metrics(service_rows, predictions)

        with ExitStack() as stack:
            stack.enter_context(patch.object(v6, '_groups', return_value=groups))
            stack.enter_context(patch.object(v6_base, 'oof', side_effect=fake_oof))
            stack.enter_context(patch.object(v10.v10_verify, 'verify', side_effect=fake_verify))
            provider = stack.enter_context(patch.object(v10_strong, 'strong_oof', return_value=raw))
            stack.enter_context(patch.object(v10, '_metrics', side_effect=capture_metrics))
            stack.enter_context(patch.object(v10, '_sources', return_value={}))
            stack.enter_context(patch.object(v10, 'BOOTSTRAP_SAMPLES', 40))
            report = v10.evaluate(rows, cache_dir=Path('unused-synthetic-cache'), strong=True, cache_only=True)
        self.assertEqual(oof_calls, [None, 0, 1, 2, 3, 4])
        self.assertEqual(verifier_calls, list(range(5)))
        provider.assert_called_once_with(rows, groups, folds, cache_only=True)
        self.assertEqual(measured[-1], ['NONE' if i % 4 in (0, 2) else '100'
                                         for i in range(len(self.services))])
        self.assertEqual(report['provenance']['fold_sizes'], [folds.count(i) for i in range(5)])
        self.assertEqual(report['methods']['v5']['rows'], len(self.services))
        self.assertEqual(len(report['methods']['verify']['folds']), 5)
        serialized = json.dumps(report)
        for row in rows:
            self.assertNotIn(row['chat_id'], serialized)
            self.assertNotIn(row['payload'], serialized)
        self.assertNotIn('unique-marker', serialized)

    def test_base_cache_only_guards_misses_in_ordinary_and_inner(self):
        for miss_outer in (None, 2):
            def oof(rows, groups, folds, *, outer=None, cache_dir=None):
                if outer == miss_outer:
                    return v6_base.fit_predict([], [], [], [])
                return {name: [[] if outer is not None and folds[i] == outer else [0.1]*3
                               for i in range(len(rows))] for name in v6.BASE_NAMES}
            with self.subTest(miss_outer=miss_outer), patch.object(v6_base, 'oof', side_effect=oof):
                with self.assertRaisesRegex(RuntimeError, 'cache-only'):
                    v10._base_scores(self.rows, self.groups, self.folds, Path('unused'), True)

    def test_invalid_base_and_inner_cache_rejected(self):
        for bad in ('keys', 'nan', 'held'):
            def oof(rows, groups, folds, *, outer=None, cache_dir=None):
                out = {name: [[] if outer is not None and folds[i] == outer else [0.1]*3
                              for i in range(len(rows))] for name in v6.BASE_NAMES}
                if bad == 'keys':
                    out.pop('neural')
                elif bad == 'nan':
                    out['neural'][0][0] = float('nan')
                elif outer == 0:
                    out['neural'][folds.index(0)] = [0.1]*3
                return out
            with self.subTest(bad=bad), patch.object(v6_base, 'oof', side_effect=oof):
                with self.assertRaises(ValueError):
                    v10._base_scores(self.rows, self.groups, self.folds, Path('unused'), True)

    def test_strong_cache_miss_precedes_verifier(self):
        ordinary = {name: [[0.1]*3 for _ in self.rows] for name in v6.BASE_NAMES}
        with patch.object(v6, '_groups', return_value=self.groups), \
             patch.object(v10, '_base_scores', return_value=(ordinary, [])), \
             patch.object(v10_strong, 'strong_oof', side_effect=RuntimeError('miss')), \
             patch.object(v10.v10_verify, 'verify') as verify:
            with self.assertRaisesRegex(RuntimeError, 'miss'):
                v10.evaluate(self.rows, cache_dir=Path('unused'), strong=True, cache_only=True)
            verify.assert_not_called()

    def test_driver_rejects_misaligned_strong_scores_before_verifier(self):
        ordinary = {name: [[0.1]*3 for _ in self.rows] for name in v6.BASE_NAMES}
        for bad in ([], [[0.1]] * len(self.services),
                    [[float('nan'), 0.1, 0.1]] * len(self.services)):
            with self.subTest(bad=bad[:1]), patch.object(v6, '_groups', return_value=self.groups), \
                 patch.object(v10, '_base_scores', return_value=(ordinary, [])), \
                 patch.object(v10_strong, 'strong_oof', return_value=bad), \
                 patch.object(v10.v10_verify, 'verify') as verify:
                with self.assertRaises(ValueError):
                    v10.evaluate(self.rows, cache_dir=Path('unused'), strong=True, cache_only=True)
                verify.assert_not_called()

    def test_bootstrap_connected_components_and_paired_determinism(self):
        rows = [dict(row) for row in self.rows[:4]]
        rows[0]['vertical'], rows[1]['vertical'], rows[2]['vertical'] = 'Services', 'Goods', 'Services'
        rows[1]['chat_id'] = rows[0]['chat_id']
        rows[2]['payload'] = rows[1]['payload']
        clusters = v10._clusters(rows, [0, 2, 3])
        self.assertIn([0, 1], clusters)
        self.assertIn([2], clusters)
        service_rows = [rows[i] for i in (0, 2, 3)]
        predictions = {'v5': ['100', 'NONE', '100'], 'same': ['100', 'NONE', '100'],
                       'reject': ['NONE', 'NONE', 'NONE']}
        with patch.object(v10, 'BOOTSTRAP_SAMPLES', 100):
            first = v10._bootstrap(service_rows, predictions, clusters)
            self.assertEqual(first, v10._bootstrap(service_rows, predictions, clusters))
        self.assertEqual(first['same'], {'low': 0.0, 'high': 0.0})
        self.assertLessEqual(first['reject']['high'], 0)
        self.assertEqual(v10._f1((0, 0, 0)), 0.0)


class StrongTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache_dir = root / 'strong'
        self.cache_dir.mkdir()
        self.enterContext(patch.object(v10_strong, 'ROOT', root))
        self.enterContext(patch.object(v10_strong, 'CACHE', self.cache_dir))

    def test_cache_integrity_and_invalid_probabilities(self):
        group = [[object(), object()]]
        good = {'fingerprint': 'fp', 'probabilities': [[0.1, 0.2]]}
        good['checksum'] = v10_strong._digest(good['probabilities'])
        cases = [good, {**good, 'fingerprint': 'other'}, {**good, 'checksum': 'bad'},
                 {**good, 'extra': 1}]
        for values in ([[0.1]], [[True, 0.2]], [[-0.1, 0.2]], [[float('nan'), 0.2]], [[1.1, 0.2]]):
            cases.append({'fingerprint': 'fp', 'probabilities': values, 'checksum': 'ignored'})
        path = self.cache_dir / 'fold.json'
        for index, data in enumerate(cases):
            if index >= 4 and index != 7:
                data['checksum'] = v10_strong._digest(data['probabilities'])
            with self.subTest(index=index):
                path.write_bytes(json.dumps(data).encode())
                actual = v10_strong._read_cache(path, 'fp', group)
                self.assertEqual(actual, [[0.1, 0.2]] if index == 0 else None)
        path.write_bytes(b'{bad')
        self.assertIsNone(v10_strong._read_cache(path, 'fp', group))
        with self.assertRaises(ValueError):
            v10_strong._check([[float('nan'), 0.2]], group)

    def test_strong_full_folds_training_isolation_and_cache_only(self):
        rows, groups = fixture()
        folds = solution.fold_ids(rows)
        calls = []
        cache = {}

        def fit(train, held, train_groups, held_groups, *, progress):
            calls.append((train, held))
            self.assertTrue(all(set(r) == {'payload', 'vertical', 'target'} for r in train))
            self.assertTrue(all(set(r) == {'payload', 'vertical'} for r in held))
            self.assertEqual(len(train), len(train_groups))
            self.assertEqual(len(held), len(held_groups))
            if held:
                fold = folds[next(i for i, r in enumerate(rows) if r['payload'] == held[0]['payload'])]
                self.assertEqual([r['payload'] for r in train], [r['payload'] for i, r in enumerate(rows) if folds[i] != fold])
                self.assertEqual([r['payload'] for r in held], [r['payload'] for i, r in enumerate(rows) if folds[i] == fold and r['vertical'] == 'Services'])
            return [[int(json.loads(r['payload'])[0]['text'].split('-')[-1]) / 100,
                     0.3, 0.4] for r in held]

        def read(path, fingerprint, held_groups):
            return cache.get(str(path))

        def write(path, data):
            cache[str(path)] = data['probabilities']

        with ExitStack() as stack:
            stack.enter_context(patch.object(v10_strong, '_file_hash', return_value='pin'))
            stack.enter_context(patch.object(v10_strong.prepare_v10, 'FILES', {'mock': ('unused', 'pin')}))
            stack.enter_context(patch.object(v10_strong, '_runtime', return_value={'cpu': True}))
            stack.enter_context(patch.object(v10_strong, '_read_cache', side_effect=read))
            stack.enter_context(patch.object(v10_strong, '_atomic', side_effect=write))
            model = stack.enter_context(patch.object(v10_strong.v10_model, 'fit_predict', side_effect=fit))
            stack.enter_context(redirect_stdout(StringIO()))
            with self.assertRaisesRegex(RuntimeError, 'cache'):
                v10_strong.strong_oof(rows, groups, folds, cache_only=True)
            model.assert_not_called()
            result = v10_strong.strong_oof(rows, groups, folds)
            self.assertEqual(len(calls), 5)
            self.assertEqual(result, [[i / 100, 0.3, 0.4] for i, r in enumerate(rows)
                                      if r['vertical'] == 'Services'])
            self.assertEqual(v10_strong.strong_oof(rows, groups, folds, cache_only=True), result)
            self.assertEqual(model.call_count, 5)
            with self.assertRaises(ValueError):
                v10_strong.strong_oof(rows, groups, [(f + 1) % 5 for f in folds], cache_only=True)


if __name__ == '__main__':
    unittest.main()
