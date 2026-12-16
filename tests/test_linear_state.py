"""CPU-only synthetic JSON round trips; no datasets, weights or model files."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from approaches.v2 import selector
from approaches.v3 import spans, v3
from approaches.v4 import focus
from approaches.v6 import linear_state, v6_meta


def _row(text, target="NONE"):
    return {"vertical": "Goods", "target": target,
            "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False)}


def _json(state):
    return json.loads(json.dumps(state, allow_nan=False))


class LinearStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [
            _row("Готов купить за 3200 рублей", "3200 рублей"),
            _row("Мой бюджет 6300 рублей", "6300 рублей"),
            _row("Куплю за 2700 рублей", "2700 рублей"),
            _row("Предлагаю 7300 рублей", "7300 рублей"),
            _row("Сделаете скидку 800 рублей?"),
            _row("Можно скидку 700 рублей?"),
            _row("Доставка стоит 400 рублей?"),
            _row("За пересылку 600 рублей?"),
        ]
        cls.held = [_row("Могу заплатить 8600 рублей, либо 5400 рублей"),
                    _row("Стоимость доставки 1200 рублей?"), _row("Здравствуйте")]
        cls.groups = v3._prepare(cls.rows, spans)
        cls.held_groups = v3._prepare(cls.held, spans)
        cls.prepared = focus._prepare(cls.rows, cls.groups)
        cls.held_prepared = focus._prepare(cls.held, cls.held_groups)
        cls.labels = [int(candidate.text == row["target"])
                      for row, group in zip(cls.rows, cls.groups) for candidate in group]
        assert set(cls.labels) == {0, 1}
        cls.focus_model = focus._fit_prepared(cls.prepared, cls.labels)
        cls.slim_model = selector._fit(cls.rows, selector._prepare(cls.rows))
        cls.features = [{"bias": 1., "score": .1, "vertical": "Goods"},
                        {"bias": 1., "score": .9, "vertical": "Services"},
                        {"bias": 1., "score": .2, "vertical": "Goods"},
                        {"bias": 1., "score": .8, "vertical": "Services"}]

    def assert_array_identical(self, before, after):
        self.assertEqual(before.dtype, after.dtype)
        self.assertEqual(before.shape, after.shape)
        np.testing.assert_array_equal(before, after)
        self.assertFalse(np.shares_memory(before, after))

    def assert_vocabulary_identical(self, before, after):
        self.assertEqual(before.vocabulary_, after.vocabulary_)
        self.assertEqual(before.dtype, after.dtype)
        for name, index in before.vocabulary_.items():
            restored_name = next(key for key in after.vocabulary_ if key == name)
            self.assertIs(type(name), type(restored_name))
            self.assertIs(type(index), type(after.vocabulary_[name]))
        self.assertIsNot(before.vocabulary_, after.vocabulary_)

    def test_actual_slim_selector_probabilities_and_outputs_identical(self):
        before = self.slim_model
        state = linear_state.dump_linear(before)
        after = linear_state.load_linear(_json(state))
        self.assertIs(type(after), tuple)
        self.assert_vocabulary_identical(before[0], after[0])
        self.assertEqual(before[0].feature_names_, after[0].feature_names_)
        self.assertEqual(before[1].get_params(), after[1].get_params())
        features = [f for _, values in selector._prepare(self.held) for f in values]
        np.testing.assert_array_equal(before[1].predict_proba(before[0].transform(features)),
                                      after[1].predict_proba(after[0].transform(features)))
        self.assertEqual(selector._apply(before, selector._prepare(self.held)),
                         selector._apply(after, selector._prepare(self.held)))
        self.assertEqual(state, linear_state.dump_linear(after))
        for name in ("classes_", "coef_", "intercept_", "n_iter_"):
            self.assert_array_identical(getattr(before[1], name), getattr(after[1], name))

    def test_actual_meta_with_and_without_intercept(self):
        for intercept in (True, False):
            with self.subTest(intercept=intercept):
                before = v6_meta._fit(self.features, [0, 1, 0, 1],
                                      [.5, 1., .5, 1.], c=.7, intercept=intercept)
                after = linear_state.load_linear(_json(linear_state.dump_linear(before)))
                self.assertEqual(v6_meta._prob(before, self.features + [{"unseen": 1.}]),
                                 v6_meta._prob(after, self.features + [{"unseen": 1.}]))
                self.assertEqual(before[1].get_params(), after[1].get_params())
                self.assertIs(type(before[1].intercept_), type(after[1].intercept_))
                np.testing.assert_array_equal(before[1].intercept_, after[1].intercept_)
                self.assertEqual(v6_meta._prob(after, []), [])

    def test_actual_focus_tuple_predictions_and_transforms_identical(self):
        before = self.focus_model
        state = linear_state.dump_focus(before)
        after = linear_state.load_focus(_json(state))
        self.assertIs(type(after), tuple)
        self.assertEqual(len(after), 4)
        self.assertEqual(focus._predict_prepared(before, self.held_prepared),
                         focus._predict_prepared(after, self.held_prepared))
        self.assertEqual(focus._predict_prepared(after, []), [])
        self.assertEqual(state, linear_state.dump_focus(after))
        for index, column in ((0, 2), (1, 0), (2, 1)):
            self.assert_vocabulary_identical(before[index], after[index])
            self.assertEqual(before[index].get_params(), after[index].get_params())
            values = [item[column] for item in self.held_prepared]
            a, b = before[index].transform(values), after[index].transform(values)
            self.assertEqual(a.dtype, b.dtype)
            np.testing.assert_array_equal(a.toarray(), b.toarray())
        for index in (1, 2):
            self.assert_array_identical(before[index].idf_, after[index].idf_)
            self.assertEqual(before[index].fixed_vocabulary_, after[index].fixed_vocabulary_)
            self.assertEqual(before[index]._tfidf.n_features_in_,
                             after[index]._tfidf.n_features_in_)
        self.assertEqual(after[1].analyzer, focus._char_ngrams)
        for name in ("classes_", "coef_", "intercept_", "n_iter_"):
            self.assert_array_identical(getattr(before[3], name), getattr(after[3], name))

    def test_actual_empty_and_single_class_constants(self):
        for rows, expected in (([], 0.), ([_row("Здравствуйте")], 0.),
                               ([_row("Доставка 400 рублей?")], 0.),
                               ([_row("Куплю за 3200 рублей", "3200 рублей")], 1.)):
            with self.subTest(expected=expected, rows=len(rows)):
                pair = selector._fit(rows, selector._prepare(rows))
                self.assertEqual(pair, (None, expected))
                restored = linear_state.load_linear(_json(linear_state.dump_linear(pair)))
                self.assertEqual(restored, pair)
                self.assertIs(type(restored[1]), float)
                self.assertEqual(selector._apply(pair, selector._prepare(self.held)),
                                 selector._apply(restored, selector._prepare(self.held)))
                meta = v6_meta._fit([], [] if not rows else [int(expected)])
                self.assertEqual(linear_state.load_linear(_json(linear_state.dump_linear(meta))), meta)
                groups = v3._prepare(rows, spans)
                actual = focus.fit_predict(rows, self.held, groups, self.held_groups)
                scalar = linear_state.load_focus(_json(linear_state.dump_focus(expected)))
                self.assertIs(type(scalar), float)
                self.assertEqual(actual, [[scalar] * len(group) for group in self.held_groups])

    def test_integer_feature_names_are_not_coerced_to_strings(self):
        before = v6_meta._fit([{2: 1., 7: .1}, {2: .1, 7: 1.}], [0, 1])
        after = linear_state.load_linear(_json(linear_state.dump_linear(before)))
        self.assert_vocabulary_identical(before[0], after[0])
        self.assertEqual(v6_meta._prob(before, [{2: .4, 7: .8}]),
                         v6_meta._prob(after, [{2: .4, 7: .8}]))

    def test_json_state_and_loaded_buffers_are_owned(self):
        state = linear_state.dump_focus(self.focus_model)
        original = _json(state)
        restored = linear_state.load_focus(state)
        state["chars"]["idf"]["data"][0] += 1
        state["numeric"]["vocabulary"]["names"][0] = "changed"
        state["classifier"]["coef"]["data"][0][0] += 1
        self.assertEqual(linear_state.dump_focus(restored), original)
        self.assertEqual(linear_state.dump_focus(self.focus_model), original)

    def test_load_never_fits_models_or_learned_transforms(self):
        state = _json(linear_state.dump_focus(self.focus_model))
        with patch.object(focus.DictVectorizer, "fit", side_effect=AssertionError), \
             patch.object(focus.TfidfVectorizer, "fit", side_effect=AssertionError), \
             patch.object(focus.LogisticRegression, "fit", side_effect=AssertionError):
            self.assertEqual(focus._predict_prepared(linear_state.load_focus(state), self.held_prepared),
                             focus._predict_prepared(self.focus_model, self.held_prepared))

    def test_malformed_linear_state_is_rejected(self):
        valid = linear_state.dump_linear(self.slim_model)

        def cases():
            yield None
            yield []
            yield {**valid, "schema": True}
            yield {**valid, "kind": "os.system"}
            yield {**valid, "__reduce__": ["os.system", "ignored"]}
            for path, value in [
                (("numeric", "dtype"), "object"),
                (("numeric", "vocabulary", "index_dtype"), "uint64"),
                (("numeric", "vocabulary", "names"), ["duplicate", "duplicate"]),
                (("numeric", "vocabulary", "names"), [True]),
                (("numeric", "vocabulary", "names"), [{"callable": "ignored"}]),
                (("classifier", "n_features_in"), 1),
                (("classifier", "C"), 0),
                (("classifier", "C"), float("inf")),
                (("classifier", "fit_intercept"), 1),
                (("classifier", "classes", "data"), [1, 0]),
                (("classifier", "classes", "data"), [0, 2]),
                (("classifier", "classes", "data"), [0, 1.]),
                (("classifier", "classes", "data"), [0, 2 ** 80]),
                (("classifier", "classes", "dtype"), "O"),
                (("classifier", "coef", "shape"), [1, 2 ** 40]),
                (("classifier", "coef", "shape"), [True, valid["classifier"]["n_features_in"]]),
                (("classifier", "coef", "data"), [[float("nan")]]),
                (("classifier", "intercept", "data"), [float("inf")]),
                (("classifier", "intercept", "data"), [float("-inf")]),
                (("classifier", "intercept", "data"), ["1.0"]),
                (("classifier", "intercept", "data"), [True]),
                (("classifier", "intercept", "data"), [10 ** 400]),
                (("classifier", "n_iter", "data"), [-1]),
                (("classifier", "n_iter", "data"), [1001]),
            ]:
                state = copy.deepcopy(valid)
                parent = state
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                yield state

        for index, state in enumerate(cases()):
            with self.subTest(case=index), self.assertRaises(ValueError):
                linear_state.load_linear(state)

    def test_malformed_focus_state_is_rejected(self):
        valid = linear_state.dump_focus(self.focus_model)
        for path, value in [
            (("chars", "analyzer"), "os.system"),
            (("words", "vocabulary", "names"), [1]),
            (("chars", "idf", "dtype"), "float64"),
            (("chars", "idf", "shape"), [1]),
            (("numeric", "dtype"), "float64"),
            (("classifier", "C"), 1.),
            (("classifier", "fit_intercept"), False),
            (("classifier", "n_features_in"), 3),
        ]:
            state = copy.deepcopy(valid)
            parent = state
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                linear_state.load_focus(state)
        for bad in (float("nan"), float("inf"), -.1, 1.1, True, "0.5"):
            state = {"schema": 1, "kind": "constant", "value": bad}
            for loader in (linear_state.load_linear, linear_state.load_focus):
                with self.subTest(value=bad, loader=loader), self.assertRaises(ValueError):
                    loader(state)
        for bad in (float("nan"), .5, float("inf")):
            state = copy.deepcopy(valid)
            state["chars"]["idf"]["data"][0] = bad
            with self.subTest(idf=bad), self.assertRaises(ValueError):
                linear_state.load_focus(state)

    def test_objects_and_object_dtype_cannot_be_reconstructed(self):
        class Trap:
            def __array__(self, *args, **kwargs):
                raise AssertionError("Object conversion must never run")

            def __float__(self):
                raise AssertionError("Object conversion must never run")

        state = linear_state.dump_linear(self.slim_model)
        state["classifier"]["intercept"]["data"][0] = Trap()
        with self.assertRaises(ValueError):
            linear_state.load_linear(state)
        state["classifier"]["intercept"]["data"] = np.array([1.])
        with self.assertRaises(ValueError):
            linear_state.load_linear(state)

    def test_dump_rejects_unallowlisted_settings_and_nonfinite_models(self):
        pair = copy.deepcopy(self.slim_model)
        pair[0].separator = ":"
        with self.assertRaises(ValueError):
            linear_state.dump_linear(pair)
        pair = copy.deepcopy(self.slim_model)
        pair[1].solver = "lbfgs"
        with self.assertRaises(ValueError):
            linear_state.dump_linear(pair)
        pair = copy.deepcopy(self.slim_model)
        pair[1].coef_[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            linear_state.dump_linear(pair)
        model = copy.deepcopy(self.focus_model)
        model[1].analyzer = "char"
        with self.assertRaises(ValueError):
            linear_state.dump_focus(model)
        for bad in ((None, float("nan")), (None, True), (None, -1.)):
            with self.subTest(pair=bad), self.assertRaises(ValueError):
                linear_state.dump_linear(bad)


if __name__ == "__main__":
    unittest.main()
