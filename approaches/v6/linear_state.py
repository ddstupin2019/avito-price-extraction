"""Allowlisted, inference-only JSON state for the V6 sparse CPU learners.

No files, compression, imports selected by data, pickle, or general object-state
restoration live here. The caller owns JSON parsing, gzip, integrity/version
checks and file-size limits. Numeric buffers become owned JSON-native lists;
loading accepts only built-in JSON containers/scalars and explicit safe dtypes.

``dump_linear`` / ``load_linear`` use selector._fit/v6_meta._fit's pair:
``(DictVectorizer, LogisticRegression)`` or ``(None, probability)``.
``dump_focus`` / ``load_focus`` use focus._fit_prepared's exact four-tuple:
``(numeric, chars, words, classifier)``. A constant focus model is represented
by a scalar probability (focus.fit_predict has no fitted constant estimator).
The returned estimators are for prediction, not resumed training.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from approaches.v4 import focus


_SCHEMA = 1
_FLOATS = {"float32": np.float32, "float64": np.float64}
_INTS = {"int32": np.int32, "int64": np.int64}
_DTYPES = {**_FLOATS, **_INTS}


def _record(value, keys):
    if (type(value) is not dict or any(type(key) is not str for key in value)
            or set(value) != set(keys)):
        raise ValueError("Unexpected state fields")
    return value


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("Expected a JSON number")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError("Number outside finite range") from exc
    if not finite:
        raise ValueError("Numbers must be finite")
    return value


def _probability(value):
    value = _number(value)
    if not 0 <= value <= 1:
        raise ValueError("Constant probability outside [0, 1]")
    return float(value)


def _array(state, shape, dtypes):
    _record(state, ("dtype", "shape", "data"))
    dtype = state["dtype"]
    if type(dtype) is not str or dtype not in dtypes:
        raise ValueError("Unexpected numeric dtype")
    if (type(state["shape"]) is not list
            or any(type(size) is not int for size in state["shape"])
            or state["shape"] != list(shape)):
        raise ValueError("Numeric shape mismatch")

    def validate(data, dimensions):
        if not dimensions:
            _number(data)
            if dtype in _INTS:
                limits = np.iinfo(_INTS[dtype])
                if type(data) is not int or not limits.min <= data <= limits.max:
                    raise ValueError("Integer buffer value out of range")
            elif abs(data) > np.finfo(_FLOATS[dtype]).max:
                raise ValueError("Float buffer value out of range")
            return
        if type(data) is not list or len(data) != dimensions[0]:
            raise ValueError("Numeric data dimensions mismatch")
        for item in data:
            validate(item, dimensions[1:])

    # Validate every scalar before NumPy can inspect any user-supplied object.
    validate(state["data"], shape)
    return np.array(state["data"], dtype=_DTYPES[dtype], copy=True)


def _dump_array(value, shape, dtypes):
    # liblinear's intercept-free fit exposes a Python float, not an array.
    if shape == () and type(value) is float:
        state = {"dtype": "float64", "shape": [], "data": value}
    elif type(value) is np.ndarray:
        state = {"dtype": value.dtype.name, "shape": list(value.shape),
                 "data": value.tolist()}
    else:
        raise ValueError("Expected a numeric ndarray")
    _array(state, shape, dtypes)
    return state


def _vocabulary(state, *, text=False):
    _record(state, ("names", "index_dtype"))
    names, dtype = state["names"], state["index_dtype"]
    if (type(names) is not list or not names
            or any(type(name) not in ((str,) if text else (str, int)) for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Vocabulary must contain unique typed names")
    if type(dtype) is not str or dtype not in ("python-int", "int32", "int64"):
        raise ValueError("Unexpected vocabulary index dtype")
    integer = int if dtype == "python-int" else _INTS[dtype]
    if dtype != "python-int" and len(names) - 1 > np.iinfo(integer).max:
        raise ValueError("Vocabulary indices out of range")
    return list(names), {name: integer(index) for index, name in enumerate(names)}


def _dump_vocabulary(vectorizer, *, text=False):
    vocabulary = getattr(vectorizer, "vocabulary_", None)
    if type(vocabulary) is not dict or not vocabulary:
        raise ValueError("Expected a nonempty fitted vocabulary")
    names = [None] * len(vocabulary)
    dtype = None
    for name, index in vocabulary.items():
        current = {int: "python-int", np.int32: "int32", np.int64: "int64"}.get(type(index))
        if (current is None or (dtype is not None and current != dtype)
                or not 0 <= index < len(names) or names[index] is not None):
            raise ValueError("Vocabulary indices must be a typed permutation")
        dtype = current
        names[index] = name
    state = {"names": names, "index_dtype": dtype}
    _vocabulary(state, text=text)
    return state


def _dict_vectorizer(dtype):
    return DictVectorizer(dtype=dtype, sparse=True, sort=True, separator="=")


def _dump_dict(vectorizer, dtype):
    expected = _dict_vectorizer(dtype)
    if (type(vectorizer) is not DictVectorizer
            or vectorizer.get_params() != expected.get_params()):
        raise ValueError("Unsupported DictVectorizer settings")
    vocabulary = _dump_vocabulary(vectorizer)
    if vectorizer.feature_names_ != vocabulary["names"]:
        raise ValueError("Feature names do not match vocabulary indices")
    return {"dtype": np.dtype(dtype).name, "vocabulary": vocabulary}


def _load_dict(state, dtype):
    _record(state, ("dtype", "vocabulary"))
    if type(state["dtype"]) is not str or state["dtype"] != np.dtype(dtype).name:
        raise ValueError("Unexpected DictVectorizer dtype")
    names, vocabulary = _vocabulary(state["vocabulary"])
    vectorizer = _dict_vectorizer(dtype)
    vectorizer.feature_names_ = names
    vectorizer.vocabulary_ = vocabulary
    return vectorizer


def _tfidf(kind):
    common = {"min_df": focus.MIN_DF, "sublinear_tf": True,
              "dtype": np.float32, "lowercase": False}
    if kind == "chars":
        return TfidfVectorizer(analyzer=focus._char_ngrams,
                               max_features=focus.CHAR_FEATURES, **common)
    return TfidfVectorizer(token_pattern=r"(?u)\S+",
                           max_features=focus.WORD_FEATURES, **common)


def _dump_tfidf(vectorizer, kind):
    expected = _tfidf(kind)
    if (type(vectorizer) is not TfidfVectorizer
            or vectorizer.get_params() != expected.get_params()
            or getattr(vectorizer, "fixed_vocabulary_", None) is not False):
        raise ValueError("Unsupported focus TF-IDF settings")
    vocabulary = _dump_vocabulary(vectorizer, text=True)
    size = len(vocabulary["names"])
    if (size > expected.max_features or vectorizer._tfidf.n_features_in_ != size
            or vectorizer._tfidf.get_params() != {
                "norm": "l2", "smooth_idf": True, "sublinear_tf": True, "use_idf": True}):
        raise ValueError("Inconsistent fitted TF-IDF state")
    idf = _dump_array(vectorizer.idf_, (size,), ("float32",))
    if any(value < 1 for value in idf["data"]):
        raise ValueError("Smoothed IDFs must be at least one")
    return {"dtype": "float32", "vocabulary": vocabulary, "idf": idf}


def _load_tfidf(state, kind):
    _record(state, ("dtype", "vocabulary", "idf"))
    if type(state["dtype"]) is not str or state["dtype"] != "float32":
        raise ValueError("Unexpected TF-IDF dtype")
    _, vocabulary = _vocabulary(state["vocabulary"], text=True)
    vectorizer = _tfidf(kind)
    size = len(vocabulary)
    if size > vectorizer.max_features:
        raise ValueError("Focus vocabulary exceeds fixed feature limit")
    idf = _array(state["idf"], (size,), ("float32",))
    if np.any(idf < 1):
        raise ValueError("Smoothed IDFs must be at least one")
    vectorizer.vocabulary_ = vocabulary
    # The public setter creates the fixed TfidfTransformer, preserving float32.
    vectorizer.idf_ = idf
    vectorizer.fixed_vocabulary_ = False
    vectorizer._tfidf.n_features_in_ = size
    return vectorizer


def _classifier(c, intercept, *, focused):
    c = _number(c)
    if c <= 0 or type(intercept) is not bool:
        raise ValueError("Invalid logistic settings")
    if focused and (c != focus.REGULARIZATION or not intercept):
        raise ValueError("Unexpected focus logistic settings")
    return LogisticRegression(C=c, fit_intercept=intercept, solver="liblinear",
                              penalty="l2", random_state=42, tol=1e-4,
                              max_iter=focus.MAX_ITER if focused else 1000)


def _dump_classifier(classifier, size, *, focused=False):
    if type(classifier) is not LogisticRegression:
        raise ValueError("Expected the allowlisted logistic classifier")
    expected = _classifier(classifier.C, classifier.fit_intercept, focused=focused)
    if classifier.get_params() != expected.get_params():
        raise ValueError("Unsupported logistic settings")
    if type(classifier.n_features_in_) is not int or classifier.n_features_in_ != size:
        raise ValueError("Classifier feature count mismatch")
    state = {
        "C": float(classifier.C), "fit_intercept": classifier.fit_intercept,
        "n_features_in": size,
        "classes": _dump_array(classifier.classes_, (2,), _INTS),
        "coef": _dump_array(classifier.coef_, (1, size), _FLOATS),
        "intercept": _dump_array(classifier.intercept_,
                                  (1,) if classifier.fit_intercept else (), _FLOATS),
        "n_iter": _dump_array(classifier.n_iter_, (1,), _INTS),
    }
    _load_classifier(state, size, focused=focused)
    return state


def _load_classifier(state, size, *, focused=False):
    _record(state, ("C", "fit_intercept", "n_features_in", "classes", "coef",
                    "intercept", "n_iter"))
    if type(state["n_features_in"]) is not int or state["n_features_in"] != size:
        raise ValueError("Classifier feature count mismatch")
    classifier = _classifier(state["C"], state["fit_intercept"], focused=focused)
    classes = _array(state["classes"], (2,), _INTS)
    if classes.tolist() != [0, 1]:
        raise ValueError("Expected ordered binary classes [0, 1]")
    coef = _array(state["coef"], (1, size), _FLOATS)
    intercept = _array(state["intercept"],
                       (1,) if classifier.fit_intercept else (), _FLOATS)
    n_iter = _array(state["n_iter"], (1,), _INTS)
    if np.any(n_iter < 0) or np.any(n_iter > classifier.max_iter):
        raise ValueError("Invalid iteration count")
    if not classifier.fit_intercept and np.any(intercept != 0):
        raise ValueError("Nonzero intercept for an intercept-free classifier")
    classifier.classes_ = classes
    classifier.coef_ = coef
    classifier.intercept_ = intercept if classifier.fit_intercept else float(intercept)
    classifier.n_iter_ = n_iter
    classifier.n_features_in_ = size
    return classifier


def _header(state, kind):
    if type(state) is not dict:
        raise ValueError("Expected a JSON state record")
    if type(state.get("schema")) is not int or state["schema"] != _SCHEMA:
        raise ValueError("Unsupported linear state schema")
    if type(state.get("kind")) is not str or state["kind"] not in (kind, "constant"):
        raise ValueError("Unexpected model kind")
    if state["kind"] == "constant":
        _record(state, ("schema", "kind", "value"))
        return _probability(state["value"])
    return None


def dump_linear(pair) -> dict:
    """Copy a fitted sparse pair (including its constant case) to plain JSON."""
    if type(pair) is not tuple or len(pair) != 2:
        raise ValueError("Expected a fitted linear pair")
    vectorizer, classifier = pair
    if vectorizer is None:
        return {"schema": _SCHEMA, "kind": "constant", "value": _probability(classifier)}
    numeric = _dump_dict(vectorizer, np.float64)
    return {"schema": _SCHEMA, "kind": "linear", "numeric": numeric,
            "classifier": _dump_classifier(classifier, len(vectorizer.vocabulary_))}


def load_linear(state):
    """Restore only the allowlisted sparse pair, never arbitrary Python objects."""
    constant = _header(state, "linear")
    if constant is not None:
        return None, constant
    _record(state, ("schema", "kind", "numeric", "classifier"))
    numeric = _load_dict(state["numeric"], np.float64)
    classifier = _load_classifier(state["classifier"], len(numeric.vocabulary_))
    return numeric, classifier


def dump_focus(model) -> dict:
    """Copy focus's exact fitted four-tuple, or its scalar constant, to JSON."""
    if type(model) in (float, int):
        return {"schema": _SCHEMA, "kind": "constant", "value": _probability(model)}
    if type(model) is not tuple or len(model) != 4:
        raise ValueError("Expected the fitted focus four-tuple or a constant")
    numeric, chars, words, classifier = model
    numeric_state = _dump_dict(numeric, np.float32)
    chars_state = _dump_tfidf(chars, "chars")
    words_state = _dump_tfidf(words, "words")
    size = sum(len(item["vocabulary"]["names"])
               for item in (numeric_state, chars_state, words_state))
    return {"schema": _SCHEMA, "kind": "focus", "numeric": numeric_state,
            "chars": chars_state, "words": words_state,
            "classifier": _dump_classifier(classifier, size, focused=True)}


def load_focus(state):
    """Return (numeric, chars, words, classifier), or a scalar probability."""
    constant = _header(state, "focus")
    if constant is not None:
        return constant
    _record(state, ("schema", "kind", "numeric", "chars", "words", "classifier"))
    numeric = _load_dict(state["numeric"], np.float32)
    chars = _load_tfidf(state["chars"], "chars")
    words = _load_tfidf(state["words"], "words")
    size = sum(len(item.vocabulary_) for item in (numeric, chars, words))
    classifier = _load_classifier(state["classifier"], size, focused=True)
    return numeric, chars, words, classifier
