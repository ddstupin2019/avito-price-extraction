"""Experimental frozen-Qwen scorer; NOT integrated into or replacing V5.

Use generated/v5_env/Scripts/python.exe -B -m approaches.qwen.qwen_probe --self-check for the
synthetic CPU check only. --validate runs train.csv -> val.csv only, saving
aggregate evidence and ignored anonymous candidate probabilities exclusively in
generated/qwen_probe/. Completed stages resume without retraining. Candidate
preparation delegates to v4._prepare; fit_predict matches focus's contract.
Only supplied training targets supervise the probe. Prediction rows are read
through payload/vertical exclusively. Do not supply prohibited evaluation data.

Frozen recipe (no search): <=160 tokens, batch 8, layer 14 plus final-layer
last-nonpad states, each L2 normalized, L2 logistic C=2, no class reweighting.
A middle-layer hook retains only pooled states, not all 29 hidden-state arrays.
No LM head, generation, KV cache, fine-tuning, disk embeddings, or saved examples.
Within one call, identical token sequences are embedded once; one classifier is
fit. Separate calls deliberately have no shared model/data cache. For later OOF
work, extract frozen features once and fit cheap fold-local probes separately.

Loading is strictly prepare_qwen.verify() -> local tokenizer/Qwen3Model with
safetensors, remote code disabled, no credentials. Runtime needs a free native
bf16 CUDA device; there is no accidental full-checkpoint CPU fallback. The
self-check uses an unrelated tiny random CPU backbone and a toy tokenizer.
It does NOT verify full-weight loading, GPU speed/memory, or predictive quality.
Installed transformers 4.57.1 and torch 2.7.1 API sources were consulted offline.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from approaches.v1.prices import Candidate


MAX_TOKENS = 160
BATCH_SIZE = 8
REGULARIZATION = 2.0
MAX_ITER = 300
SEED = 42
NUMERIC_WEIGHT = 0.5
VERTICALS = ("Goods", "Realty", "Transport", "Services")  # solution.VERTICALS
REASONS = ("offer", "budget", "standalone", "small_bare_number", "inclusive_offer",
           "delivery", "exchange", "discount", "rejected", "historical", "price_query", "lower_bound")


@dataclass(frozen=True)
class _Prompt:
    header: str
    previous: tuple[str, str] | None
    left: str
    span: str
    right: str
    following: tuple[str, str] | None


def prepare_candidates(rows: Sequence[dict]) -> list[list[Candidate]]:
    """Use exactly the existing candidate generator; never read files here."""
    from approaches.v4 import v4

    return v4._prepare(rows)


def _bounded_log(value: float, cap: float) -> float:
    return min(math.log1p(max(value, 0.0)) / math.log1p(cap), 1.0)


def _prepare(rows, groups):
    """Read only source payload/vertical, preserving row and candidate order."""
    prompts, numeric = [], []
    for row, group in zip(rows, groups):
        if not group:
            continue
        messages = json.loads(row["payload"])
        vertical = row["vertical"]
        maximum = max(c.value for c in group)
        if any(not math.isfinite(c.value) or c.value < 0
               or not math.isfinite(c.confidence) for c in group):
            raise ValueError("Candidate values/confidences must be finite and values nonnegative")
        for candidate in group:
            if not 0 <= candidate.index < len(messages):
                raise ValueError("Candidate message index out of bounds")
            message = messages[candidate.index]
            text = message["text"]
            if (message["side"] or not 0 <= candidate.start < candidate.end <= len(text)
                    or text[candidate.start:candidate.end] != candidate.text):
                raise ValueError("Expected an exact nonempty source span in a buyer message")

            def neighbor(offset):
                index = candidate.index + offset
                if not 0 <= index < len(messages):
                    return None
                item = messages[index]
                role = "seller" if item["side"] else "buyer"
                snippet = item["text"][-256:] if offset < 0 else item["text"][:256]
                return role, snippet

            higher = sum(c.value > candidate.value for c in group) / len(group)
            prompts.append(_Prompt(
                f"vertical={vertical}; max={maximum:.6g}\n",
                neighbor(-1), text[max(0, candidate.start - 256):candidate.start],
                candidate.text, text[candidate.end:candidate.end + 256], neighbor(1)))
            numbers = [
                min(max(candidate.confidence, 0.0), 1.0),
                _bounded_log(candidate.value, 1e9),
                candidate.value / max(maximum, 1.0), float(candidate.value == maximum),
                higher, _bounded_log(len(group), 30),
                candidate.index / max(len(messages) - 1, 1),
                candidate.start / max(len(text), 1), candidate.end / max(len(text), 1),
                _bounded_log(len(candidate.text), 50),
            ]
            numbers.extend(float(vertical == name) for name in VERTICALS)
            numbers.extend(float(reason in candidate.reasons) for reason in REASONS)
            numeric.append(numbers)
    # All numbers are in [0,1]; bound the entire auxiliary block's norm by 0.5,
    # rather than standardizing near-constant embedding coordinates to huge values.
    width = 10 + len(VERTICALS) + len(REASONS)
    values = np.asarray(numeric, dtype=np.float32).reshape(-1, width)
    return prompts, values * (NUMERIC_WEIGHT / math.sqrt(width))


def _encode(tokenizer, prompt: _Prompt) -> tuple[int, ...]:
    """Trim context tokens, NEVER the marked span or either boundary marker.

    Encode segments independently so subword merges cannot blur exact boundaries.
    A pathological span/header too large for the fixed budget fails explicitly.
    Nearby role labels are retained whenever that context block is included.
    """
    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False, truncation=False)

    header = tokens(prompt.header)
    buyer = tokens("\nbuyer: ")
    marked = tokens("<candidate>") + tokens(prompt.span) + tokens("</candidate>")
    ending = tokens("\nBuyer offer?")
    remaining = MAX_TOKENS - sum(map(len, (header, buyer, marked, ending)))
    if remaining < 0:
        raise ValueError("Exact candidate/header exceeds the fixed token budget; span not truncated")

    def nearby(item, label, budget, tail=False):
        if item is None:
            return []
        role, text = item
        prefix = tokens(f"\n{label} {role}: ")
        space = budget - len(prefix)
        if space <= 0:
            return []
        content = tokens(text)
        content = content[-space:] if tail else content[:space]
        return prefix + content

    previous = nearby(prompt.previous, "prev", min(20, remaining // 2), tail=True)
    remaining -= len(previous)
    following = nearby(prompt.following, "next", min(20, remaining))
    remaining -= len(following)
    # Reserve role-tagged neighbors, then spend the rest nearest the candidate.
    left_budget = min(40, (remaining + 1) // 2)
    left = tokens(prompt.left)[-left_budget:] if left_budget else []
    remaining -= len(left)
    right = tokens(prompt.right)[:min(32, remaining)]
    # Both future context and the right boundary precede the pooled final token.
    result = tuple(header + previous + buyer + left + marked
                   + right + following + ending)
    if len(result) > MAX_TOKENS:
        raise ValueError("Prompt separators exceed token budget")
    return result


def _notify(progress, event, **values):
    if progress is not None:
        progress({"event": event, **values})


def _load(progress=None):
    from approaches.qwen.prepare_qwen import verify

    started = time.perf_counter()
    directory = verify()  # Read-only full hashes/config/index validation; no prepare().
    _notify(progress, "qwen_assets_verified", seconds=time.perf_counter() - started,
            full_hashes_and_asset_structure_verified=True)
    import torch
    from transformers import AutoTokenizer, Qwen3Model

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A free native-bf16 CUDA device is required for the full checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, token=False,
        use_fast=True)
    model, info = Qwen3Model.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, token=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        output_loading_info=True)
    if (info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs")
            or set(info.get("unexpected_keys", ())) - {"lm_head.weight"}):
        raise RuntimeError("Backbone checkpoint did not load completely; refusing random weights")
    model.config.use_cache = False
    model.eval().requires_grad_(False)
    model.to("cuda")
    if progress is not None:
        torch.cuda.synchronize()
        _notify(progress, "qwen_backbone_loaded", seconds=time.perf_counter() - started,
                model_class=type(model).__name__, missing_keys=len(info.get("missing_keys", [])),
                mismatched_keys=len(info.get("mismatched_keys", [])),
                unexpected_keys=len(info.get("unexpected_keys", [])),
                dtype=str(next(model.parameters()).dtype), device=str(next(model.parameters()).device),
                layers=len(model.layers), hidden_size=model.config.hidden_size,
                eval=not model.training, frozen=all(not p.requires_grad for p in model.parameters()),
                use_cache=model.config.use_cache, lm_head_present=hasattr(model, "lm_head"),
                allocated_bytes=torch.cuda.memory_allocated())
    return tokenizer, model


def _extract(model, encoded, pad_id, progress=None):
    """Length-bucketed single forwards; pooled middle+last only, never logits."""
    import torch
    from torch.nn.functional import normalize

    device = next(model.parameters()).device
    result = np.empty((len(encoded), 2 * model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(encoded)), key=lambda index: len(encoded[index]))
    model.eval().requires_grad_(False)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            lengths = [len(encoded[index]) for index in indices]
            ids = torch.tensor([list(encoded[index]) + [pad_id] * (max(lengths) - length)
                                for index, length in zip(indices, lengths)],
                               dtype=torch.long, device=device)
            positions = torch.arange(len(indices), device=device)
            last = torch.tensor(lengths, device=device) - 1
            mask = torch.arange(max(lengths), device=device)[None, :] <= last[:, None]
            middle = []

            def capture(_module, _args, hidden):
                # Installed Qwen3DecoderLayer returns a tensor, not a tuple.
                middle.append(normalize(hidden[positions, last].float(), dim=1))

            handle = model.layers[len(model.layers) // 2 - 1].register_forward_hook(capture)
            try:
                output = model(input_ids=ids, attention_mask=mask, use_cache=False,
                               output_hidden_states=False, output_attentions=False,
                               return_dict=True)
            finally:
                handle.remove()
            if len(middle) != 1:
                raise RuntimeError("Middle-layer capture failed")
            final = normalize(output.last_hidden_state[positions, last].float(), dim=1)
            pooled = torch.cat((middle[0], final), dim=1) / math.sqrt(2.0)
            result[indices] = pooled.cpu().numpy()
            del output, final, pooled
            middle.clear()
            if start == 0 or (start // BATCH_SIZE + 1) % 100 == 0 or start + BATCH_SIZE >= len(order):
                _notify(progress, "qwen_embedding_progress", completed=min(start + BATCH_SIZE, len(order)),
                        total=len(order), seconds=time.perf_counter() - started)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite frozen embeddings")
    return result


def _embeddings(prompts, progress=None):
    tokenizer, model = _load() if progress is None else _load(progress)
    try:
        unique, lookup, inverse = [], {}, []
        for prompt in prompts:
            encoded = _encode(tokenizer, prompt)
            if encoded not in lookup:
                lookup[encoded] = len(unique)
                unique.append(encoded)
            inverse.append(lookup[encoded])
        _notify(progress, "qwen_prompts_encoded", total=len(prompts), unique=len(unique),
                max_tokens=max(map(len, unique)), mean_tokens=sum(map(len, unique)) / len(unique))
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("Local tokenizer has no usable padding token")
        features = (_extract(model, unique, pad_id) if progress is None
                    else _extract(model, unique, pad_id, progress))
        return features[inverse]
    finally:
        # No model/global examples survive the call; no global CUDA cache clearing.
        del model, tokenizer


def _labels(train_rows, groups):
    labels = []
    for row, group in zip(train_rows, groups):
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError("Training rows require nonempty string targets")
        labels.extend(int(candidate.text == target) for candidate in group)
    return labels


def fit_predict(train_rows: Sequence[dict], rows: Sequence[dict],
                train_candidates: Sequence[Sequence[Candidate]],
                candidates: Sequence[Sequence[Candidate]]) -> list[list[float]]:
    """One independent probability per candidate, same shape/order as focus.

    Train labels are EXACT text equality, including denomination and punctuation.
    Empty prediction groups remain empty. Empty training returns 0; a sole class
    returns that class, without loading any tokenizer/model. No labels or IDs
    are consulted in prediction rows. This function performs no file I/O except
    verified model loading, and never saves examples, features, scores or weights.
    """
    return _fit_predict(train_rows, rows, train_candidates, candidates)


def _fit_predict(train_rows, rows, train_candidates, candidates, progress=None):
    if len(train_rows) != len(train_candidates) or len(rows) != len(candidates):
        raise ValueError("Rows and candidate groups must have equal lengths")
    labels = _labels(train_rows, train_candidates)
    count = sum(map(len, candidates))
    if not count:
        return [[] for _ in rows]
    if len(set(labels)) < 2:
        flat = [float(labels[0]) if labels else 0.0] * count
    else:
        train_prompts, train_numeric = _prepare(train_rows, train_candidates)
        prompts, numeric = _prepare(rows, candidates)
        embedded = (_embeddings(train_prompts + prompts) if progress is None
                    else _embeddings(train_prompts + prompts, progress))
        split = len(labels)
        classifier = LogisticRegression(
            C=REGULARIZATION, penalty="l2", solver="liblinear", max_iter=MAX_ITER,
            tol=1e-4, random_state=SEED, class_weight=None)
        with threadpool_limits(limits=1):
            started = time.perf_counter()
            classifier.fit(np.hstack((embedded[:split], train_numeric)), labels)
            flat = classifier.predict_proba(np.hstack((embedded[split:], numeric)))[:, 1].tolist()
        _notify(progress, "qwen_probe_fitted", seconds=time.perf_counter() - started,
                train_candidates=split, positive_train_candidates=sum(labels),
                features=embedded.shape[1] + train_numeric.shape[1],
                iterations=int(classifier.n_iter_.max()), max_iter=MAX_ITER)
    result, offset = [], 0
    for group in candidates:
        result.append(flat[offset:offset + len(group)])
        offset += len(group)
    return result


def _self_check():
    """Synthetic CPU only; no datasets, verified assets, GPU, or persistence."""
    from unittest.mock import MagicMock, patch

    import torch
    from transformers import Qwen3Config, Qwen3Model

    class ToyTokenizer:
        pad_token_id = 0

        def __init__(self):
            self.vocabulary = {}

        def encode(self, text, **_kwargs):
            return [self.vocabulary.setdefault(char, len(self.vocabulary) + 1) for char in text]

        def decode(self, ids):
            reverse = {value: key for key, value in self.vocabulary.items()}
            return "".join(reverse[index] for index in ids)

    class PredictionRow(dict):
        def __getitem__(self, key):
            if key not in ("payload", "vertical"):
                raise AssertionError("Prediction metadata access")
            return super().__getitem__(key)

        def get(self, *_args, **_kwargs):
            raise AssertionError("Prediction metadata access")

    payload = json.dumps([
        {"side": True, "text": "Цена 300, торг возможен"},
        {"side": False, "text": "За 100 не возьму. Максимум 200 или 100?"},
        {"side": True, "text": "За 200 согласен"},
    ], ensure_ascii=False)
    training = [{"payload": payload, "vertical": "Goods", "target": "200"}]
    groups = prepare_candidates(training)
    assert len(groups[0]) >= 3 and set(_labels(training, groups)) == {0, 1}
    exact = Candidate("100 руб.", 0, 0, 8, 100, 0.5)
    assert _labels([{"target": "100"}], [[exact]]) == [0]
    prediction = PredictionRow(payload=payload, vertical="Goods")
    rows = [PredictionRow(), prediction, prediction]
    candidates = [[], list(reversed(groups[0])), groups[0]]
    prompts, numeric = _prepare([prediction], groups)
    assert np.isfinite(numeric).all() and (numeric >= 0).all()
    for index, vertical in enumerate(VERTICALS):
        _, values = _prepare([PredictionRow(payload=payload, vertical=vertical)], groups)
        assert np.argmax(values[0, 10:10 + len(VERTICALS)]) == index
        assert np.count_nonzero(values[0, 10:10 + len(VERTICALS)]) == 1
    tokenizer = ToyTokenizer()
    ids = [_encode(tokenizer, prompt) for prompt in prompts]
    for prompt, encoded in zip(prompts, ids):
        decoded = tokenizer.decode(encoded)
        assert len(encoded) <= MAX_TOKENS
        assert f"<candidate>{prompt.span}</candidate>" in decoded
        assert "vertical=Goods" in decoded and "max=" in decoded
    long = _Prompt("vertical=Transport; max=900\n", ("seller", "x" * 4000),
                   "l" * 4000, "900 руб.", "r" * 4000, ("buyer", "z" * 4000))
    decoded = tokenizer.decode(_encode(tokenizer, long))
    assert "<candidate>900 руб.</candidate>" in decoded and len(decoded) <= MAX_TOKENS
    assert "prev seller:" in decoded and "next buyer:" in decoded
    try:
        _encode(tokenizer, _Prompt("", None, "", "x" * 200, "", None))
    except ValueError:
        pass
    else:
        raise AssertionError("Oversized exact spans must not be silently clipped")

    config = Qwen3Config(vocab_size=512, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8, max_position_embeddings=256, pad_token_id=0,
                         use_cache=False, attention_dropout=0.0)
    model = Qwen3Model(config).to(device="cpu", dtype=torch.bfloat16)
    assert not hasattr(model, "lm_head")
    # Variable-length inputs test padding and restoration after length sorting.
    encoded = [ids[0], (1, 2, 3), ids[-1]] * 3  # Cross a batch boundary as well.
    together = _extract(model, encoded, 0)
    separately = np.vstack([_extract(model, [item], 0) for item in encoded])
    np.testing.assert_allclose(together, separately, atol=0.02, rtol=0.02)
    np.testing.assert_allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(not layer._forward_hooks for layer in model.layers)
    with patch(__name__ + "._load", return_value=(tokenizer, model)) as loader:
        with patch(__name__ + "._extract", wraps=_extract) as extraction:
            scores = fit_predict(training, rows, groups, candidates)
            unique_count = len(extraction.call_args.args[1])
            assert unique_count <= len(groups[0])  # Repeated prompts across splits embedded once.
            assert extraction.call_count == 1
        assert loader.call_count == 1
    assert list(map(len, scores)) == list(map(len, candidates))
    assert all(math.isfinite(p) and 0 <= p <= 1 for group in scores for p in group)
    np.testing.assert_allclose(scores[1][::-1], scores[2], atol=1e-6)
    with patch(__name__ + "._load", side_effect=AssertionError("Unexpected model loading")):
        assert fit_predict([], rows, [], candidates) == [[0.0] * len(g) for g in candidates]
        sole = [[groups[0][0]]]
        positive = [{"target": sole[0][0].text}]
        assert fit_predict(positive, rows, sole, candidates) == [[1.0] * len(g) for g in candidates]
        assert fit_predict([{"target": "not a candidate"}], rows, sole, candidates) == [
            [0.0] * len(g) for g in candidates]
        assert fit_predict(training, [PredictionRow()], groups, [[]]) == [[]]
    for arguments in ((training, rows, [], candidates),
                      ([{"target": ""}], rows, groups, candidates)):
        try:
            fit_predict(*arguments)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid training/alignment must be rejected")
    # Inspect the full loader's contract with ALL CUDA/loading operations mocked.
    # In particular, verify failure must prevent even tokenizer loading.
    with patch("approaches.qwen.prepare_qwen.verify", side_effect=ValueError("synthetic bad assets")):
        with patch("transformers.AutoTokenizer.from_pretrained") as token_loader:
            try:
                _load()
            except ValueError:
                pass
            else:
                raise AssertionError("Unverified assets were accepted")
            token_loader.assert_not_called()
    stub = MagicMock()
    stub.eval.return_value = stub
    with (patch("approaches.qwen.prepare_qwen.verify", return_value="synthetic-local-directory") as verify,
          patch("torch.cuda.is_available", return_value=True),
          patch("torch.cuda.is_bf16_supported", return_value=True),
          patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer) as tl,
          patch("transformers.Qwen3Model.from_pretrained", return_value=(stub, {})) as ml):
        assert _load() == (tokenizer, stub)
        verify.assert_called_once_with()
        for loader in (tl, ml):
            assert loader.call_args.kwargs["local_files_only"] is True
            assert loader.call_args.kwargs["trust_remote_code"] is False
            assert loader.call_args.kwargs["token"] is False
        assert ml.call_args.kwargs["use_safetensors"] is True
        assert ml.call_args.kwargs["dtype"] == torch.bfloat16
        assert stub.config.use_cache is False
        stub.requires_grad_.assert_called_once_with(False)
        stub.to.assert_called_once_with("cuda")  # Mock only; never moves a real tensor.
        ml.return_value = (stub, {"missing_keys": ["synthetic_missing_weight"]})
        try:
            _load()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Partially initialized backbone was accepted")
    print("PASS: synthetic CPU bf16 backbone/probe, span budget, padding/order, exact labels, "
          "prediction metadata guard, empty/single-class fallbacks, mocked offline loader; "
          "no full weights/data/GPU")


def _v5_sources(root):
    from approaches.common.paths import source_hashes

    return source_hashes(("v5.py", "v4.py", "v3.py", "neural.py", "focus.py", "selector.py",
                          "boost.py", "spans.py", "prices.py", "solution.py", "prepare_encoder.py"),
                         root=root)


def _sources(root):
    from approaches.common.paths import source_hashes

    return source_hashes(("qwen_probe.py", "prepare_qwen.py"), root=root)


def _validate():
    """Single frozen train->val comparison, resumable at completed model stages.

    Run with generated/v5_env/Scripts/python.exe -B -m approaches.qwen.qwen_probe --validate.
    Do not launch concurrently. A run.lock prevents duplicate execution; after an
    interrupted/killed process, verify its PID is no longer alive before removing
    the stale lock and rerunning the same command. No setting/search switches.
    """
    import gc
    import hashlib
    import os
    from pathlib import Path
    import platform
    import sys

    root = Path(__file__).resolve().parents[2]
    output = root / "generated" / "qwen_probe"
    if not output.parent.is_dir() or output.parent.is_symlink():
        raise ValueError("Expected existing plain generated directory")
    output.mkdir(exist_ok=True)
    if output.is_symlink() or output.resolve() != output:
        raise ValueError("Output must be the assigned plain directory")
    sys.dont_write_bytecode = True
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
                 "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    permitted_csv = {root / "train.csv", root / "val.csv"}

    def offline_guard(event, arguments):
        if event in ("socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto"):
            raise RuntimeError("Network is prohibited in this evaluation")
        if event == "open" and isinstance(arguments[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(arguments[0]))
            if path.suffix.casefold() == ".csv" and path.resolve() not in permitted_csv:
                raise RuntimeError("Only the fixed train/val CSV inputs are permitted")

    sys.addaudithook(offline_guard)

    def write_json(name, value):
        path = output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)

    def digest(path):
        result = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                result.update(block)
        return result.hexdigest()

    started = time.perf_counter()
    prior_manifest = (json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                      if (output / "manifest.json").exists() else None)
    prior_status = (json.loads((output / "status.json").read_text(encoding="utf-8"))
                    if (output / "status.json").exists() else None)
    status = {"status": "running", "pid": os.getpid(), "stage": "initializing"}

    def progress(event):
        record = {"elapsed_seconds": time.perf_counter() - started, **event}
        with (output / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        status["last_event"] = record
        write_json("status.json", status)
        print(json.dumps(record, allow_nan=False), flush=True)

    lock = output / "run.lock"
    with lock.open("x", encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        write_json("status.json", status)
        (output / ".gitignore").write_text("*_probabilities.json\n*.tmp\nrun.lock\n", encoding="ascii")
        import torch
        import transformers
        import sklearn
        from approaches.v5 import neural
        from approaches.common import solution
        from approaches.v3 import v3
        from approaches.v4 import v4
        from approaches.v5 import v5

        if not torch.cuda.is_available():
            raise RuntimeError("GPU evaluation required; no CPU fallback")
        train = solution.read_rows(root / "train.csv")
        val = solution.read_rows(root / "val.csv")
        if any(not isinstance(row.get("target"), str) or not row["target"] for row in train + val):
            raise ValueError("Both fixed splits must be labeled")
        # Strip prediction labels/identifiers BEFORE all feature/scorer calls.
        held = [{"payload": row["payload"], "vertical": row["vertical"]} for row in val]
        train_candidates, candidates = v4._prepare(train), v4._prepare(held)
        train_ids = {row["chat_id"] for row in train}
        train_payloads = {solution._normalized_payload(row) for row in train}
        clean = [index for index, row in enumerate(val)
                 if row["chat_id"] not in train_ids
                 and solution._normalized_payload(row) not in train_payloads]
        settings = {"max_tokens": MAX_TOKENS, "batch_size": BATCH_SIZE,
                    "C": REGULARIZATION, "max_iter": MAX_ITER, "tol": 1e-4,
                    "seed": SEED, "numeric_weight": NUMERIC_WEIGHT,
                    "verticals": VERTICALS, "reasons": REASONS,
                    "representations": "L2 layer14 and final last-nonpad / sqrt(2)",
                    "precision": "bf16", "attention": "sdpa", "class_weight": None,
                    "blend_v5_weight": 0.5, "thresholds": v3.THRESHOLDS}
        from approaches.common.paths import source_name

        common = {"inputs_sha256": {name: digest(root / name) for name in ("train.csv", "val.csv")},
                  "v5_sources_sha256": _v5_sources(root),
                  "v5_settings": neural.SETTINGS, "v5_neural_weight": v5.NEURAL_WEIGHT,
                  "thresholds": v3.THRESHOLDS, "python": platform.python_version(),
                  "torch": torch.__version__, "transformers": transformers.__version__,
                  "sklearn": sklearn.__version__, "gpu": torch.cuda.get_device_name(0)}

        def signature(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()

        signatures = {"v5": signature(common), "probe": signature({
            "common": common, "probe_source_sha256": digest(Path(__file__)),
            "verifier_source_sha256": digest(root / source_name("prepare_qwen.py")),
            "sources_sha256": _sources(root),
            "settings": settings})}
        manifest = {**common, "probe_settings": settings, "stage_signatures": signatures,
                    "train_rows": len(train), "val_rows": len(val), "clean_val_rows": len(clean),
                    "overlap_excluded": len(val) - len(clean),
                    "train_candidates": sum(map(len, train_candidates)),
                    "val_candidates": sum(map(len, candidates)),
                    "probe_source_sha256": digest(Path(__file__)),
                    "command": "generated/v5_env/Scripts/python.exe -B -m approaches.qwen.qwen_probe --validate"}
        write_json("manifest.json", manifest)
        progress({"event": "inputs_prepared", **{key: manifest[key] for key in (
            "train_rows", "val_rows", "clean_val_rows", "overlap_excluded",
            "train_candidates", "val_candidates")}})

        def metrics(probabilities):
            predictions = v3._convert(held, candidates, probabilities, v3.THRESHOLDS)
            result = {}
            for label, indices in (("full", range(len(val))), ("clean", clean)):
                selected_rows = [val[index] for index in indices]
                selected_predictions = [predictions[index] for index in indices]
                scores = solution.score(selected_rows, selected_predictions)
                counts = {name: {"rows": 0, "P": 0, "T": 0, "C": 0} for name in solution.VERTICALS}
                for row, prediction in zip(selected_rows, selected_predictions):
                    count = counts[row["vertical"]]
                    count["rows"] += 1
                    count["P"] += int(prediction != "NONE")
                    count["T"] += int(row["target"] != "NONE")
                    count["C"] += int(prediction != "NONE" and prediction == row["target"])
                for vertical, count in counts.items():
                    expected = 2 * count["C"] / (count["P"] + count["T"]) if count["P"] + count["T"] else 0.0
                    if scores[vertical] != expected:
                        raise AssertionError("Metric count reconciliation failed")
                result[label] = {"scores": scores, "counts": counts}
            return result

        def release():
            gc.collect()
            torch.cuda.synchronize()
            # Pinned torch 2.7.1 retains cuBLAS workspaces after model deletion.
            # Match its own leak-check cleanup (torch/testing/_internal/common_utils.py).
            # A synthetic GPU matmul reproduced 32 MiB retained -> 0 after this call.
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            evidence = {"allocated_bytes": torch.cuda.memory_allocated(),
                        "reserved_bytes": torch.cuda.memory_reserved()}
            if evidence["allocated_bytes"] != 0:
                raise RuntimeError("Model GPU allocations remain between stages")
            return evidence

        reports, probabilities_by_model = {}, {}
        for name in ("v5", "probe"):
            status["stage"] = name
            stage_path = output / f"{name}_metrics.json"
            probability_path = output / f"{name}_probabilities.json"
            if name == "v5" and not stage_path.exists() and probability_path.exists():
                # Recovery of the first invocation's completed V5 calculation:
                # it wrote checked probabilities before a too-strict cleanup
                # guard encountered persistent cuBLAS workspace allocations.
                if (prior_manifest is None or prior_status is None
                        or prior_manifest["stage_signatures"]["v5"] != signatures["v5"]
                        or prior_status["status"] != "failed" or prior_status["stage"] != "v5"):
                    raise ValueError("Orphan probabilities lack matching completed-run evidence")
                events = [json.loads(line) for line in (output / "events.jsonl").read_text(
                    encoding="utf-8").splitlines()]
                completed = next(event for event in reversed(events) if event["event"] == "v5_neural_completed")
                began = next(event for event in reversed(events)
                             if event["event"] == "stage_started" and event["model"] == "v5")
                failed = prior_status["last_event"]
                if failed["event"] != "validation_failed" or failed["error_type"] != "RuntimeError":
                    raise ValueError("Unexpected interruption; refuse automatic score recovery")
                recovered = json.loads(probability_path.read_text(encoding="utf-8"))
                recovered = v5._check_alignment(held, candidates, recovered, name)
                lower = completed["elapsed_seconds"] - began["elapsed_seconds"]
                upper = failed["elapsed_seconds"] - began["elapsed_seconds"]
                recovered_report = {
                    "status": "completed", "signature": signatures[name], "seconds": upper,
                    "seconds_measurement": "recovered upper bound, includes final cleanup attempt",
                    "seconds_bounds": [lower, upper],
                    "max_allocated_bytes": completed["peak_allocated_bytes"],
                    "max_reserved_bytes": completed["peak_reserved_bytes"],
                    "peak_scope": "neural component; preceding sparse scorers run on CPU",
                    "finite_in_unit_interval": True, "metrics": metrics(recovered),
                    "neural_evidence": {key: value for key, value in completed.items()
                                        if key not in ("event", "elapsed_seconds")},
                    "probabilities_sha256": digest(probability_path),
                    "gpu_after_release": release(),
                    "recovery": "Original V5 scores preserved after cleanup-only failure; no refit"}
                write_json(stage_path.name, recovered_report)
                progress({"event": "v5_completed_scores_recovered_without_refit",
                          "seconds_bounds": [lower, upper], "gpu_cleanup": release()})
            if stage_path.exists():
                report = json.loads(stage_path.read_text(encoding="utf-8"))
                if report["signature"] != signatures[name] or report["status"] != "completed":
                    raise ValueError("Completed stage signature differs; refusing silent retraining")
                if digest(probability_path) != report["probabilities_sha256"]:
                    raise ValueError("Completed probabilities failed integrity check")
                probabilities = json.loads(probability_path.read_text(encoding="utf-8"))
                probabilities = v5._check_alignment(held, candidates, probabilities, name)
                if metrics(probabilities) != report["metrics"]:
                    raise ValueError("Completed stage metric reconciliation failed")
                progress({"event": "stage_resumed", "model": name, "seconds": report["seconds"]})
            else:
                cleanup = release()
                torch.cuda.reset_peak_memory_stats()
                progress({"event": "stage_started", "model": name, "gpu_cleanup": cleanup})
                model_started = time.perf_counter()
                neural_stats = {}
                if name == "v5":
                    original = neural.fit_predict

                    def observed_neural(*args):
                        values, stats = neural._fit_predict(*args, progress=lambda event: progress({
                            "event": "v5_neural_epoch", **event}))
                        neural_stats.update(stats)
                        progress({"event": "v5_neural_completed", **stats})
                        return values

                    neural.fit_predict = observed_neural
                    try:
                        _, probabilities = v5._fit_fold(train, held, train_candidates, candidates)
                    finally:
                        neural.fit_predict = original
                else:
                    probabilities = _fit_predict(train, held, train_candidates, candidates, progress=progress)
                torch.cuda.synchronize()
                duration = time.perf_counter() - model_started
                probabilities = v5._check_alignment(held, candidates, probabilities, name)
                report = {"status": "completed", "signature": signatures[name], "seconds": duration,
                          "max_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "max_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "finite_in_unit_interval": True, "metrics": metrics(probabilities),
                          "neural_evidence": neural_stats if name == "v5" else None}
                write_json(probability_path.name, probabilities)
                report["probabilities_sha256"] = digest(probability_path)
                # Checkpoint completed scoring BEFORE optional cleanup assertions.
                write_json(stage_path.name, report)
                report["gpu_after_release"] = release()
                write_json(stage_path.name, report)
                progress({"event": "stage_completed", "model": name, "seconds": duration,
                          "max_allocated_bytes": report["max_allocated_bytes"],
                          "finite_in_unit_interval": True})
            reports[name], probabilities_by_model[name] = report, probabilities

        blended = [[0.5 * left + 0.5 * right for left, right in zip(a, b)]
                   for a, b in zip(probabilities_by_model["v5"], probabilities_by_model["probe"])]
        v5._check_alignment(held, candidates, blended, "50_50")
        reports["blend_50_50"] = {"status": "completed", "finite_in_unit_interval": True,
                                  "metrics": metrics(blended)}
        deltas = {name: {split: {
            vertical: reports[name]["metrics"][split]["scores"][vertical]
            - reports["v5"]["metrics"][split]["scores"][vertical]
            for vertical in (*solution.VERTICALS, "macro")} for split in ("full", "clean")}
            for name in ("probe", "blend_50_50")}
        summary = {"status": "completed", "models": reports, "delta_f1_vs_v5": deltas,
                   "current_invocation_seconds": time.perf_counter() - started,
                   "model_fit_seconds_total": sum(reports[name]["seconds"] for name in ("v5", "probe")),
                   "max_allocated_bytes": max(reports[name]["max_allocated_bytes"] for name in ("v5", "probe")),
                   "thresholds": v3.THRESHOLDS, "clean_val_rows": len(clean),
                   "overlap_excluded": len(val) - len(clean), "gpu_after_completion": release()}
        write_json("summary.json", summary)
        status.update(status="completed", stage="all_completed")
        progress({"event": "validation_completed", "seconds": time.perf_counter() - started,
                  "model_fit_seconds_total": summary["model_fit_seconds_total"],
                  "max_allocated_bytes": summary["max_allocated_bytes"]})
    except Exception as error:
        import traceback

        status.update(status="failed", error_type=type(error).__name__)
        progress({"event": "validation_failed", "error_type": type(error).__name__,
                  "frames": [{"file": Path(frame.filename).name, "line": frame.lineno}
                             for frame in traceback.extract_tb(error.__traceback__)]})
        raise RuntimeError("Validation failed; inspect aggregate status/events, not private examples") from None
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m approaches.qwen.qwen_probe", description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-check", action="store_true", help="synthetic CPU check only")
    mode.add_argument("--validate", action="store_true", help="fixed GPU train->val evaluation only")
    args = parser.parse_args()
    if args.self_check:
        _self_check()
    else:
        _validate()
