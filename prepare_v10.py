"""Pinned Russian BERT preparation and byte-bound offline loading.

PATCH CANDIDATE ONLY: apply at project-root prepare_v10.py after authorization.
CLI: python -I -S -B prepare_v10.py [--verify | --prepare]. Default is offline.
API: tokenizer, encoder = load_base(torch): CPU float32 BertModel, no pooler,
eager attention, all parameters trainable, eval mode. Caller owns training.

All config/vocabulary/weight consumers use the SAME immutable bytes whose size
and SHA-256 were verified. No consumer reopens an asset path after verification.
Weights are decoded by safetensors.torch.load(bytes), never pickle. No temporary
snapshot, network, GPU initialization, RNG reseeding or random model constructor
is needed by this loader. from_pretrained(None, state_dict=...) retains the old
pretrained initialization/RNG behavior; CPU regression tests also compare the
subsequently initialized neural classifier head.

Trust: this source, its pins, Python and installed libraries/OS/process memory
must be trusted. Hostile asset-directory writers are NOT trusted: a swap or
in-place write either produces the exact pinned bytes or fails closed. This is
not a sandbox against source edits, monkeypatching, same-process code execution
or an administrator. Paths/hashes establish content, not model quality or legal
ownership. Main has no safetensors: the public UNMERGED SFconvertbot PR #8 is
pinned, parent 05f37a2ca9e333fd18f30cd0c96c68d274793c69. Its card declares
Apache-2.0; no standalone LICENSE. Conversion equivalence is the bot's claim;
pickle weights are never downloaded or deserialized. Small-file SHA-256 pins
were derived after matching published Git blob IDs; weight SHA-256 is its LFS OID.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import stat
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "generated" / "v10" / "encoder"
REPO = "ai-forever/ruBert-base"
REVISION = "5d5ff77c00c76b9304231b49567d102c8151f53e"
PARENT = "05f37a2ca9e333fd18f30cd0c96c68d274793c69"
DISCUSSION = f"https://huggingface.co/{REPO}/discussions/8"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
TREE_URL = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=true&expand=false"
META_URL = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}"
FILES = {
    "README.md": (1190, "d9fc3039e005e2b5a6a1b07661d53ecf0b63414482520656e61de03c7c164537"),
    "config.json": (590, "2dcf79bdd91a72d66dcd5a240a2658daf09476e3ba426f4b5bc60446606723ad"),
    "vocab.txt": (1780720, "bbe5063cc3d7a314effd90e9c5099cf493b81f2b9552c155264e16eeab074237"),
    "model.safetensors": (716108752, "096c3c1250be19873798e13717aea455ad6660a790c2c0e6a7233cbfc094ff04"),
}
GIT_BLOBS = {
    "README.md": "6e11de9dcdbcb46a40935442c2065df8732105d2",
    "config.json": "e345c56d236029c22193f7c9ca7d73c28ba9b11c",
    "vocab.txt": "77c387fcb3534a739615ef9832b4ca1b054193ab",
}
REPORT = "PREPARATION.json"
CHUNK = 1024 * 1024
CDN_HOSTS = {
    "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
    "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co",
}
EXPECTED_CONFIG = {
    "model_type": "bert", "architectures": ["BertForMaskedLM"],
    "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
    "intermediate_size": 3072, "vocab_size": 120138,
    "max_position_embeddings": 512, "type_vocab_size": 2,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plain_path(path, *, directory=False):
    info = path.lstat()
    require(not path.is_symlink() and not getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT, f"Link/reparse point refused: {path.name}")
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            f"Unexpected file type: {path.name}")
    if not directory:
        require(info.st_nlink == 1, f"Hardlinked file refused: {path.name}")


def check_directory(*, offline):
    current = ROOT
    plain_path(current, directory=True)
    for part in DESTINATION.relative_to(ROOT).parts:
        current = current / part
        if not offline and not current.exists():
            require(current != ROOT / "generated", "generated/ must already exist")
            current.mkdir()
        plain_path(current, directory=True)
        require(current.resolve() == current, "Output path escapes its assigned directory")
    for path in DESTINATION.iterdir():
        require(path.name in {*FILES, REPORT}, f"Unexpected existing asset: {path.name}")
        plain_path(path)


def check_url(url):
    parsed = urllib.parse.urlsplit(url)
    require(parsed.scheme == "https" and parsed.port in (None, 443)
            and not parsed.username and not parsed.password and not parsed.fragment,
            "Only public HTTPS without userinfo is allowed")
    if parsed.hostname == "huggingface.co":
        if url in (TREE_URL, META_URL):
            return
        paths = {f"/{REPO}/resolve/{REVISION}/{name}" for name in FILES}
        cached = {f"/api/resolve-cache/models/{REPO}/{REVISION}/{name}" for name in FILES}
        query = urllib.parse.parse_qs(parsed.query, strict_parsing=True)
        etags = query.get("etag", [])
        cache_query = (set(query) == {"etag"} and len(etags) == 1
                       and len(etags[0].strip('"')) == 40
                       and all(c in "0123456789abcdef" for c in etags[0].strip('"')))
        require((parsed.path in paths and not parsed.query)
                or (parsed.path in cached and (not parsed.query or cache_query)),
                "Unpinned Hub path/query refused")
    else:
        require(parsed.hostname in CDN_HOSTS, "Non-allowlisted storage host refused")


class PublicRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        require(req.get_method() == "GET" and req.data is None, "Only GET allowed")
        return urllib.request.Request(newurl, method="GET", headers={"Accept-Encoding": "identity"})


def open_public(opener, url):
    check_url(url)
    request = urllib.request.Request(url, method="GET", headers={"Accept-Encoding": "identity"})
    response = opener.open(request, timeout=60)
    try:
        check_url(response.url)
        require(response.status == 200, "Expected public HTTP 200")
        require(response.headers.get("Content-Encoding", "identity") == "identity",
                "Unexpected response encoding")
    except BaseException:
        response.close()
        raise
    return response


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def public_metadata(opener):
    """Check availability, license and published hashes before asset downloads."""
    documents = []
    for url in (META_URL, TREE_URL):
        with open_public(opener, url) as response:
            data = response.read(CHUNK + 1)
        require(len(data) <= CHUNK, "Oversized public metadata")
        documents.append(json.loads(data, object_pairs_hook=unique_object))
    metadata, tree = documents
    require(metadata.get("sha") == REVISION and metadata.get("private") is False
            and metadata.get("gated") is False and not metadata.get("disabled", False),
            "Checkpoint is not the pinned public ungated revision")
    require(metadata.get("cardData", {}).get("license") == "apache-2.0",
            "Public metadata does not declare Apache-2.0")
    entries = {item["path"]: item for item in tree}
    for name, (size, digest) in FILES.items():
        item = entries.get(name, {})
        require(item.get("type") == "file" and item.get("size") == size,
                f"Published availability/size mismatch: {name}")
        if name in GIT_BLOBS:
            require(item.get("oid") == GIT_BLOBS[name], f"Git blob mismatch: {name}")
        else:
            require(item.get("lfs", {}).get("oid") == digest
                    and item["lfs"].get("size") == size, "Published weights hash mismatch")


def read_verified_file(path, size, expected_hash):
    """Return immutable bytes; these bytes, not a later reopen, are authoritative."""
    plain_path(path)
    with path.open("rb") as source:
        data = source.read(size + 1)
    require(len(data) == size, f"Size mismatch: {path.name}")
    require(hashlib.sha256(data).hexdigest() == expected_hash, f"SHA-256 mismatch: {path.name}")
    return data


def read_verified_assets():
    check_directory(offline=True)
    return MappingProxyType({name: read_verified_file(DESTINATION / name, *pin)
                             for name, pin in FILES.items()})


def fetch(name, opener):
    require(name in FILES, "Unallowlisted download")
    size, expected_hash = FILES[name]
    path = DESTINATION / name
    partial = DESTINATION / (name + ".part")
    created = False
    try:
        with partial.open("xb") as target:
            created = True
            with open_public(opener, BASE_URL + name) as response:
                length = response.headers.get("Content-Length")
                require(length is None or int(length) == size, f"HTTP size mismatch: {name}")
                digest, total = hashlib.sha256(), 0
                while True:
                    chunk = response.read(min(CHUNK, size - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    require(total <= size, f"Download exceeds pinned size: {name}")
                    target.write(chunk)
                    digest.update(chunk)
                require(total == size and digest.hexdigest() == expected_hash,
                        f"Download size/SHA-256 mismatch: {name}")
        path.hardlink_to(partial)  # Atomic publication; an existing destination is never replaced.
        partial.unlink()
        created = False
    finally:
        if created and partial.exists():
            partial.unlink()


def read_json(assets, name):
    return json.loads(assets[name], object_pairs_hook=unique_object)


def validate_small_assets(assets):
    card = assets["README.md"].decode("utf-8").replace("\r\n", "\n")
    require(card.startswith("---\n") and "\nlicense: apache-2.0\n" in card.split("---", 2)[1],
            "Missing upstream Apache-2.0 declaration")
    config = read_json(assets, "config.json")
    require(all(config.get(k) == v for k, v in EXPECTED_CONFIG.items()), "Not pinned standard BERT")
    require(not ({"auto_map", "custom_pipelines", "trust_remote_code"} & config.keys()),
            "Custom/remote configuration refused")
    vocab = assets["vocab.txt"].decode("utf-8").splitlines()
    require(len(vocab) == 120138 and len(set(vocab)) == len(vocab), "Invalid vocabulary")
    require([vocab[i] for i in (0, 100, 101, 102, 103)]
            == ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"], "Special-token IDs mismatch")


def safetensors_header(source, file_size):
    prefix = source.read(8)
    require(len(prefix) == 8, "Truncated safetensors prefix")
    length = struct.unpack("<Q", prefix)[0]
    require(0 < length <= CHUNK and length % 8 == 0, "Invalid safetensors header length")
    raw = source.read(length)
    require(len(raw) == length and raw.startswith(b"{"), "Invalid safetensors JSON header")
    header = json.loads(raw, object_pairs_hook=unique_object)
    metadata = header.pop("__metadata__", {})
    require(isinstance(metadata, dict) and all(isinstance(k, str) and isinstance(v, str)
            for k, v in metadata.items()), "Invalid safetensors metadata")
    ranges, counts = [], {}
    for name, tensor in header.items():
        require(name.startswith(("bert.", "cls.")), "Unexpected non-BERT checkpoint tensor")
        dtype, shape, offsets = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
        require(dtype in {"F32", "I64"} and isinstance(shape, list)
                and all(type(n) is int and n >= 0 for n in shape), "Invalid tensor type/shape")
        require(isinstance(offsets, list) and len(offsets) == 2
                and all(type(n) is int for n in offsets), "Invalid tensor offsets")
        start, end = offsets
        elements = math.prod(shape)
        require(0 <= start <= end and end - start == elements * {"F32": 4, "I64": 8}[dtype],
                "Tensor byte size mismatch")
        ranges.append((start, end))
        counts[dtype] = counts.get(dtype, 0) + elements
    cursor = 0
    for start, end in sorted(ranges):
        require(start == cursor, "Tensor payload has holes/overlaps")
        cursor = end
    require(cursor + 8 + length == file_size, "Unindexed or truncated tensor payload")
    for name, shape in {
        "bert.embeddings.word_embeddings.weight": [120138, 768],
        "bert.embeddings.position_embeddings.weight": [512, 768],
        "bert.embeddings.token_type_embeddings.weight": [2, 768],
    }.items():
        require(header.get(name, {}).get("shape") == shape, f"Wrong BERT embedding: {name}")
    layers = {key.split(".")[3] for key in header if key.startswith("bert.encoder.layer.")}
    require(layers == {str(i) for i in range(12)}, "Wrong BERT layer indexes")
    return {"header_bytes": length, "tensor_count": len(header), "tensor_elements": counts}


def validate_assets(assets):
    validate_small_assets(assets)
    structure = safetensors_header(io.BytesIO(assets["model.safetensors"]), FILES["model.safetensors"][0])
    return {"standard_bert_config": True, "special_token_ids_verified": True,
            "safetensors_structure": structure, "remote_code_loaded": False}


def preparation_report(assets):
    return {"checkpoint": REPO, "revision": REVISION, "parent": PARENT,
            "source": DISCUSSION, "provenance": "unmerged SFconvertbot PR #8",
            "license": "Apache-2.0", "license_evidence": BASE_URL + "README.md",
            "license_note": "Model-card declaration; no standalone LICENSE in revision.",
            "equivalence_note": "Conversion equivalence claimed by bot; pickle never inspected.",
            "metadata_source": TREE_URL, "total_asset_bytes": sum(v[0] for v in FILES.values()),
            "tokenizer": {"class": "BertTokenizerFast", "do_lower_case": True,
                          "model_max_length": 512, "source": "pinned vocab.txt; explicit WordPiece"},
            "files": [{"name": n, "bytes": size, "sha256": digest, "url": BASE_URL + n}
                      for n, (size, digest) in FILES.items()], "checks": validate_assets(assets)}


def serialized(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _verify_snapshot(assets):
    report = preparation_report(assets)
    expected = serialized(report).encode("utf-8")
    path = DESTINATION / REPORT
    plain_path(path)
    with path.open("rb") as source:
        require(source.read(len(expected) + 1) == expected, "Preparation report mismatch")
    return report


def verify():
    return _verify_snapshot(read_verified_assets())


def tokenizer_from_bytes(vocab_bytes):
    """Same backend as installed BertConverter, without its vocab-file reopen."""
    from tokenizers import (
        Tokenizer,
        decoders,
        models,
        normalizers,
        pre_tokenizers,
        processors,
    )
    from transformers import BertTokenizerFast

    vocab = {word: i for i, word in enumerate(vocab_bytes.decode("utf-8").splitlines())}
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    backend.normalizer = normalizers.BertNormalizer(
        clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS]:0 $A:0 [SEP]:0", pair="[CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 101), ("[SEP]", 102)])
    backend.decoder = decoders.WordPiece(prefix="##")
    return BertTokenizerFast(tokenizer_object=backend, do_lower_case=True, model_max_length=512)


def load_base(torch):
    """Return tokenizer, CPU encoder from ONE verified immutable byte snapshot.

    No asset paths are passed to ML libraries. No reseeding, GPU work, freezing,
    remote code, pickle, temporary files or network fallback. The pinned source
    path is restored as descriptive config metadata ONLY, never opened again.
    """
    assets = read_verified_assets()
    _verify_snapshot(assets)
    from safetensors.torch import load
    from transformers import BertConfig, BertModel

    tokenizer = tokenizer_from_bytes(assets["vocab.txt"])
    config = BertConfig.from_dict(read_json(assets, "config.json"))
    weights = load(assets["model.safetensors"])
    encoder, loading = BertModel.from_pretrained(
        None, config=config, state_dict=weights, local_files_only=True,
        trust_remote_code=False, token=False, use_safetensors=True,
        add_pooling_layer=False, attn_implementation="eager", output_loading_info=True)
    require(not any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")),
            "Incomplete pretrained encoder load")
    allowed = ("cls.", "bert.pooler.", "pooler.", "bert.embeddings.position_ids")
    require(not any(not key.startswith(allowed) for key in loading.get("unexpected_keys", [])),
            "Unexpected non-head pretrained weights")
    require(encoder.pooler is None and encoder.config.pad_token_id == 0, "Invalid encoder contract")
    for name, parameter in encoder.named_parameters():
        require(parameter.dtype == torch.float32 and parameter.device.type == "cpu"
                and torch.equal(parameter.detach(), weights["bert." + name]),
                f"Pretrained parameter equality failed: {name}")
    encoder.config.name_or_path = str(DESTINATION)
    return tokenizer, encoder


def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request", "socket.bind"}:
        raise RuntimeError("Network forbidden in offline CLI operation")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="explicit pinned public download/preparation")
    mode.add_argument("--verify", action="store_true", help="offline/read-only (default)")
    args = parser.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, "Run with -I -S -B")
    require(sum(v[0] for v in FILES.values()) < 1_000_000_000, "Download cap exceeded")
    if args.prepare:
        check_directory(offline=False)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicRedirects())
        public_metadata(opener)
        for name, pin in FILES.items():
            path = DESTINATION / name
            if not path.exists():
                fetch(name, opener)
            read_verified_file(path, *pin)
            if name == "vocab.txt":
                validate_small_assets({n: read_verified_file(DESTINATION / n, *FILES[n])
                                       for n in ("README.md", "config.json", "vocab.txt")})
        report = preparation_report(read_verified_assets())
        text = serialized(report)
        path = DESTINATION / REPORT
        if path.exists():
            plain_path(path)
            require(path.read_text(encoding="utf-8") == text, "Existing report differs")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as target:
                target.write(text)
    else:
        sys.addaudithook(deny_network)
        report = verify()
    print(serialized(report), end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as error:
        print(f"ERROR: public GET returned HTTP {error.code}; no auth/fallback attempted", file=sys.stderr)
        raise SystemExit(1) from None
    except urllib.error.URLError:
        print("ERROR: public HTTPS failed; no proxy/auth/TLS workaround attempted", file=sys.stderr)
        raise SystemExit(1) from None
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, struct.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from None
