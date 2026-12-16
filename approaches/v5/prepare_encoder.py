r"""Prepare one pinned public Russian BERT checkpoint; Python 3.11+, stdlib only.

Run (no installation, site packages, bytecode, user-site or PYTHON* injection):
    .venv\Scripts\python.exe -I -S -B approaches/v5/prepare_encoder.py
    .venv\Scripts\python.exe -I -S -B approaches/v5/prepare_encoder.py --verify

The second command is strictly offline/read-only. Output is fixed to this script's
generated/v5_encoder/. Existing corrupt files are refused, never overwritten.
Only seven allowlisted repository files are fetched (README is license evidence).
No model execution, inference, Hub SDK/cache, credentials, pickle or remote code.

Provenance: TREE_URL at REVISION supplies sizes, small-file Git blob IDs and the
weights' LFS SHA-256. Small-file SHA-256 pins were computed from HTTPS GET bytes
after matching those Git blob IDs. README declares MIT; no standalone LICENSE
exists in that revision, so the upstream declaration is the license evidence.
Safetensors format: https://github.com/huggingface/safetensors#format
For later consumers: use only local assets, local_files_only=True,
trust_remote_code=False and use_safetensors=True; this CLI loads no ML libraries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import stat
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request


REPO = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
TREE_URL = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=true&expand=false"
DESTINATION = Path(__file__).resolve().parents[2] / "generated" / "v5_encoder"
# filename: (exact bytes, SHA-256); deliberately no .bin, .pt, .py or adapters.
FILES = {
    "README.md": (2401, "6eec7047e9db76ee30e4c9dd542a25cf0c4f1f93a2119db56cd10f0c393fc00f"),
    "config.json": (693, "adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff"),
    "special_tokens_map.json": (112, "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"),
    "tokenizer.json": (1741842, "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc"),
    "tokenizer_config.json": (401, "74aab51b71a8d116c035464df96c600770f9844696b8965e397b2b1649010686"),
    "vocab.txt": (1080667, "f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0"),
    "model.safetensors": (117529600, "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894"),
}
REPORT = "PREPARATION.json"
CHUNK = 1024 * 1024
CDN_HOSTS = {
    "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
    "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_url(url: str) -> None:
    """Only pinned Hub file paths and official HTTPS storage redirects."""
    parsed = urllib.parse.urlsplit(url)
    require(parsed.scheme == "https" and parsed.port in (None, 443)
            and not parsed.username and not parsed.password and not parsed.fragment,
            "Refusing non-public-HTTPS URL")
    if parsed.hostname == "huggingface.co":
        paths = {f"/{REPO}/resolve/{REVISION}/{name}" for name in FILES}
        cache_paths = {f"/api/resolve-cache/models/{REPO}/{REVISION}/{name}" for name in FILES}
        # Hub's ordinary 307 small-file redirect carries a non-secret Git ETag.
        query = urllib.parse.parse_qs(parsed.query, strict_parsing=True)
        etags = query.get("etag", [])
        cache_query = (set(query) == {"etag"} and len(etags) == 1
                       and len(etags[0].strip('"')) == 40
                       and all(c in "0123456789abcdef" for c in etags[0].strip('"')))
        require((parsed.path in paths and not parsed.query)
                or (parsed.path in cache_paths and (not parsed.query or cache_query)),
                "Refusing unpinned Hub path/query")
    else:
        require(parsed.hostname in CDN_HOSTS, "Refusing non-allowlisted storage host")


class PublicRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        require(req.get_method() == "GET" and req.data is None, "Only GET is permitted")
        # Fresh request: never forward credentials, cookies or arbitrary headers.
        return urllib.request.Request(newurl, method="GET", headers={"Accept-Encoding": "identity"})


def plain_path(path: Path, *, directory: bool = False) -> None:
    info = path.lstat()
    require(not path.is_symlink()
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"Refusing link/reparse point: {path.name}")
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            f"Unexpected file type: {path.name}")


def check_directory(*, offline: bool) -> None:
    plain_path(DESTINATION.parent, directory=True)
    if not offline and not DESTINATION.exists():
        DESTINATION.mkdir()
    plain_path(DESTINATION, directory=True)
    require(DESTINATION.resolve() == DESTINATION, "Destination escapes assigned directory")
    for path in DESTINATION.iterdir():
        require(path.name in {*FILES, REPORT}, f"Unexpected existing asset: {path.name}")
        plain_path(path)


def verify_file(path: Path, size: int, expected_hash: str) -> dict:
    plain_path(path)
    require(path.stat().st_size == size, f"Size mismatch: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected_hash, f"SHA-256 mismatch: {path.name}")
    return {"path": f"generated/v5_encoder/{path.name}", "bytes": size,
            "sha256": expected_hash, "url": BASE_URL + path.name}


def fetch(name: str, size: int, expected_hash: str, opener) -> None:
    path = DESTINATION / name
    partial = DESTINATION / (name + ".part")
    url = BASE_URL + name
    check_url(url)
    created = False
    try:
        # Exclusive creation; a pre-existing partial is never opened or deleted.
        with partial.open("xb") as target:
            created = True
            request = urllib.request.Request(url, method="GET", headers={"Accept-Encoding": "identity"})
            with opener.open(request, timeout=60) as response:
                check_url(response.url)
                require(response.status == 200, f"Expected HTTP 200: {name}")
                require(response.headers.get("Content-Encoding", "identity") == "identity",
                        f"Unexpected content encoding: {name}")
                length = response.headers.get("Content-Length")
                require(length is None or int(length) == size, f"HTTP size mismatch: {name}")
                total = 0
                digest = hashlib.sha256()
                while True:
                    chunk = response.read(min(CHUNK, size - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    require(total <= size, f"Download exceeds pinned size: {name}")
                    digest.update(chunk)
                    target.write(chunk)
                require(total == size and digest.hexdigest() == expected_hash,
                        f"Downloaded size/SHA-256 mismatch: {name}")
        require(not path.exists(), f"Asset appeared during download: {name}")
        partial.rename(path)
    finally:
        if created and partial.exists():
            partial.unlink()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def read_json(name: str):
    return json.loads((DESTINATION / name).read_bytes(), object_pairs_hook=unique_object)


def validate_assets() -> dict:
    config = read_json("config.json")
    expected = {"model_type": "bert", "architectures": ["BertForPreTraining"],
                "hidden_size": 312, "num_hidden_layers": 3, "num_attention_heads": 12,
                "intermediate_size": 600, "vocab_size": 83828,
                "max_position_embeddings": 2048, "type_vocab_size": 2, "pad_token_id": 0}
    require(all(config.get(k) == v for k, v in expected.items()), "Not the pinned standard BERT config")
    tokenizer_config = read_json("tokenizer_config.json")
    for obj in (config, tokenizer_config):
        require(not ({"auto_map", "custom_pipelines", "trust_remote_code"} & obj.keys()),
                "Remote/custom loading configuration refused")
    require(tokenizer_config.get("tokenizer_class") == "BertTokenizer"
            and tokenizer_config.get("model_max_length") == 2048, "Not a standard BERT tokenizer")
    vocab = (DESTINATION / "vocab.txt").read_text(encoding="utf-8").splitlines()
    require(len(vocab) == 83828 and len(set(vocab)) == len(vocab), "Invalid vocabulary")
    tokenizer = read_json("tokenizer.json")
    require(tokenizer["model"]["type"] == "WordPiece"
            and tokenizer["model"]["vocab"] == {word: i for i, word in enumerate(vocab)},
            "Fast tokenizer/vocabulary mismatch")
    special = {"unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]",
               "cls_token": "[CLS]", "mask_token": "[MASK]"}
    require(read_json("special_tokens_map.json") == special
            and all(tokenizer_config.get(k) == v and v in vocab for k, v in special.items())
            and vocab[0] == "[PAD]", "Special token mismatch")
    card = (DESTINATION / "README.md").read_text(encoding="utf-8")
    require(card.startswith("---\n") and "\nlicense: mit\n" in card.split("---", 2)[1],
            "Missing upstream MIT license declaration")

    # Inspect only the bounded JSON header, never deserialize/execute model code.
    with (DESTINATION / "model.safetensors").open("rb") as weights:
        header_size = struct.unpack("<Q", weights.read(8))[0]
        require(0 < header_size <= CHUNK and header_size % 8 == 0, "Invalid safetensors header size")
        raw_header = weights.read(header_size)
    require(raw_header.startswith(b"{"), "Not safetensors JSON")
    header = json.loads(raw_header, object_pairs_hook=unique_object)
    metadata = header.pop("__metadata__", {})
    require(isinstance(metadata, dict) and all(isinstance(k, str) and isinstance(v, str)
            for k, v in metadata.items()), "Invalid safetensors metadata")
    ranges = []
    counts = {}
    for tensor in header.values():
        dtype, shape, offsets = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
        require(dtype in {"F32", "I64"} and isinstance(shape, list)
                and all(type(n) is int and n >= 0 for n in shape), "Unexpected tensor type/shape")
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
        require(start == cursor, "Tensor data has holes/overlaps")
        cursor = end
    require(cursor + 8 + header_size == FILES["model.safetensors"][0], "Unindexed tensor payload")
    require(counts == {"F32": 29376502, "I64": 2048}, "Unexpected checkpoint element counts")
    for key, shape in {
        "bert.embeddings.word_embeddings.weight": [83828, 312],
        "bert.embeddings.position_embeddings.weight": [2048, 312],
        "bert.embeddings.token_type_embeddings.weight": [2, 312],
    }.items():
        require(header.get(key, {}).get("shape") == shape, f"BERT weight mismatch: {key}")
    layers = {key.split(".")[3] for key in header if key.startswith("bert.encoder.layer.")}
    require(layers == {"0", "1", "2"}, "Unexpected BERT layers")
    return {"standard_bert_config": True, "tokenizer_vocab_consistent": True,
            "safetensors_structure": True, "tensor_count": len(header),
            "tensor_elements": counts, "header_bytes": header_size,
            "remote_code_loaded": False, "inference_run": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="offline verification only; no writes or network")
    args = parser.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
            "Run with Python -I -S -B for isolated, dependency-free preparation")
    check_directory(offline=args.verify)
    # No proxy discovery, credential/auth handler, cookie jar or SDK token lookup.
    opener = None if args.verify else urllib.request.build_opener(
        urllib.request.ProxyHandler({}), PublicRedirects())
    assets = []
    for name, (size, digest) in FILES.items():
        path = DESTINATION / name
        if not path.exists():
            require(not args.verify, f"Missing local asset: {name}")
            fetch(name, size, digest, opener)
        assets.append(verify_file(path, size, digest))
    report = {"checkpoint": REPO, "revision": REVISION, "license": "MIT",
              "license_evidence": BASE_URL + "README.md",
              "license_note": "Upstream model-card declaration; no standalone LICENSE at this revision.",
              "metadata_source": TREE_URL, "total_asset_bytes": sum(v[0] for v in FILES.values()),
              "files": assets, "checks": validate_assets()}
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    report_path = DESTINATION / REPORT
    if args.verify:
        require(report_path.read_text(encoding="utf-8") == serialized, "Preparation report mismatch")
    elif report_path.exists():
        require(report_path.read_text(encoding="utf-8") == serialized, "Existing report mismatch")
    else:
        with report_path.open("x", encoding="utf-8", newline="\n") as target:
            target.write(serialized)
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as error:
        # Never echo signed storage redirect URLs or response bodies.
        print(f"ERROR: public HTTPS GET returned HTTP {error.code}; no authentication or fallback attempted",
              file=sys.stderr)
        raise SystemExit(1) from None
    except urllib.error.URLError:
        print("ERROR: public HTTPS GET failed; no proxy/authentication/TLS workaround attempted", file=sys.stderr)
        raise SystemExit(1) from None
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from None
