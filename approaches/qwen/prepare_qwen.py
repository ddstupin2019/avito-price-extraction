"""Pinned public Qwen3-1.7B preparation, stdlib only; no model execution.

Run with generated/v5_env/Scripts/python.exe -I -S -B approaches/qwen/prepare_qwen.py.
Offline CLI: python -I -S -B approaches/qwen/prepare_qwen.py --verify
Consumer: from approaches.qwen.prepare_qwen import verify; model_directory = verify()

The default 4 GB (decimal) authorization is TOO SMALL for this checkpoint.
Preparation fails before creating directories or making network requests.
Only after explicit additional authorization may the caller supply --max-bytes.
No alternate model, quantization, package installation, cache, pickle, remote
code, credentials, inference, or automatic retries. Each missing file receives
one streaming GET; a successful existing file is never downloaded again.

Provenance: official public HF metadata (private=false, gated=false), and tree:
https://huggingface.co/api/models/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e?recursive=true&expand=false
SHA-256 for LFS files comes from that tree. Other SHA-256 pins were computed
from official HTTPS bytes after matching the tree's Git blob SHA-1 and size.
The upstream Apache-2.0 LICENSE and README are retained unchanged. The native
chat template is retained, NOT rewritten to change its default: consumers must
pass enable_thinking=False with add_generation_prompt=True for non-thinking.
For subsequent loading use local_files_only=True, trust_remote_code=False,
and use_safetensors=True. This script imports no ML/tokenizer libraries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import stat
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request


REPO = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
DESTINATION = Path(__file__).resolve().parents[2] / "generated" / "qwen_local" / "model"
AUTHORIZED_BYTES = 4_000_000_000
CHUNK = 1024 * 1024
# Exact byte lengths and SHA-256; fast tokenizer.json is self-contained.
# No duplicate slow-tokenizer vocab/merges, .bin, .pt, .py, adapters or Hub cache.
FILES = {
    "LICENSE": (11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "README.md": (13963, "257e52c419dac2258852643f18af6c974f21f8c6c1b6f371b6cca6201cf29091"),
    "config.json": (726, "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"),
    "generation_config.json": (239, "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"),
    "model.safetensors.index.json": (25605, "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d"),
    "tokenizer_config.json": (9732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "model-00001-of-00002.safetensors": (3441185608, "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
    "model-00002-of-00002.safetensors": (622329984, "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"),
}
TOTAL_BYTES = sum(size for size, _ in FILES.values())
CDN_HOSTS = {
    "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
    "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def plain_path(path: Path, *, directory: bool = False) -> None:
    info = path.lstat()
    require(not path.is_symlink() and not getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400),
            f"Link/reparse point refused: {path.name}")
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            f"Unexpected path type: {path.name}")


def check_directory(*, create: bool = False) -> None:
    root = Path(__file__).resolve().parents[2]
    plain_path(root, directory=True)
    for path in (root / "generated", DESTINATION.parent, DESTINATION):
        if create and not path.exists():
            require(path != root / "generated", "Missing existing generated directory")
            path.mkdir()
        plain_path(path, directory=True)
    require(DESTINATION.resolve() == DESTINATION, "Destination escapes assigned path")
    for path in DESTINATION.iterdir():
        require(path.name in FILES, f"Unexpected asset (including interrupted partial): {path.name}")
        plain_path(path)


def check_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    require(parsed.scheme == "https" and parsed.port in (None, 443)
            and not parsed.username and not parsed.password and not parsed.fragment,
            "Only public HTTPS is permitted")
    if parsed.hostname == "huggingface.co":
        direct = {f"/{REPO}/resolve/{REVISION}/{name}" for name in FILES}
        cached = {f"/api/resolve-cache/models/{REPO}/{REVISION}/{name}" for name in FILES}
        query = urllib.parse.parse_qs(parsed.query, strict_parsing=True)
        etags = query.get("etag", [])
        valid_etag = (set(query) == {"etag"} and len(etags) == 1
                      and len(etags[0].strip('"')) == 40
                      and all(c in "0123456789abcdef" for c in etags[0].strip('"')))
        require((parsed.path in direct and not parsed.query)
                or (parsed.path in cached and (not parsed.query or valid_etag)),
                "Unpinned Hub path/query refused")
    else:
        # Storage URLs are server-issued signed redirects, never logged/persisted.
        require(parsed.hostname in CDN_HOSTS, "Non-allowlisted storage host refused")


class PublicRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        require(req.get_method() == "GET" and req.data is None, "Only GET is permitted")
        return urllib.request.Request(newurl, method="GET", headers={"Accept-Encoding": "identity"})


def verify_file(name: str) -> None:
    path = DESTINATION / name
    size, expected = FILES[name]
    plain_path(path)
    require(path.stat().st_size == size, f"Size mismatch: {name}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected, f"SHA-256 mismatch: {name}")


def fetch(name: str, opener) -> None:
    path = DESTINATION / name
    partial = DESTINATION / (name + ".part")
    size, expected = FILES[name]
    url = BASE_URL + name
    check_url(url)
    created = False
    try:
        with partial.open("xb") as target:
            created = True
            request = urllib.request.Request(url, method="GET", headers={"Accept-Encoding": "identity"})
            with opener.open(request, timeout=120) as response:
                check_url(response.url)
                require(response.status == 200, f"Expected HTTP 200: {name}")
                require(response.headers.get("Content-Encoding", "identity") == "identity",
                        f"Unexpected HTTP encoding: {name}")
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
                require(total == size and digest.hexdigest() == expected,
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


def validate_assets() -> None:
    config = read_json("config.json")
    expected = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 2048, "num_hidden_layers": 28, "num_attention_heads": 16,
                "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 6144,
                "vocab_size": 151936, "torch_dtype": "bfloat16", "tie_word_embeddings": True}
    require(all(config.get(k) == v for k, v in expected.items()), "Unexpected Qwen3 config")
    tokenizer_config = read_json("tokenizer_config.json")
    for obj in (config, tokenizer_config, read_json("generation_config.json")):
        require(not ({"auto_map", "custom_pipelines", "trust_remote_code"} & obj.keys()),
                "Custom/remote loading configuration refused")
    require(tokenizer_config.get("tokenizer_class") == "Qwen2Tokenizer",
            "Unexpected native tokenizer class")
    template = tokenizer_config.get("chat_template", "")
    require("enable_thinking is defined and enable_thinking is false" in template
            and "<think>\\n\\n</think>\\n\\n" in template and "add_generation_prompt" in template,
            "Native non-thinking template branch missing")
    tokenizer = read_json("tokenizer.json")
    require(tokenizer["model"]["type"] == "BPE", "Expected native BPE tokenizer")
    added = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
    require(all(added.get(k) == v for k, v in {
        "<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645,
        "<think>": 151667, "</think>": 151668,
    }.items()), "Native special token mismatch")
    card = (DESTINATION / "README.md").read_text(encoding="utf-8")
    license_text = (DESTINATION / "LICENSE").read_text(encoding="utf-8")
    require("\nlicense: apache-2.0\n" in card and "Training Stage: Pretraining & Post-training" in card,
            "Expected post-trained model card/license declaration missing")
    require("Apache License" in license_text and "Copyright 2024 Alibaba Cloud" in license_text,
            "Expected upstream Apache license missing")

    index = read_json("model.safetensors.index.json")
    weight_map = index["weight_map"]
    shards = {name for name in FILES if name.endswith(".safetensors")}
    require(set(weight_map.values()) == shards, "Unexpected safetensors shard index")
    seen = {}
    total_payload = 0
    for name in sorted(shards):
        with (DESTINATION / name).open("rb") as source:
            header_size = struct.unpack("<Q", source.read(8))[0]
            require(0 < header_size <= 8 * CHUNK and header_size % 8 == 0,
                    "Invalid safetensors header length")
            header = json.loads(source.read(header_size), object_pairs_hook=unique_object)
        metadata = header.pop("__metadata__", {})
        require(isinstance(metadata, dict) and all(isinstance(k, str) and isinstance(v, str)
                for k, v in metadata.items()), "Invalid safetensors metadata")
        ranges = []
        for key, tensor in header.items():
            require(key not in seen and weight_map.get(key) == name, "Tensor/index mismatch")
            shape, offsets = tensor["shape"], tensor["data_offsets"]
            require(tensor["dtype"] == "BF16" and isinstance(shape, list)
                    and all(type(n) is int and n >= 0 for n in shape), "Unexpected tensor dtype/shape")
            require(isinstance(offsets, list) and len(offsets) == 2
                    and all(type(n) is int for n in offsets), "Invalid tensor offsets")
            start, end = offsets
            require(0 <= start <= end and end - start == 2 * math.prod(shape), "Tensor byte mismatch")
            ranges.append((start, end))
            seen[key] = shape
        cursor = 0
        for start, end in sorted(ranges):
            require(start == cursor, "Tensor holes/overlaps")
            cursor = end
        require(cursor + 8 + header_size == FILES[name][0], "Unindexed safetensors payload")
        total_payload += cursor
    require(set(seen) == set(weight_map) and total_payload == index["metadata"]["total_size"],
            "Incomplete tensor index/payload")
    require(seen.get("model.embed_tokens.weight") == [151936, 2048], "Embedding shape mismatch")
    layers = {key.split(".")[2] for key in seen if key.startswith("model.layers.")}
    require(layers == {str(n) for n in range(28)}, "Unexpected Qwen3 layers")


def verify() -> Path:
    """Strictly offline, read-only full verification; return Path only on success.

    Never creates directories, downloads assets, imports ML code or runs inference.
    Missing/corrupt/unexpected files raise OSError/ValueError; no fallback.
    """
    check_directory()
    for name in FILES:
        verify_file(name)
    validate_assets()
    return DESTINATION


def prepare(max_bytes: int = AUTHORIZED_BYTES) -> Path:
    require(type(max_bytes) is int and max_bytes >= TOTAL_BYTES,
            f"Asset budget exceeded: need {TOTAL_BYTES} bytes; authorized {max_bytes}. "
            "No download attempted. Obtain explicit increased authorization first.")
    check_directory(create=True)
    missing_bytes = sum(size for name, (size, _) in FILES.items() if not (DESTINATION / name).exists())
    require(shutil.disk_usage(DESTINATION).free >= missing_bytes + 16 * CHUNK,
            "Insufficient free disk space for single-copy assets")
    # Refuse corruption before any network access. No proxies/cookies/auth/SDK.
    for name in FILES:
        if (DESTINATION / name).exists():
            verify_file(name)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicRedirects())
    for name in FILES:
        if not (DESTINATION / name).exists():
            print(f"Downloading {name} ({FILES[name][0]} bytes)", flush=True)
            fetch(name, opener)
    return verify()


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -I -S -B approaches/qwen/prepare_qwen.py",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="offline/read-only verification only")
    parser.add_argument("--max-bytes", type=int, default=AUTHORIZED_BYTES,
                        help="asset budget; increase ONLY after explicit additional authorization")
    args = parser.parse_args()
    path = verify() if args.verify else prepare(args.max_bytes)
    print(json.dumps({"status": "verified", "path": str(path), "repo": REPO,
                      "revision": REVISION, "asset_bytes": TOTAL_BYTES,
                      "sha256": {name: digest for name, (_, digest) in FILES.items()},
                      "remote_code_loaded": False, "inference_run": False}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as error:
        print(f"ERROR: public HTTPS GET returned HTTP {error.code}; no auth/fallback", file=sys.stderr)
        raise SystemExit(1) from None
    except urllib.error.URLError:
        print("ERROR: public HTTPS GET failed; no proxy/auth/TLS workaround", file=sys.stderr)
        raise SystemExit(1) from None
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        # Do not echo arbitrary exceptions: network errors may contain signed URLs.
        print("ERROR: preparation/verification failed; assets missing, invalid or over budget. "
              f"Required {TOTAL_BYTES} bytes; default authorization {AUTHORIZED_BYTES} bytes.", file=sys.stderr)
        raise SystemExit(1) from None
