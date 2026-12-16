"""Train-only grouped Services OOF probabilities with checked fold caches."""
from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from ctypes import wintypes

from approaches.v10 import prepare_v10
from approaches.common import solution
from approaches.v10 import v10_model

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "generated" / "v10" / "strong"


class UnsafeCachePath(RuntimeError):
    pass


@contextlib.contextmanager
def _pinned_directory(path, *, create_missing=False):
    """Check and pin every directory through cache I/O on Windows.

    Missing directories beneath ROOT are created with their checked parent held
    open. This assumes a trusted private workspace, not hostile same-user races.
    """
    if os.name != "nt":
        raise UnsafeCachePath("Windows directory pinning required")
    path = Path(os.path.abspath(path))
    if path != Path(os.path.abspath(CACHE)):
        raise UnsafeCachePath("Only the assigned cache directory may be pinned")
    root = Path(os.path.abspath(ROOT))
    if path == root or root not in path.parents:
        raise UnsafeCachePath("Cache must be beneath the project root")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    query.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    class Attributes(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

    handles = []
    try:
        parts = path.parts
        current = Path(parts[0])
        for component in (None, *parts[1:]):
            if component is not None:
                current = current / component
            # FILE_READ_ATTRIBUTES, share-read only; OPEN_EXISTING;
            # BACKUP_SEMANTICS | OPEN_REPARSE_POINT.
            handle = create(str(current), 0x80, 1, None, 3, 0x02200000, None)
            if handle == ctypes.c_void_p(-1).value:
                error = ctypes.get_last_error()
                if not (create_missing and error == 2 and root in current.parents):
                    raise UnsafeCachePath(f"Cannot pin directory: {current}")
                try:
                    os.mkdir(current)
                except FileExistsError:
                    pass
                handle = create(str(current), 0x80, 1, None, 3, 0x02200000, None)
                if handle == ctypes.c_void_p(-1).value:
                    raise UnsafeCachePath(f"Cannot pin created directory: {current}")
            handles.append(handle)
            info = Attributes()
            if not query(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise UnsafeCachePath(f"Cannot inspect directory: {current}")
            if info.attributes & 0x400 or not info.attributes & 0x10:
                raise UnsafeCachePath(f"Redirect or non-directory refused: {current}")
        yield
    finally:
        for handle in reversed(handles):
            close(handle)


def _leaf(path, *, missing_ok):
    """Refuse links, reparse points, hardlinks and non-regular cache entries."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if (stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode)
            or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or info.st_nlink != 1):
        raise UnsafeCachePath("Unsafe cache entry refused")
    return info


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _runtime():
    names = ("torch", "numpy", "transformers", "safetensors", "tokenizers", "huggingface-hub")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        text=True, timeout=30).strip()
    return {"python": sys.version, "executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(), "gpu": gpu,
            "packages": {name: importlib.metadata.version(name) for name in names}}


def _atomic(path, value):
    path = Path(path).absolute()
    if path.parent != CACHE.absolute():
        raise UnsafeCachePath("Publication must be directly in cache directory")
    with _pinned_directory(path.parent, create_missing=True):
        _leaf(path, missing_ok=True)
        fd, name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(_encoded(value))
                stream.flush()
                os.fsync(stream.fileno())
            _leaf(Path(name), missing_ok=False)
            _leaf(path, missing_ok=True)
            os.replace(name, path)
            _leaf(path, missing_ok=False)
        finally:
            if os.path.lexists(name):
                _leaf(Path(name), missing_ok=False)
                os.unlink(name)


def _check(values, groups):
    if not isinstance(values, list) or len(values) != len(groups):
        raise ValueError("probability row count mismatch")
    for probabilities, candidates in zip(values, groups):
        if not isinstance(probabilities, list) or len(probabilities) != len(candidates):
            raise ValueError("probability candidate count mismatch")
        if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
               for p in probabilities):
            raise ValueError("invalid probability")
    return values


def _open_cache(path):
    """Open the leaf itself, not its reparse target, and deny write/delete sharing."""
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = create(str(path), 0x80000000, 1, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb")


def _read_cache(path, fingerprint, groups):
    path = Path(path).absolute()
    if path.parent != CACHE.absolute():
        raise UnsafeCachePath("Cache read must be direct")
    with _pinned_directory(path.parent):
        try:
            before = _leaf(path, missing_ok=True)
            if before is None:
                return None
            with _open_cache(path) as stream:
                opened = os.fstat(stream.fileno())
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                        or opened.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    raise UnsafeCachePath("Unsafe opened cache entry")
                after = _leaf(path, missing_ok=False)
                if (before.st_ino, before.st_dev, before.st_size, before.st_mtime_ns) != (
                    opened.st_ino, opened.st_dev, opened.st_size, opened.st_mtime_ns
                ) or (after.st_ino, after.st_dev, after.st_size, after.st_mtime_ns) != (
                    opened.st_ino, opened.st_dev, opened.st_size, opened.st_mtime_ns
                ):
                    raise UnsafeCachePath("Cache entry changed while opening")
                data = json.load(stream)
                final = _leaf(path, missing_ok=False)
                if (final.st_ino, final.st_dev, final.st_size, final.st_mtime_ns) != (
                    opened.st_ino, opened.st_dev, opened.st_size, opened.st_mtime_ns
                ):
                    raise UnsafeCachePath("Cache entry changed while reading")
            if (set(data) != {"fingerprint", "probabilities", "checksum"}
                    or data["fingerprint"] != fingerprint
                    or data["checksum"] != _digest(data["probabilities"])):
                return None
            return _check(data["probabilities"], groups)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None


def _sources():
    from approaches.common.paths import source_hashes

    return source_hashes(("v10_strong.py", "v10_model.py", "neural.py", "prepare_v10.py",
                          "solution.py", "prices.py", "v3.py", "v4.py", "v5.py"),
                         root=Path(__file__).resolve().parents[2])


def strong_oof(rows, groups, folds, *, cache_only=False):
    """Return occurrence probabilities for Services rows in original row order.

    Inputs must be the full labelled training set, its aligned candidate groups,
    and exactly solution.fold_ids(rows). IDs only participate in grouping and
    fingerprinting; neither IDs nor held targets are passed to the model.
    """
    with _pinned_directory(CACHE, create_missing=not cache_only):
        pass
    if len(rows) != len(groups) or len(rows) != len(folds):
        raise ValueError("unaligned training rows, candidates or folds")
    folds = list(folds)
    if folds != solution.fold_ids(rows) or set(folds) != set(range(5)):
        raise ValueError("folds must be the five full-training solution.fold_ids")
    hashes = _sources()
    asset_hashes = {name: _file_hash(prepare_v10.DESTINATION / name)
                    for name in prepare_v10.FILES}
    if any(asset_hashes[name] != pin[1] for name, pin in prepare_v10.FILES.items()):
        raise ValueError("prepared encoder asset checksum mismatch")
    candidate_data = [[dataclasses.asdict(candidate) for candidate in group] for group in groups]
    fingerprint = _digest({"schema": 1, "rows": rows, "groups": candidate_data,
                           "folds": folds, "sources": hashes,
                           "assets": asset_hashes, "runtime": _runtime()})
    result = [None] * len(rows)
    for fold in range(5):
        train = [i for i, f in enumerate(folds) if f != fold]
        held = [i for i, f in enumerate(folds)
                if f == fold and rows[i]["vertical"] == "Services"]
        held_groups = [groups[i] for i in held]
        fold_fingerprint = _digest([fingerprint, fold])
        path = CACHE / f"fold-{fold}-{fold_fingerprint}.json"
        probabilities = _read_cache(path, fold_fingerprint, held_groups)
        if probabilities is None:
            if cache_only:
                raise RuntimeError(f"missing or corrupt strong cache for fold {fold}")
            print(f"fold {fold}: training", flush=True)
            train_rows = [{k: rows[i][k] for k in ("payload", "vertical", "target")}
                          for i in train]
            held_rows = [{k: rows[i][k] for k in ("payload", "vertical")} for i in held]
            probabilities = _check(v10_model.fit_predict(
                train_rows, held_rows, [groups[i] for i in train], held_groups,
                progress=lambda info: print(f"fold {fold}: {info}", flush=True)), held_groups)
            _atomic(path, {"fingerprint": fold_fingerprint, "probabilities": probabilities,
                           "checksum": _digest(probabilities)})
            if _read_cache(path, fold_fingerprint, held_groups) is None:
                raise RuntimeError(f"cache verification failed for fold {fold}")
        print(f"fold {fold}: cache verified ({len(held)} Services rows)", flush=True)
        for i, group in zip(held, probabilities):
            result[i] = group
    return [result[i] for i, row in enumerate(rows) if row["vertical"] == "Services"]


def main():
    """Supervised offline train.csv-only runner; aggregate progress only."""
    sys.addaudithook(prepare_v10.deny_network)
    status = CACHE / "status.json"
    _atomic(status, {"state": "running", "pid": os.getpid()})
    try:
        from approaches.v5 import v5
        rows = solution.read_rows(ROOT / "train.csv")
        groups = v5._prepare(rows)
        result = strong_oof(rows, groups, solution.fold_ids(rows))
        _atomic(status, {"state": "complete", "pid": os.getpid(),
                         "services_rows": len(result), "folds": 5})
    except BaseException as exc:
        _atomic(status, {"state": "failed", "pid": os.getpid(),
                         "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
