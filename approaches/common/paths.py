"""Project-local source provenance without importing the code being fingerprinted.

Keys are portable, project-relative paths, never historical root-level aliases.
Only the explicit relocation map and the approaches package are traversed; no
generated code, sys.path lookup, import hooks, data or model assets are consulted.
"""
from __future__ import annotations

import ast
import hashlib
import os
import stat
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ("requirements.txt", "requirements-boost.txt", "requirements-v5.txt")
_PACKAGES = {
    "common": ("solution", "eda", "paths"),
    "v1": ("prices",),
    "v2": ("selector",),
    "v3": ("v3", "spans", "boost"),
    "v4": ("v4", "focus"),
    "v5": ("v5", "neural", "prepare_encoder"),
    "v6": ("v6", "v6_base", "v6_meta", "linear_state"),
    "v7": ("v7", "v7_features", "v7_services"),
    "v8": ("v8", "v8_data", "v8_model"),
    "v9": ("v9", "v9_model"),
    "v91": ("v91", "v91_context"),
    "v10": ("v10", "v10_audit", "v10_model", "v10_strong", "v10_validate",
            "v10_verify", "prepare_v10"),
    "v11": ("v11", "v11_model", "v11_metrics"),
    "v12": ("v12", "v12_neural", "v12_role", "v12_rank", "v12_tabular"),
    "qwen": ("local_ask", "prepare_qwen", "qwen_probe"),
}
_RELOCATED = {name: f"approaches/{package}/{name}.py"
              for package, names in _PACKAGES.items() for name in names}


def source_name(name: str) -> str:
    """Resolve an old basename, dotted package module, or relative source path."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Expected a project-relative source name")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("Source path must not escape the project")
    if "/" not in name:
        stem = name.removesuffix(".py")
        if stem in _RELOCATED:
            return _RELOCATED[stem]
        if name.startswith("approaches."):
            if any(not part.isidentifier() for part in name.split(".")):
                raise ValueError("Invalid package module name")
            return name.replace(".", "/") + ".py"
    if (name in REQUIREMENTS or name.startswith("approaches/") and name.endswith(".py")
            or name.startswith("tests/") and name.endswith(".py")):
        return name
    raise ValueError(f"Not an authorized source path: {name}")


def source_names(names) -> tuple[str, ...]:
    """Canonicalize explicit source lists without reading files at import time."""
    return tuple(dict.fromkeys(source_name(name) for name in names))


def _checked_path(root: Path, name: str) -> Path:
    root = Path(os.path.abspath(root))
    path = root / name
    current = root
    chain = [root]
    for part in PurePosixPath(name).parts:
        current = current / part
        chain.append(current)
    for current in chain:
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Link/reparse source path refused")
        expected = stat.S_ISREG if current == path else stat.S_ISDIR
        if not expected(info.st_mode):
            raise ValueError("Unexpected source path type")
    if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise ValueError("Source escapes project root")
    return path


def _module_path(module: str, root: Path) -> str | None:
    if not module.startswith("approaches") or module.split(".")[0] != "approaches":
        return None  # Standard library and third-party imports are not local sources.
    if any(not part.isidentifier() for part in module.split(".")):
        raise ValueError("Invalid local module name")
    prefix = module.replace(".", "/")
    for name in (prefix + ".py", prefix + "/__init__.py"):
        if os.path.lexists(root / name):
            return name
    return None


def _imports(source: bytes, name: str, root: Path):
    package = name[:-3].replace("/", ".").rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(source, filename=name)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = _module_path(alias.name, root)
                if local:
                    yield local
                elif alias.name == "approaches" or alias.name.startswith("approaches."):
                    raise FileNotFoundError(f"Missing local source module: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = package.split(".")
                if node.level > len(parts):
                    raise ValueError("Relative import escapes source package")
                module = ".".join(parts[:len(parts) - node.level + 1] + ([module] if module else []))
            local = _module_path(module, root)
            if module == "approaches" or module.startswith("approaches."):
                if local is None:
                    raise FileNotFoundError(f"Missing local source module: {module}")
                yield local
                for alias in node.names:
                    child = _module_path(module + "." + alias.name, root)
                    if child:
                        yield child


def source_hashes(names, *, root: Path = ROOT, exclude=(), closure: bool = True,
                  requirements: bool = True, read_bytes=None) -> dict[str, str]:
    """Hash exact local bytes, package initializers, helper and requirement pins.

    Function-local imports are included statically. Explicit optional providers
    may be excluded by their canonical identity, even when reached transitively.
    A checked reader (e.g. V11's bounded, handle-verified reader) can be retained.
    Missing sources fail closed rather than becoming a stable null hash.
    """
    root = Path(os.path.abspath(root))
    excluded = set(source_names(exclude))
    pending = list(source_names(names)) + ["approaches/common/paths.py"]
    if requirements:
        pending.extend(REQUIREMENTS)
    result = {}
    while pending:
        name = pending.pop()
        if name in excluded or name in result:
            continue
        path = _checked_path(root, name)
        before = path.stat()
        if before.st_size > 8 * 1024 * 1024:
            raise ValueError("Source exceeds bounded fingerprint size")
        if read_bytes:
            source = read_bytes(path)
        else:
            with path.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                        != (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)):
                    raise ValueError("Source changed while opening")
                source = stream.read(8 * 1024 * 1024 + 1)
                final = os.fstat(stream.fileno())
                if ((opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)
                        != (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns)):
                    raise ValueError("Source changed while reading")
        after = _checked_path(root, name).stat()
        if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                or len(source) != before.st_size):
            raise ValueError("Source changed during fingerprinting")
        result[name] = hashlib.sha256(source).hexdigest()
        if name.startswith("approaches/"):
            for parent in PurePosixPath(name).parents:
                if parent != PurePosixPath("."):
                    initializer = str(parent / "__init__.py")
                    if initializer != name:
                        pending.append(initializer)
        if closure and name.endswith(".py"):
            pending.extend(_imports(source, name, root))
    return dict(sorted(result.items()))
