"""Portable and deterministic helpers for review artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DEFAULT_ARTIFACT_MODE = 0o644


def _replacement_mode(path: Path) -> int:
    """Preserve an existing regular file's access mode without following links."""

    try:
        current = path.lstat()
    except FileNotFoundError:
        return DEFAULT_ARTIFACT_MODE
    if stat.S_ISREG(current.st_mode):
        return stat.S_IMODE(current.st_mode) & 0o777
    return DEFAULT_ARTIFACT_MODE


def atomic_write_text(path: Path, value: str) -> None:
    """Replace a text artifact only after its complete contents are durable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    replacement_mode = _replacement_mode(path)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    descriptor_open = True
    try:
        os.fchmod(descriptor, replacement_mode)
        handle = os.fdopen(descriptor, "w", encoding="utf-8")
        descriptor_open = False
        with handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if descriptor_open:
            os.close(descriptor)
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, value: Any) -> None:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    atomic_write_text(path, encoded)


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def safe_relative_path(value: str, *, field: str) -> PurePosixPath:
    """Validate a portable relative path without restricting Unicode names."""

    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a non-empty relative POSIX path")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"{field} must not contain control characters")
    raw_parts = value.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        raise ValueError(f"{field} must not contain empty, '.' or '..' path segments")
    path = PurePosixPath(value)
    if path.is_absolute():
        raise ValueError(f"{field} must be relative")
    return path


def contained_file(
    root: Path,
    relative: PurePosixPath,
    *,
    field: str,
    required: bool = True,
) -> Path | None:
    """Resolve a regular artifact file without following a bundle escape."""

    candidate = root.joinpath(*relative.parts)
    if not candidate.exists() and not candidate.is_symlink():
        if required:
            raise FileNotFoundError(f"{field} is missing: {candidate}")
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{field} is missing: {candidate}") from exc
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(
            f"{field} must be a regular file inside the review bundle: {candidate}"
        )
    return resolved


def safe_report_root(output_root: Path) -> Path:
    """Return the reserved report directory without following a symlink."""

    root = output_root.resolve(strict=True)
    report_root = root / "report"
    if report_root.is_symlink():
        raise ValueError("report directory must not be a symlink")
    if report_root.exists():
        resolved = report_root.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_dir():
            raise NotADirectoryError(f"report path is not a directory: {report_root}")
    return report_root


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
