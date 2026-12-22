#!/usr/bin/env python3
"""Fail when a released Central Registry entry or contract is changed."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = Path("registry/index.json")
STORAGE_PATH = Path("src/wmdata_standard/contracts/storage-profile.json")
STORAGE_PROFILES_INDEX = Path("src/wmdata_standard/contracts/storage-profiles.json")


def _git_show(base_ref: str, path: Path) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{base_ref}:{path.as_posix()}"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"cannot read {path} from {base_ref}: "
            + result.stderr.decode("utf-8", errors="replace").strip()
        )
    return result.stdout


def _load_json_bytes(data: bytes, label: str) -> dict[str, Any]:
    value = json.loads(data.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label}: JSON root must be an object")
    return value


def _entry_map(index: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    entries = index.get("schemas")
    if not isinstance(entries, list):
        raise ValueError(f"{label}: schemas must be a list")
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("schema_id"), str):
            raise ValueError(f"{label}: every entry must have a string schema_id")
        schema_id = entry["schema_id"]
        if schema_id in result:
            raise ValueError(f"{label}: duplicate schema_id {schema_id!r}")
        result[schema_id] = entry
    return result


def check(base_ref: str) -> list[str]:
    errors: list[str] = []
    base_index = _load_json_bytes(_git_show(base_ref, INDEX_PATH), f"{base_ref}:{INDEX_PATH}")
    current_index = _load_json_bytes(
        (REPO_ROOT / INDEX_PATH).read_bytes(), INDEX_PATH.as_posix()
    )

    # A specification release may advance without changing any existing schema.
    release_fields = {"schemas", "specification_revision"}
    base_metadata = {key: value for key, value in base_index.items() if key not in release_fields}
    current_metadata = {
        key: value for key, value in current_index.items() if key not in release_fields
    }
    if current_metadata != base_metadata:
        errors.append("registry/index.json top-level contract changed")
    try:
        old_revision = tuple(map(int, base_index["specification_revision"].split(".")))
        new_revision = tuple(map(int, current_index["specification_revision"].split(".")))
        if len(new_revision) != 3 or new_revision < old_revision:
            errors.append("specification_revision must be a nondecreasing three-part version")
    except (KeyError, AttributeError, ValueError):
        errors.append("invalid specification_revision")

    base_entries = _entry_map(base_index, f"{base_ref}:{INDEX_PATH}")
    current_entries = _entry_map(current_index, INDEX_PATH.as_posix())

    for schema_id, base_entry in base_entries.items():
        current_entry = current_entries.get(schema_id)
        if current_entry is None:
            errors.append(f"released schema removed: {schema_id}")
            continue
        if current_entry != base_entry:
            errors.append(f"released index entry changed: {schema_id}")
            continue
        contract_path = Path(base_entry["contract_path"])
        try:
            base_contract = _git_show(base_ref, Path("registry") / contract_path)
            current_contract = (REPO_ROOT / "registry" / contract_path).read_bytes()
        except (OSError, RuntimeError) as exc:
            errors.append(f"cannot compare released contract {schema_id}: {exc}")
            continue
        if current_contract != base_contract:
            errors.append(f"released contract bytes changed: {schema_id}")

    for schema_id, entry in current_entries.items():
        relative = Path(entry["contract_path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or relative.parts[0] != "schemas"
            or relative.suffix.lower() != ".json"
        ):
            errors.append(
                f"unsafe contract_path for {schema_id}: {entry['contract_path']}"
            )
            continue
        contract_path = REPO_ROOT / "registry" / relative
        if not contract_path.is_file():
            errors.append(f"contract missing for {schema_id}: {entry['contract_path']}")
            continue
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"contract unreadable for {schema_id}: {exc}")
            continue
        if contract.get("schema_id") != schema_id:
            errors.append(f"contract schema_id mismatch: {schema_id}")
        if contract.get("modality") != entry.get("modality"):
            errors.append(f"contract modality mismatch: {schema_id}")

    profiles_to_check = [STORAGE_PATH]
    if (REPO_ROOT / STORAGE_PROFILES_INDEX).is_file():
        profiles_index = _load_json_bytes(
            (REPO_ROOT / STORAGE_PROFILES_INDEX).read_bytes(),
            STORAGE_PROFILES_INDEX.as_posix(),
        )
        raw_profiles = profiles_index.get("profiles", [])
        items = raw_profiles.values() if isinstance(raw_profiles, dict) else raw_profiles
        for item in items:
            fname = (item.get("contract_path") or item.get("contract_file")) if isinstance(item, dict) else None
            if isinstance(fname, str):
                candidate = STORAGE_PROFILES_INDEX.parent / fname
                if candidate not in profiles_to_check:
                    profiles_to_check.append(candidate)

    for profile_path in profiles_to_check:
        current_storage = _load_json_bytes(
            (REPO_ROOT / profile_path).read_bytes(), profile_path.as_posix()
        )
        current_content = current_storage.get("content_types", {})
        current_required = current_storage.get("required_stream_content_types", {})
        for schema_id in current_entries:
            allowed_types = {
                content_type
                for content_type, contract in current_content.items()
                if schema_id in contract.get("schema_ids", [])
            }
            if not allowed_types:
                errors.append(
                    f"central schema has no Storage Profile mapping in {profile_path.name}: {schema_id}"
                )
            if schema_id not in current_required:
                errors.append(
                    f"central schema has no required_stream_content_types entry in {profile_path.name}: {schema_id}"
                )
                continue
            unknown_required = set(current_required[schema_id]) - allowed_types
            if unknown_required:
                errors.append(
                    f"central schema requires unmapped content types {sorted(unknown_required)} in {profile_path.name}: {schema_id}"
                )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ref", required=True)
    args = parser.parse_args()
    try:
        errors = check(args.base_ref)
    except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"registry append-only check failed: {exc}")
        return 1
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Central Registry append-only check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
