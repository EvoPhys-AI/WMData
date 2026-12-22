"""Load the machine-readable contracts shipped with the standard."""

from __future__ import annotations

import json
import sysconfig
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any


@lru_cache(maxsize=None)
def load_contract(name: str) -> dict[str, Any]:
    resource = files("wmdata_standard").joinpath("contracts", name)
    return json.loads(resource.read_text(encoding="utf-8"))


def dataset_contract() -> dict[str, Any]:
    return load_contract("dataset.schema.json")


def metadata_contracts() -> dict[str, Any]:
    return load_contract("metadata-contracts.json")


def local_registry_contract() -> dict[str, Any]:
    return load_contract("local-registry-contract.json")


@lru_cache(maxsize=1)
def central_registry_root() -> Path:
    source_root = Path(__file__).resolve().parents[3] / "registry"
    if (source_root / "index.json").is_file():
        return source_root
    installed_root = (
        Path(sysconfig.get_path("data")) / "share" / "wmdata_standard" / "registry"
    )
    if (installed_root / "index.json").is_file():
        return installed_root
    raise FileNotFoundError("WMData Central Registry index.json is not installed")


@lru_cache(maxsize=1)
def central_registry() -> dict[str, Any]:
    path = central_registry_root() / "index.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def registered_schemas() -> dict[str, Any]:
    index = central_registry()
    schemas: dict[str, dict[str, Any]] = {}
    for entry in index["schemas"]:
        schema_id = entry["schema_id"]
        relative = Path(entry["contract_path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or relative.parts[0] != "schemas"
            or relative.suffix.lower() != ".json"
        ):
            raise ValueError(
                f"Central Registry contract_path must be a safe JSON path below registry/schemas/: {relative}"
            )
        path = central_registry_root() / relative
        contract = json.loads(path.read_text(encoding="utf-8"))
        schemas[schema_id] = contract
    return {
        "registry_contract": (
            "The Central Schema Registry is append-only. Existing schema_id "
            "contracts and paths are immutable."
        ),
        "schema_id_pattern": index["schema_id_pattern"],
        "schemas": schemas,
    }


def storage_contract(profile_id: str = "wmdata_base_storage_v1") -> dict[str, Any]:
    for entry in load_contract("storage-profiles.json")["profiles"]:
        if entry["profile_id"] == profile_id:
            return load_contract(entry["contract_path"])
    raise ValueError(f"unsupported storage_profile {profile_id!r}")


def validate_storage_dispatch(profile_id: str, schema_id: str, content_type: str,
                              format_version: str, storage_type: str) -> None:
    """Reject incompatible physical mappings before opening a payload."""
    contract = storage_contract(profile_id)
    content = contract["content_types"].get(content_type)
    if content is not None and schema_id in registered_schemas()["schemas"] and (
        storage_type != content["storage_type"] or schema_id not in content["schema_ids"]
    ):
        raise ValueError(f"incompatible storage tuple for {content_type!r}/{schema_id!r}/{storage_type!r}")
    compact = "parquet_depth_u16_mm_v1"
    depth = schema_id == "depth/z_image@v1" or content_type == "depth_image"
    if format_version == compact and not (
        profile_id == "wmdata_depth_u16_mm_v1" and
        schema_id == "depth/z_image@v1" and content_type == "depth_image" and
        storage_type == "parquet"
    ):
        raise ValueError("parquet_depth_u16_mm_v1 requires the registered depth profile/schema/content/storage tuple")
    if depth:
        expected = compact if profile_id == "wmdata_depth_u16_mm_v1" else "parquet_aligned_v1"
        if (schema_id, content_type, storage_type, format_version) != (
            "depth/z_image@v1", "depth_image", "parquet", expected
        ):
            raise ValueError(f"depth storage mapping requires format_version {expected!r} in {profile_id}")
    versions = contract["format_versions"].get(storage_type)
    if versions is None or (storage_type not in contract.get("open_format_version_storage_types", [])
                            and format_version not in versions):
        raise ValueError(f"unsupported storage format {storage_type!r}/{format_version!r}")


__all__ = [
    "dataset_contract",
    "central_registry",
    "central_registry_root",
    "load_contract",
    "local_registry_contract",
    "metadata_contracts",
    "registered_schemas",
    "storage_contract",
    "validate_storage_dispatch",
]
