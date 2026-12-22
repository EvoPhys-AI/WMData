"""Dataset-neutral EvoPhys WMData Specification 1.3.0 / Core 1.0 validation.

The checker validates published-package contracts. It deliberately does not
perform source preparation, canonical conversion, source-semantic auditing,
quality scoring, stream alignment, or model adaptation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from .caption import validate_caption_bindings, validate_caption_payloads

from .contracts import (
    dataset_contract,
    local_registry_contract,
    metadata_contracts,
    registered_schemas,
    storage_contract,
    validate_storage_dispatch,
)
from . import wilor_mano
from .depth import DEPTH_SCHEMA_ID, DEPTH_ARROW_SCHEMA, DEPTH_U16_FORMAT, check_depth_arrow_schema, iter_depth_frames


REQUIRED_TOP_LEVEL = {"dataset.json", "meta", "data"}
ALLOWED_TOP_LEVEL = REQUIRED_TOP_LEVEL | {"extensions"}
FORBIDDEN_TOP_LEVEL = {
    "schemas",
    "native",
    "lineage",
    "cache",
    "conversion_receipt.json",
}
DEFAULT_FFPROBE_TIMEOUT_SECONDS = 600.0


def _validate_ffprobe_timeout_seconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("ffprobe_timeout_seconds must be a positive finite number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("ffprobe_timeout_seconds must be a positive finite number")
    return timeout


@dataclass
class ValidationReport:
    root: str
    level: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def validation_status(self) -> str:
        if self.errors:
            return "FAIL"
        if any("conformance_unvalidated" in warning for warning in self.warnings):
            return "PASS_WITH_UNVALIDATED_STREAMS"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "validation_status": self.validation_status,
            "root": self.root,
            "level": self.level,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }


def _load_json(path: Path, report: ValidationReport) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        report.errors.append(f"missing required file: {path}")
        return None
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"cannot read JSON {path}: {exc}")
        return None
    if not isinstance(value, dict):
        report.errors.append(f"JSON root must be an object: {path}")
        return None
    return value


def _load_table(path: Path, report: ValidationReport) -> pa.Table | None:
    try:
        return pq.read_table(path)
    except FileNotFoundError:
        report.errors.append(f"missing required Parquet table: {path}")
    except Exception as exc:  # pyarrow exposes several format-specific errors
        report.errors.append(f"cannot read Parquet table {path}: {exc}")
    return None


def _rows(table: pa.Table, fields: Iterable[str] | None = None) -> list[dict[str, Any]]:
    if fields is not None:
        table = table.select([name for name in fields if name in table.column_names])
    return table.to_pylist()


def _is_present(value: Any) -> bool:
    return value is not None and value != ""


def _check_columns(
    label: str,
    table: pa.Table,
    required: Iterable[str],
    report: ValidationReport,
) -> bool:
    missing = sorted(set(required) - set(table.column_names))
    if missing:
        report.errors.append(f"{label}: missing required columns: {', '.join(missing)}")
        return False
    return True


def _check_forbidden_columns(
    label: str,
    table: pa.Table,
    forbidden: Iterable[str],
    report: ValidationReport,
) -> None:
    present = sorted(set(forbidden) & set(table.column_names))
    if present:
        report.errors.append(
            f"{label}: forbidden duplicate/execution fields are present: {', '.join(present)}"
        )


def _check_required_values(
    label: str,
    rows: list[dict[str, Any]],
    required: Iterable[str],
    report: ValidationReport,
) -> None:
    for index, row in enumerate(rows):
        missing = [name for name in required if not _is_present(row.get(name))]
        if missing:
            report.errors.append(
                f"{label}[{index}]: required values are null/empty: {', '.join(sorted(missing))}"
            )


def _check_unique(
    label: str,
    rows: list[dict[str, Any]],
    field_name: str,
    report: ValidationReport,
) -> None:
    seen: set[Any] = set()
    duplicates: set[Any] = set()
    for row in rows:
        value = row.get(field_name)
        if value is None:
            report.errors.append(f"{label}: null value in required identity field {field_name}")
        elif value in seen:
            duplicates.add(value)
        else:
            seen.add(value)
    if duplicates:
        preview = ", ".join(map(str, sorted(duplicates, key=str)[:8]))
        report.errors.append(f"{label}: duplicate {field_name}: {preview}")


def _check_layout(root: Path, report: ValidationReport) -> None:
    if not root.is_dir():
        report.errors.append(f"dataset root is not a directory: {root}")
        return
    names = {path.name for path in root.iterdir()}
    missing = sorted(REQUIRED_TOP_LEVEL - names)
    forbidden = sorted(FORBIDDEN_TOP_LEVEL & names)
    unexpected = sorted(names - ALLOWED_TOP_LEVEL)
    if missing:
        report.errors.append(f"dataset root missing entries: {', '.join(missing)}")
    if forbidden:
        report.errors.append(
            "published dataset contains standard-forbidden execution/source entries: "
            + ", ".join(forbidden)
        )
    if unexpected:
        report.errors.append(
            "published dataset has unexpected top-level entries: " + ", ".join(unexpected)
        )


def _check_dataset_json(value: dict[str, Any], report: ValidationReport) -> None:
    schema = dataset_contract()
    missing = sorted(set(schema["required"]) - set(value))
    if missing:
        report.errors.append(f"dataset.json: missing required fields: {', '.join(missing)}")
        return
    for key, expected in {
        "wmdata_version": "1.0",
    }.items():
        if value.get(key) != expected:
            report.errors.append(f"dataset.json: {key} must equal {expected!r}")
    try:
        storage_contract(value.get("storage_profile"))
    except ValueError as exc:
        report.errors.append(f"dataset.json: {exc}")
    for key in ("dataset_id", "dataset_version"):
        if not isinstance(value.get(key), str) or not value[key]:
            report.errors.append(f"dataset.json: {key} must be a non-empty string")
    for key in ("canonical_clock", "default_units", "schema_registry_version"):
        if key in value:
            report.errors.append(
                f"dataset.json: {key} is forbidden duplicate truth in Core 1.0"
            )


def _validate_trajectories(
    table: pa.Table,
    report: ValidationReport,
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    contract = metadata_contracts()
    spec = contract["tables"]["trajectories"]
    if not _check_columns("trajectories", table, spec["required_fields"], report):
        return [], {}
    rows = _rows(table)
    _check_forbidden_columns("trajectories", table, spec.get("forbidden_fields", []), report)
    _check_required_values("trajectories", rows, spec["required_fields"], report)
    for field_name in spec["unique_fields"]:
        _check_unique("trajectories", rows, field_name, report)
    allowed = set(contract["trajectory_statuses"])
    for row in rows:
        if row.get("status") not in allowed:
            report.errors.append(
                f"trajectory {row.get('trajectory_id')}: invalid status {row.get('status')!r}"
            )
    return rows, {
        row["trajectory_index"]: row
        for row in rows
        if row.get("trajectory_index") is not None
    }


def _validate_provenance(
    table: pa.Table,
    report: ValidationReport,
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    contract = metadata_contracts()
    spec = contract["tables"]["provenance"]
    if not _check_columns("provenance", table, spec["required_fields"], report):
        return [], {}
    rows = _rows(table)
    _check_forbidden_columns("provenance", table, spec.get("forbidden_fields", []), report)
    _check_required_values("provenance", rows, spec["required_fields"], report)
    _check_unique("provenance", rows, "provenance_id", report)
    origins = set(contract["provenance_origins"])
    method_pattern = re.compile(contract["method_id_pattern"])
    for row in rows:
        provenance_id = row.get("provenance_id")
        origin = row.get("origin")
        method_id = row.get("method_id")
        if origin not in origins:
            report.errors.append(f"provenance {provenance_id}: invalid origin {origin!r}")
        if origin != "native" and not _is_present(method_id):
            report.errors.append(
                f"provenance {provenance_id}: method_id is required for origin={origin!r}"
            )
        if _is_present(method_id) and method_pattern.fullmatch(str(method_id)) is None:
            report.errors.append(
                f"provenance {provenance_id}: invalid method_id grammar {method_id!r}"
            )
        if origin in {"fitted", "derived"} and not _is_present(row.get("code_version")):
            report.errors.append(
                f"provenance {provenance_id}: code_version is required for {origin} output"
            )
        refs = row.get("source_refs")
        if not isinstance(refs, list):
            report.errors.append(
                f"provenance {provenance_id}: source_refs must be a list"
            )
            continue
        for index, ref in enumerate(refs):
            if not isinstance(ref, dict):
                report.errors.append(
                    f"provenance {provenance_id}: source_refs[{index}] must be a struct"
                )
                continue
            unexpected = sorted(set(ref) - set(spec["source_ref_fields"]))
            if unexpected:
                report.errors.append(
                    f"provenance {provenance_id}: source_refs[{index}] has non-contract fields: "
                    + ", ".join(unexpected)
                )
            for field_name in ("kind", "namespace", "object_id"):
                if not _is_present(ref.get(field_name)):
                    report.errors.append(
                        f"provenance {provenance_id}: source_refs[{index}].{field_name} is required"
                    )
    return rows, {
        row["provenance_id"]: row
        for row in rows
        if row.get("provenance_id") is not None
    }


def _load_extension_schemas(
    root: Path,
    report: ValidationReport,
) -> dict[str, dict[str, Any]]:
    contract = local_registry_contract()
    path = root / contract["path"]
    if not path.is_file():
        return {}
    value = _load_json(path, report)
    if value is None:
        return {}
    if value.get("registry_format") != contract["registry_format"]:
        report.errors.append(
            f"{contract['path']}: registry_format must equal {contract['registry_format']!r}"
        )
    schemas = value.get("schemas")
    if not isinstance(schemas, list) or not schemas:
        report.errors.append(f"{contract['path']}: schemas must be a non-empty list")
        return {}
    standard_ids = set(registered_schemas()["schemas"])
    reserved_modalities = set(contract["reserved_standardized_modalities"])
    reserved_namespaces = set(contract["reserved_namespaces"])
    required = set(contract["required_entry_fields"])
    schema_pattern = re.compile(contract["schema_id_pattern"])
    modality_pattern = re.compile(contract["modality_pattern"])
    parsed: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(schemas):
        if not isinstance(entry, dict) or not required.issubset(entry):
            report.errors.append(
                f"{contract['path']}: schemas[{index}] must define schema_id, modality, and contract_path"
            )
            continue
        schema_id = entry.get("schema_id")
        modality = entry.get("modality")
        relative = entry.get("contract_path")
        if not isinstance(schema_id, str) or schema_pattern.fullmatch(schema_id) is None:
            report.errors.append(
                f"{contract['path']}: local schema_id {schema_id!r} must use <namespace>/<modality>/<representation>@vN"
            )
            continue
        if schema_id in parsed:
            report.errors.append(f"{contract['path']}: duplicate schema_id {schema_id!r}")
            continue
        if schema_id in standard_ids:
            report.errors.append(f"extension schema {schema_id!r} overrides a standard schema")
            continue
        namespace = schema_id.split("/", 1)[0]
        if namespace in reserved_namespaces:
            report.errors.append(
                f"extension schema {schema_id!r}: namespace {namespace!r} is reserved for the Central Registry"
            )
            continue
        if not isinstance(modality, str) or modality_pattern.fullmatch(modality) is None:
            report.errors.append(
                f"extension schema {schema_id!r}: modality must be a namespaced token"
            )
            continue
        if modality in reserved_modalities:
            report.errors.append(
                f"extension schema {schema_id!r}: modality {modality!r} is centrally registered and cannot be extended per Dataset"
            )
            continue
        if modality.split(".", 1)[0] in reserved_namespaces:
            report.errors.append(
                f"extension schema {schema_id!r}: modality namespace 'wmdata' is reserved for the Central Registry"
            )
            continue
        contract_path = Path(relative) if isinstance(relative, str) else None
        if (
            contract_path is None
            or contract_path.is_absolute()
            or ".." in contract_path.parts
            or not contract_path.parts
            or contract_path.suffix.lower() != ".json"
        ):
            report.errors.append(
                f"extension schema {schema_id!r}: contract_path must be a safe JSON path relative to extensions/"
            )
            continue
        spec = _load_json(root / "extensions" / contract_path, report)
        if spec is None:
            continue
        if spec.get("schema_id") != schema_id:
            report.errors.append(
                f"extension schema {schema_id!r}: contract self-declared schema_id does not match registry entry"
            )
            continue
        if spec.get("modality") != modality:
            report.errors.append(
                f"extension schema {schema_id!r}: contract self-declared modality does not match registry entry"
            )
            continue
        parsed[schema_id] = {**spec, "_wmdata_resolution_domain": "dataset_local"}
        report.warnings.append(
            f"extension schema {schema_id!r}: registry reference resolved; deep semantics are conformance_unvalidated until checked by the extension-specific toolchain"
        )
    return parsed


def _validate_streams(
    table: pa.Table,
    trajectories: dict[Any, dict[str, Any]],
    provenance: dict[Any, dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    report: ValidationReport,
    *,
    require_base_profile: bool = True,
    binding_stream_rows: Iterable[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    contract = metadata_contracts()
    spec = contract["tables"]["streams"]
    if not _check_columns("streams", table, spec["required_fields"], report):
        return [], {}
    rows = _rows(table)
    _check_forbidden_columns("streams", table, spec.get("forbidden_fields", []), report)
    _check_required_values("streams", rows, spec["required_fields"], report)
    _check_unique("streams", rows, "stream_id", report)
    origins = set(contract["timestamp_origins"])
    standard_registry = registered_schemas()["schemas"]
    central_schema_pattern = re.compile(registered_schemas()["schema_id_pattern"])
    local_schema_pattern = re.compile(local_registry_contract()["schema_id_pattern"])
    local_modality_pattern = re.compile(local_registry_contract()["modality_pattern"])
    closed_hand_ids = {
        schema_id
        for schema_id, schema in standard_registry.items()
        if schema.get("modality") == "hand"
    }
    by_trajectory: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    binding_by_trajectory: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for binding_row in binding_stream_rows:
        binding_by_trajectory[binding_row.get("trajectory_index")].append(binding_row)
    for row in rows:
        stream_id = row.get("stream_id")
        trajectory_index = row.get("trajectory_index")
        modality = row.get("modality")
        schema_id = row.get("schema_id")
        by_trajectory[trajectory_index].append(row)
        if not isinstance(stream_id, str) or not stream_id:
            report.errors.append("streams: stream_id must be a non-empty string")
        if trajectory_index not in trajectories:
            report.errors.append(
                f"stream {stream_id}: unknown trajectory_index {trajectory_index!r}"
            )
        if row.get("provenance_id") not in provenance:
            report.errors.append(
                f"stream {stream_id}: unknown provenance_id {row.get('provenance_id')!r}"
            )
        if not isinstance(row.get("sample_count"), int) or row["sample_count"] < 0:
            report.errors.append(f"stream {stream_id}: sample_count must be a nonnegative integer")
        if row.get("timestamp_origin") not in origins:
            report.errors.append(
                f"stream {stream_id}: invalid timestamp_origin {row.get('timestamp_origin')!r}"
            )
        if modality in {"rgb", "depth", "camera_pose"} and row.get("timestamp_origin") == "trajectory_anchor":
            report.errors.append(
                f"stream {stream_id}: {modality} MUST NOT use trajectory_anchor"
            )
        if (
            modality == "camera_calibration"
            and row.get("timestamp_origin") == "trajectory_anchor"
            and row.get("sample_count") != 1
        ):
            report.errors.append(
                f"stream {stream_id}: static calibration using trajectory_anchor must have sample_count=1"
            )
        schema = registry.get(schema_id)
        if schema is None:
            is_local_reference = (
                isinstance(schema_id, str)
                and local_schema_pattern.fullmatch(schema_id) is not None
            ) or (
                isinstance(modality, str)
                and local_modality_pattern.fullmatch(modality) is not None
            )
            is_future_central_reference = (
                isinstance(schema_id, str)
                and central_schema_pattern.fullmatch(schema_id) is not None
                and not is_local_reference
            )
            if is_future_central_reference:
                row["_wmdata_unsupported_schema"] = True
                report.warnings.append(
                    f"stream {stream_id}: central schema {schema_id!r} is unsupported_by_reader; this Stream is conformance_unvalidated"
                )
            else:
                report.errors.append(
                    f"stream {stream_id}: local schema reference {schema_id!r} is invalid or unresolved"
                )
        elif schema.get("modality") != modality:
            report.errors.append(
                f"stream {stream_id}: modality {modality!r} conflicts with schema {schema_id!r}"
            )
        required_base_schema = {
            "rgb": "rgb/frames@v1",
            "camera_pose": "camera_pose/pose9@v1",
        }.get(modality)
        if (
            required_base_schema is not None
            and schema_id != required_base_schema
            and not row.get("_wmdata_unsupported_schema")
        ):
            report.errors.append(
                f"stream {stream_id}: Core 1.0 {modality} MUST use {required_base_schema}"
            )
        if (
            modality == "hand"
            and schema_id not in closed_hand_ids
            and not row.get("_wmdata_unsupported_schema")
        ):
            report.errors.append(
                f"stream {stream_id}: hand MUST use the central closed Hand V1 registry"
            )
        if modality in {"rgb", "depth", "camera_pose", "camera_calibration"} and not _is_present(
            row.get("camera_frame_id")
        ):
            report.errors.append(f"stream {stream_id}: camera_frame_id is required")
        if modality in {"rgb", "depth", "camera_calibration"} and not _is_present(
            row.get("pixel_domain_id")
        ):
            report.errors.append(f"stream {stream_id}: pixel_domain_id is required")
        if modality == "hand":
            if row.get("side") not in {"left", "right"}:
                report.errors.append(f"stream {stream_id}: hand side must be left or right")
        elif _is_present(row.get("side")):
            report.errors.append(f"stream {stream_id}: side is only valid for hand streams")

    for trajectory_index, trajectory in trajectories.items():
        trajectory_rows = by_trajectory.get(trajectory_index, [])
        context_rows = trajectory_rows + binding_by_trajectory.get(trajectory_index, [])
        rgb = [
            row
            for row in context_rows
            if row.get("modality") == "rgb"
            and isinstance(row.get("sample_count"), int)
            and row["sample_count"] > 0
        ]
        pose = [
            row
            for row in context_rows
            if row.get("modality") == "camera_pose"
            and isinstance(row.get("sample_count"), int)
            and row["sample_count"] > 0
        ]
        if require_base_profile and not rgb:
            report.errors.append(
                f"trajectory {trajectory.get('trajectory_id')}: Base Modality Profile requires RGB"
            )
        if require_base_profile and not pose:
            report.errors.append(
                f"trajectory {trajectory.get('trajectory_id')}: Base Modality Profile requires camera_pose"
            )
        rgb_camera_frames = {row.get("camera_frame_id") for row in rgb}
        depth = [row for row in context_rows
                 if row.get("schema_id") == DEPTH_SCHEMA_ID
                 and isinstance(row.get("sample_count"), int) and row["sample_count"] > 0]
        image_camera_frames = rgb_camera_frames | {row.get("camera_frame_id") for row in depth}
        pose_frames = {row.get("camera_frame_id") for row in pose}
        annotation_rgb_frames = {
            row.get("camera_frame_id")
            for row in trajectory_rows
            if row.get("modality") == "rgb"
            and isinstance(row.get("sample_count"), int)
            and row["sample_count"] > 0
        }
        annotation_pose_frames = {
            row.get("camera_frame_id")
            for row in trajectory_rows
            if row.get("modality") == "camera_pose"
            and isinstance(row.get("sample_count"), int)
            and row["sample_count"] > 0
        }
        missing_pose = sorted(
            (rgb_camera_frames if require_base_profile else annotation_rgb_frames)
            - pose_frames,
            key=str,
        )
        if missing_pose:
            report.errors.append(
                f"trajectory {trajectory.get('trajectory_id')}: RGB camera_frame_id values lack camera_pose: "
                + ", ".join(map(str, missing_pose))
            )
        orphan_pose = sorted(
            (pose_frames if require_base_profile else annotation_pose_frames)
            - image_camera_frames,
            key=str,
        )
        if orphan_pose:
            report.errors.append(
                    f"trajectory {trajectory.get('trajectory_id')}: camera_pose camera_frame_id values lack target RGB/depth: "
                + ", ".join(map(str, orphan_pose))
            )
        rgb_bindings = {
            (row.get("camera_frame_id"), row.get("pixel_domain_id")) for row in rgb
        }
        depth_bindings = {(row.get("camera_frame_id"), row.get("pixel_domain_id")) for row in depth}
        image_bindings = rgb_bindings | depth_bindings
        calibration_bindings = {
            (row.get("camera_frame_id"), row.get("pixel_domain_id"))
            for row in context_rows
            if row.get("modality") == "camera_calibration"
            and isinstance(row.get("sample_count"), int)
            and row["sample_count"] > 0
        }
        if require_base_profile:
            for binding in sorted(rgb_bindings - calibration_bindings, key=str):
                report.errors.append(
                    f"trajectory {trajectory.get('trajectory_id')}: RGB binding {binding!r} "
                    "requires nonempty camera_calibration"
                )
        for binding in sorted(depth_bindings - calibration_bindings, key=str):
            report.errors.append(
                f"trajectory {trajectory.get('trajectory_id')}: depth binding {binding!r} requires nonempty camera_calibration"
            )
        for calibration in [
            row
            for row in trajectory_rows
            if row.get("modality") == "camera_calibration"
        ]:
            binding = (
                calibration.get("camera_frame_id"),
                calibration.get("pixel_domain_id"),
            )
            allowed_bindings = (image_bindings if calibration.get("schema_id") == "camera_calibration/pinhole@v2"
                                else rgb_bindings)
            if binding not in allowed_bindings:
                report.errors.append(
                    f"stream {calibration.get('stream_id')}: registered calibration binding does not match an "
                    + ("RGB/depth stream" if calibration.get("schema_id") == "camera_calibration/pinhole@v2" else "RGB stream")
                )
        for extension in [
            row
            for row in trajectory_rows
            if registry.get(row.get("schema_id"), {}).get("_wmdata_resolution_domain")
            == "dataset_local"
        ]:
            camera_id = extension.get("camera_frame_id")
            pixel_id = extension.get("pixel_domain_id")
            if _is_present(camera_id) and camera_id not in image_camera_frames:
                report.errors.append(
                    f"stream {extension.get('stream_id')}: extension camera_frame_id does not match an RGB/depth camera"
                )
            if _is_present(pixel_id) and not _is_present(camera_id):
                report.errors.append(
                    f"stream {extension.get('stream_id')}: pixel_domain_id requires camera_frame_id"
                )
            if _is_present(pixel_id) and (camera_id, pixel_id) not in image_bindings:
                report.errors.append(
                    f"stream {extension.get('stream_id')}: extension pixel binding does not match an RGB/depth stream"
                )
    unsupported = sorted(
        {
            str(row.get("schema_id"))
            for row in rows
            if row.get("_wmdata_unsupported_schema")
        }
    )
    if unsupported:
        report.stats["unsupported_schema_ids"] = unsupported
    return rows, {
        row["stream_id"]: row for row in rows if row.get("stream_id") is not None
    }


def _safe_relative_path(value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        return None
    return path


def _parse_checksum(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, str) or ":" not in value:
        return None
    algorithm, digest = value.split(":", 1)
    if not algorithm or not digest:
        return None
    return algorithm.lower(), digest.lower()


def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_files(
    root: Path,
    table: pa.Table,
    deep: bool,
    report: ValidationReport,
    profile_id: str = "wmdata_base_storage_v1",
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    storage = storage_contract(profile_id)
    spec = storage["tables"]["files"]
    if not _check_columns("files", table, spec["required_fields"], report):
        return [], {}
    rows = _rows(table)
    _check_forbidden_columns("files", table, spec.get("forbidden_fields", []), report)
    _check_required_values("files", rows, spec["required_fields"], report)
    for field_name in spec["unique_fields"]:
        _check_unique("files", rows, field_name, report)
    video_fields = set(spec["conditional_fields"])
    required_video_fields = {
        name
        for name, rule in spec["conditional_fields"].items()
        if not rule.get("required_when_applicable")
    }
    allowed_roots = set(storage["allowed_object_roots"])
    for row in rows:
        file_id = row.get("file_id")
        relative = _safe_relative_path(row.get("relative_path"))
        if relative is None:
            report.errors.append(f"file {file_id}: relative_path is missing or unsafe")
            continue
        if not relative.parts or relative.parts[0] not in allowed_roots:
            report.errors.append(
                f"file {file_id}: relative_path must resolve under an allowed object root: {', '.join(sorted(allowed_roots))}"
            )
        object_path = root / relative
        if not object_path.is_file():
            report.errors.append(f"file {file_id}: object does not exist: {relative}")
            continue
        parsed = _parse_checksum(row.get("checksum"))
        if parsed is None:
            report.errors.append(f"file {file_id}: checksum must use algorithm:value grammar")
        storage_type = row.get("storage_type")
        allowed_versions = storage["format_versions"].get(storage_type)
        open_storage_types = set(storage.get("open_format_version_storage_types", []))
        if allowed_versions is None:
            report.errors.append(f"file {file_id}: unsupported storage_type {storage_type!r}")
        elif not _is_present(row.get("format_version")):
            report.errors.append(f"file {file_id}: format_version must be non-empty")
        elif (
            storage_type not in open_storage_types
            and row.get("format_version") not in allowed_versions
        ):
            report.errors.append(
                f"file {file_id}: format_version {row.get('format_version')!r} is not registered for {storage_type}"
            )
        if not isinstance(row.get("byte_size"), int) or row["byte_size"] < 0:
            report.errors.append(f"file {file_id}: byte_size must be nonnegative")
        if storage_type == "video":
            missing = sorted(
                name for name in required_video_fields if not _is_present(row.get(name))
            )
            if missing:
                report.errors.append(
                    f"file {file_id}: video fields are required: {', '.join(missing)}"
                )
            for name in (
                "video_width",
                "video_height",
                "video_time_base_num",
                "video_time_base_den",
            ):
                if not isinstance(row.get(name), int) or row[name] <= 0:
                    report.errors.append(f"file {file_id}: {name} must be a positive integer")
            gop = row.get("video_gop_size")
            if _is_present(gop) and (not isinstance(gop, int) or gop <= 0):
                report.errors.append(
                    f"file {file_id}: video_gop_size must be a positive integer when declared"
                )
        else:
            unexpected = sorted(name for name in video_fields if _is_present(row.get(name)))
            if unexpected:
                report.errors.append(
                    f"file {file_id}: video-only fields present on {storage_type}: "
                    + ", ".join(unexpected)
                )
        if deep:
            if row.get("byte_size") != object_path.stat().st_size:
                report.errors.append(f"file {file_id}: byte_size does not match ready object")
            if parsed is not None:
                algorithm, expected = parsed
                try:
                    actual = _hash_file(object_path, algorithm)
                except ValueError:
                    report.errors.append(
                        f"file {file_id}: unsupported checksum algorithm {algorithm!r}"
                    )
                else:
                    if actual.lower() != expected:
                        report.errors.append(
                            f"file {file_id}: checksum does not match ready object"
                        )
    return rows, {
        row["file_id"]: row for row in rows if row.get("file_id") is not None
    }


def _validate_extents(
    table: pa.Table,
    streams: dict[Any, dict[str, Any]],
    files: dict[Any, dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    report: ValidationReport,
    profile_id: str = "wmdata_base_storage_v1",
) -> list[dict[str, Any]]:
    storage = storage_contract(profile_id)
    spec = storage["tables"]["extents"]
    if not _check_columns("extents", table, spec["required_fields"], report):
        return []
    rows = _rows(table)
    _check_required_values("extents", rows, spec["required_fields"], report)
    coverage: dict[tuple[Any, Any], list[tuple[int, int]]] = defaultdict(list)
    video_timestamp_chunks: dict[Any, list[tuple[int, list[int]]]] = defaultdict(list)
    row_group_owners: dict[tuple[Any, Any], Any] = {}
    referenced_files: set[Any] = set()
    for row in rows:
        stream_id = row.get("stream_id")
        file_id = row.get("file_id")
        stream = streams.get(stream_id)
        file_row = files.get(file_id)
        if stream is None:
            report.errors.append(f"extent: unknown stream_id {stream_id!r}")
        if file_row is None:
            report.errors.append(f"extent for stream {stream_id}: unknown file_id {file_id!r}")
            continue
        referenced_files.add(file_id)
        start = row.get("logical_sample_start")
        count = row.get("logical_sample_count")
        if not isinstance(start, int) or start < 0 or not isinstance(count, int) or count <= 0:
            report.errors.append(
                f"extent for stream {stream_id}: logical range must use nonnegative start and positive count"
            )
            continue
        content_type = file_row.get("content_type")
        coverage[(stream_id, content_type)].append((start, count))
        storage_type = file_row.get("storage_type")
        content_contract = storage["content_types"].get(content_type)
        schema_spec = (
            registry.get(stream.get("schema_id"), {}) if stream is not None else {}
        )
        is_dataset_local = (
            schema_spec.get("_wmdata_resolution_domain") == "dataset_local"
        )
        is_unsupported_central = bool(
            stream is not None and stream.get("_wmdata_unsupported_schema")
        )
        if content_contract is None and is_dataset_local:
            if (
                not isinstance(content_type, str)
                or not ("/" in content_type or ":" in content_type)
            ):
                report.errors.append(
                    f"extent for stream {stream_id}: local content_type must be namespaced"
                )
        elif content_contract is None and is_unsupported_central:
            report.warnings.append(
                f"extent for stream {stream_id}: content_type {content_type!r} is conformance_unvalidated because the central schema is unsupported_by_reader"
            )
        elif content_contract is None:
            report.errors.append(
                f"extent for stream {stream_id}: unregistered content_type {content_type!r}"
            )
        elif content_contract["storage_type"] != storage_type:
            report.errors.append(
                f"file {file_id}: content_type {content_type!r} is incompatible with storage_type {storage_type!r}"
            )
        elif stream is not None and stream.get("schema_id") not in content_contract["schema_ids"]:
            message = (
                f"extent for stream {stream_id}: content_type {content_type!r} is incompatible with schema {stream.get('schema_id')!r}"
            )
            if is_unsupported_central:
                report.warnings.append(message + "; conformance_unvalidated")
            else:
                report.errors.append(message)
        if stream is not None:
            try:
                validate_storage_dispatch(profile_id, stream.get("schema_id"), content_type,
                                          file_row.get("format_version"), storage_type)
            except ValueError as exc:
                report.errors.append(f"file {file_id}: {exc}")
        if storage_type == "parquet":
            row_group_id = row.get("row_group_id")
            if not isinstance(row_group_id, int) or row_group_id < 0:
                report.errors.append(f"extent for stream {stream_id}: row_group_id is required")
            else:
                owner_key = (file_id, row_group_id)
                if owner_key in row_group_owners:
                    report.errors.append(
                        f"file {file_id}/row_group {row_group_id}: parquet_aligned_v1 row group is owned by multiple Extents"
                    )
                else:
                    row_group_owners[owner_key] = stream_id
            if _is_present(row.get("row_offset_in_group")):
                report.errors.append(
                    f"file {file_id}/row_group {row_group_id}: parquet_aligned_v1 requires null row_offset_in_group"
                )
        if storage_type == "video":
            start_pts = row.get("video_pts_start")
            frame_pts = row.get("video_frame_pts")
            timestamps = row.get("video_timestamp_ns")
            if not isinstance(start_pts, int) or isinstance(start_pts, bool):
                report.errors.append(
                    f"extent for stream {stream_id}: video_pts_start is required"
                )
            for field_name, values in (
                ("video_frame_pts", frame_pts),
                ("video_timestamp_ns", timestamps),
            ):
                if (
                    not isinstance(values, list)
                    or len(values) != count
                    or any(not isinstance(value, int) or isinstance(value, bool) for value in values)
                ):
                    report.errors.append(
                        f"extent for stream {stream_id}: {field_name} must contain exactly logical_sample_count int64 values"
                    )
            if isinstance(frame_pts, list) and frame_pts and start_pts != frame_pts[0]:
                report.errors.append(
                    f"extent for stream {stream_id}: video_pts_start must equal the first video_frame_pts value"
                )
            if isinstance(timestamps, list) and len(timestamps) == count:
                if any(value < 0 for value in timestamps if isinstance(value, int)):
                    report.errors.append(
                        f"extent for stream {stream_id}: video_timestamp_ns must be nonnegative"
                    )
                if all(isinstance(value, int) and not isinstance(value, bool) for value in timestamps):
                    video_timestamp_chunks[stream_id].append((start, timestamps))

    for (stream_id, content_type), ranges in coverage.items():
        expected_start = 0
        for start, count in sorted(ranges):
            if start != expected_start:
                report.errors.append(
                    f"stream {stream_id}/{content_type}: extent gap or overlap at logical sample {expected_start}"
                )
                break
            expected_start += count
        stream = streams.get(stream_id)
        if stream is not None and expected_start != stream.get("sample_count"):
            report.errors.append(
                f"stream {stream_id}/{content_type}: extent coverage {expected_start} != sample_count {stream.get('sample_count')}"
            )
    for stream_id, stream in streams.items():
        observed = {key[1] for key in coverage if key[0] == stream_id}
        if not observed:
            if stream.get("sample_count") == 0:
                continue
            report.errors.append(f"stream {stream_id}: no declared Extent")
            continue
        required = set(
            storage["required_stream_content_types"].get(stream.get("schema_id"), [])
        )
        missing = sorted(required - observed)
        if missing:
            report.errors.append(
                f"stream {stream_id}: missing required physical content: {', '.join(missing)}"
            )
    for stream_id, chunks in video_timestamp_chunks.items():
        timestamps = [
            value
            for _, chunk in sorted(chunks, key=lambda item: item[0])
            for value in chunk
        ]
        if any(right < left for left, right in zip(timestamps, timestamps[1:])):
            report.errors.append(
                f"stream {stream_id}: canonical video_timestamp_ns values are not monotonic"
            )
    for file_id in files:
        if file_id not in referenced_files:
            report.errors.append(f"file {file_id}: ready object has no declared Extent")
    return rows


def _arrow_list_shape(data_type: pa.DataType) -> list[int | None] | None:
    shape: list[int | None] = []
    current = data_type
    while (
        pa.types.is_fixed_size_list(current)
        or pa.types.is_list(current)
        or pa.types.is_large_list(current)
    ):
        shape.append(current.list_size if pa.types.is_fixed_size_list(current) else None)
        current = current.value_type
    if not pa.types.is_float32(current):
        return None
    return shape


def _arrow_is_uint8_frame(data_type: pa.DataType) -> bool:
    shape: list[int | None] = []
    current = data_type
    while (
        pa.types.is_fixed_size_list(current)
        or pa.types.is_list(current)
        or pa.types.is_large_list(current)
    ):
        shape.append(current.list_size if pa.types.is_fixed_size_list(current) else None)
        current = current.value_type
    return (
        pa.types.is_uint8(current)
        and len(shape) == 3
        and shape[2] in {None, 3}
    )


def _logical_float32_shape(value: Any) -> list[int | None] | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"float32\[([^]]+)\]", value)
    if match is None:
        return None
    result: list[int | None] = []
    for token in match.group(1).split(","):
        token = token.strip()
        if token in {"J", "N", "*"}:
            result.append(None)
        elif token.isdigit() and int(token) > 0:
            result.append(int(token))
        else:
            return None
    return result


def _physical_type_matches(data_type: pa.DataType, physical_type: Any) -> bool:
    if physical_type == "float64":
        return pa.types.is_float64(data_type)
    if physical_type == "float32":
        return pa.types.is_float32(data_type)
    if physical_type == "int32":
        return pa.types.is_int32(data_type)
    if physical_type == "int64":
        return pa.types.is_int64(data_type)
    if physical_type == "string":
        return pa.types.is_string(data_type) or pa.types.is_large_string(data_type)
    return True


def _check_registered_arrow_schema(
    stream: dict[str, Any],
    arrow_schema: pa.Schema,
    registry: dict[str, dict[str, Any]],
    report: ValidationReport,
    format_version: str = "parquet_aligned_v1",
) -> None:
    schema_id = stream.get("schema_id")
    spec = registry.get(schema_id)
    if spec is None or spec.get("_wmdata_resolution_domain") == "dataset_local":
        return
    if schema_id == wilor_mano.SCHEMA_ID:
        try:
            wilor_mano.validate_schema(arrow_schema)
        except ValueError as exc:
            report.errors.append(f"stream {stream.get('stream_id')}: {exc}")
    if schema_id == DEPTH_SCHEMA_ID:
        try:
            check_depth_arrow_schema(arrow_schema, format_version=format_version)
        except ValueError as exc:
            report.errors.append(f"stream {stream.get('stream_id')}: {exc}")
            return
        if format_version == DEPTH_U16_FORMAT:
            arrow_schema = pa.schema([
                DEPTH_ARROW_SCHEMA.field("depth_m") if field.name == "depth_mm" else field
                for field in arrow_schema
            ])
    fields = spec.get("fields")
    if not isinstance(fields, list):
        return
    required = [field["name"] for field in fields if field.get("required") is True]
    missing = sorted(set(required) - set(arrow_schema.names))
    if missing:
        report.errors.append(
            f"stream {stream.get('stream_id')}/{schema_id}: payload missing fields: {', '.join(missing)}"
        )
        return
    if spec.get("additional_payload_fields") is False and set(arrow_schema.names) != {
        field["name"] for field in fields
    }:
        report.errors.append(
            f"stream {stream.get('stream_id')}/{schema_id}: payload columns must be exactly "
            + ", ".join(field["name"] for field in fields)
        )
    forbidden = set(metadata_contracts()["forbidden_payload_fields"])
    present_forbidden = sorted(forbidden & set(arrow_schema.names))
    if present_forbidden:
        report.errors.append(
            f"stream {stream.get('stream_id')}/{schema_id}: payload contains forbidden per-sample/duplicate truth fields: "
            + ", ".join(present_forbidden)
        )
    for field in fields:
        expected = _logical_float32_shape(field.get("logical_type"))
        if field["name"] not in arrow_schema.names:
            continue
        actual_type = arrow_schema.field(field["name"]).type
        if expected is not None:
            actual = _arrow_list_shape(actual_type)
            if actual is None or len(actual) != len(expected) or any(
                wanted is not None and got is not None and got != wanted
                for got, wanted in zip(actual, expected)
            ):
                report.errors.append(
                    f"stream {stream.get('stream_id')}/{schema_id}: {field['name']} must be float32{expected}"
                )
        if field.get("logical_type") == "uint8[H,W,3]" and not _arrow_is_uint8_frame(
            actual_type
        ):
            report.errors.append(
                f"stream {stream.get('stream_id')}/{schema_id}: {field['name']} must be a rank-3 uint8 array with three RGB channels"
            )
        physical_type = field.get("physical_type")
        if physical_type is not None and not _physical_type_matches(
            actual_type, physical_type
        ):
            report.errors.append(
                f"stream {stream.get('stream_id')}/{schema_id}: {field['name']} must be {physical_type}"
            )


def _read_row_group_table(
    parquet_file: pq.ParquetFile,
    row_group_id: int,
    names: Iterable[str],
) -> pa.Table:
    available = set(parquet_file.schema_arrow.names)
    selected = sorted({name for name in names if name in available})
    return parquet_file.read_row_group(row_group_id, columns=selected)


def _read_row_group_columns(
    parquet_file: pq.ParquetFile,
    row_group_id: int,
    names: Iterable[str],
) -> dict[str, list[Any]]:
    table = _read_row_group_table(parquet_file, row_group_id, names)
    return {name: table[name].to_pylist() for name in table.column_names}


def _rotation6d_is_orthonormal(rotation: Any) -> bool:
    if not isinstance(rotation, list) or len(rotation) != 6:
        return False
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in rotation):
        return False
    a1 = [float(value) for value in rotation[:3]]
    a2 = [float(value) for value in rotation[3:]]
    n1 = math.sqrt(sum(value * value for value in a1))
    n2 = math.sqrt(sum(value * value for value in a2))
    dot = sum(left * right for left, right in zip(a1, a2))
    return abs(n1 - 1.0) <= 1e-4 and abs(n2 - 1.0) <= 1e-4 and abs(dot) <= 1e-4


def _validate_pose_column(
    stream_id: Any,
    field_name: str,
    values: list[Any],
    statuses: list[Any] | None,
    report: ValidationReport,
    *,
    nested_count: int | None = None,
) -> None:
    for index, value in enumerate(values):
        status = statuses[index] if statuses is not None and index < len(statuses) else None
        if status != "valid":
            continue
        poses = value if nested_count is not None else [value]
        if (
            not isinstance(poses, list)
            or (nested_count is not None and len(poses) != nested_count)
        ):
            report.errors.append(
                f"stream {stream_id}: valid {field_name}[{index}] is malformed"
            )
            continue
        malformed = False
        for pose in poses:
            if (
                not isinstance(pose, list)
                or len(pose) != 9
                or not all(
                    isinstance(item, (int, float)) and math.isfinite(item)
                    for item in pose
                )
                or not _rotation6d_is_orthonormal(pose[3:9])
            ):
                malformed = True
                break
        if malformed:
            report.errors.append(
                f"stream {stream_id}: valid {field_name}[{index}] is not finite proper pose9"
            )


def _flatten_finite(value: Any) -> list[float] | None:
    stack = [value]
    result: list[float] = []
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, (int, float)) and math.isfinite(item):
            result.append(float(item))
        else:
            return None
    return result


def _value_matches_shape(value: Any, shape: list[int | None]) -> bool:
    if not shape:
        return isinstance(value, (int, float)) and math.isfinite(value)
    if not isinstance(value, list):
        return False
    wanted = shape[0]
    if wanted is not None and len(value) != wanted:
        return False
    return all(_value_matches_shape(item, shape[1:]) for item in value)


def _rgb_frame_dimensions(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, list) or not value:
        return None
    height = len(value)
    first_row = value[0]
    if not isinstance(first_row, list) or not first_row:
        return None
    width = len(first_row)
    for row in value:
        if not isinstance(row, list) or len(row) != width:
            return None
        for pixel in row:
            if (
                not isinstance(pixel, list)
                or len(pixel) != 3
                or any(
                    not isinstance(channel, int)
                    or isinstance(channel, bool)
                    or channel < 0
                    or channel > 255
                    for channel in pixel
                )
            ):
                return None
    return width, height


def _rgb_dimensions_by_binding(
    root: Path,
    streams: dict[Any, dict[str, Any]],
    files: dict[Any, dict[str, Any]],
    extents: list[dict[str, Any]],
    report: ValidationReport,
) -> dict[tuple[Any, Any, Any], tuple[int, int]]:
    dimensions: dict[tuple[Any, Any, Any], set[tuple[int, int]]] = defaultdict(set)
    for extent in extents:
        stream = streams.get(extent.get("stream_id"))
        file_row = files.get(extent.get("file_id"))
        if (
            stream is None
            or file_row is None
            or stream.get("modality") != "rgb"
        ):
            continue
        binding = (
            stream.get("trajectory_index"),
            stream.get("camera_frame_id"),
            stream.get("pixel_domain_id"),
        )
        if file_row.get("content_type") == "rgb_video":
            width = file_row.get("video_width")
            height = file_row.get("video_height")
            if (
                isinstance(width, int)
                and not isinstance(width, bool)
                and width > 0
                and isinstance(height, int)
                and not isinstance(height, bool)
                and height > 0
            ):
                dimensions[binding].add((width, height))
            continue

    resolved: dict[tuple[Any, Any, Any], tuple[int, int]] = {}
    for binding, observed in dimensions.items():
        if len(observed) != 1:
            report.errors.append(
                "RGB pixel-domain binding "
                f"{binding!r} has inconsistent declared dimensions: {sorted(observed)}"
            )
            continue
        resolved[binding] = next(iter(observed))
    return resolved


def _validate_deep_parquet(
    root: Path,
    streams: dict[Any, dict[str, Any]],
    files: dict[Any, dict[str, Any]],
    extents: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    report: ValidationReport,
    aligned_rgb: dict[Any, Any] | None = None,
    profile_id: str = "wmdata_base_storage_v1",
    numeric_payload_checker: Callable[[str, pa.Table], dict[str, Any] | None] | None = None,
) -> None:
    cache: dict[Any, pq.ParquetFile] = {}
    claimed: dict[Any, set[int]] = defaultdict(set)
    timestamp_chunks: dict[Any, list[tuple[int, list[Any]]]] = defaultdict(list)
    calibration_chunks: dict[Any, list[tuple[int, list[tuple[int, str]]]]] = defaultdict(list)
    depth_observations: dict[Any, list[tuple[int, int | None, int | None]]] = defaultdict(list)
    depth_dimensions: dict[Any, tuple[int, int]] = {}
    calibration_geometry: dict[Any, list[tuple[int, list[tuple[int, str, Any, Any]]]]] = defaultdict(list)
    rgb_dimensions = _rgb_dimensions_by_binding(root, streams, files, extents, report)
    for extent in extents:
        file_id = extent.get("file_id")
        file_row = files.get(file_id)
        stream = streams.get(extent.get("stream_id"))
        if file_row is None or stream is None or file_row.get("storage_type") != "parquet":
            continue
        try:
            validate_storage_dispatch(profile_id, stream.get("schema_id"), file_row.get("content_type"),
                                      file_row.get("format_version"), file_row.get("storage_type"))
        except ValueError as exc:
            report.errors.append(f"file {file_id}: {exc}")
            continue
        relative = _safe_relative_path(file_row.get("relative_path"))
        if relative is None:
            continue
        try:
            parquet_file = cache.setdefault(file_id, pq.ParquetFile(root / relative))
        except Exception as exc:
            report.errors.append(f"file {file_id}: cannot inspect Parquet object: {exc}")
            continue
        row_group_id = extent.get("row_group_id")
        if (
            not isinstance(row_group_id, int)
            or row_group_id < 0
            or row_group_id >= parquet_file.num_row_groups
        ):
            report.errors.append(f"file {file_id}: invalid row_group_id {row_group_id!r}")
            continue
        claimed[file_id].add(row_group_id)
        metadata = parquet_file.metadata.row_group(row_group_id)
        if metadata.num_rows != extent.get("logical_sample_count"):
            report.errors.append(
                f"file {file_id}/row_group {row_group_id}: row count does not equal Extent logical_sample_count"
            )
        _check_registered_arrow_schema(stream, parquet_file.schema_arrow, registry, report, file_row.get("format_version"))
        schema_id = stream.get("schema_id")
        if schema_id == DEPTH_SCHEMA_ID:
            stream_id = stream.get("stream_id")
            times = []
            try:
                identity = _read_row_group_columns(
                    parquet_file, row_group_id, {"stream_id", "sample_index", "frame_index"}
                )
                if any(value != stream_id for value in identity.get("stream_id", [])):
                    report.errors.append(f"stream {stream_id}: payload stream_id does not match Extent target")
                logical_start = int(extent.get("logical_sample_start", 0))
                for field in ("sample_index", "frame_index"):
                    values = identity.get(field)
                    if values is not None and values != list(range(logical_start, logical_start + len(values))):
                        report.errors.append(f"stream {stream_id}: {field} does not match logical Extent range")
                for frame in iter_depth_frames(parquet_file, row_groups=[row_group_id], format_version=file_row.get("format_version")):
                    times.append(frame.timestamp_ns)
                    depth_observations[stream_id].append((frame.timestamp_ns, frame.width, frame.height))
                    if frame.width is not None:
                        dimensions = (frame.width, frame.height)
                        if stream_id in depth_dimensions and depth_dimensions[stream_id] != dimensions:
                            report.errors.append(f"stream {stream_id}: depth dimensions change between Extents")
                        depth_dimensions[stream_id] = dimensions
                timestamp_chunks[stream_id].append((int(extent.get("logical_sample_start", 0)), times))
            except (ValueError, pa.ArrowException) as exc:
                report.errors.append(f"stream {stream_id}/row_group {row_group_id}: {exc}")
            continue
        schema_spec = registry.get(schema_id, {})
        schema_fields = (
            []
            if schema_spec.get("_wmdata_resolution_domain") == "dataset_local"
            else schema_spec.get("fields", [])
        )
        names = {
            "stream_id",
            "sample_index",
            "frame_index",
            *[field.get("name") for field in schema_fields if field.get("name")],
            *metadata_contracts()["forbidden_payload_fields"],
        }
        numeric_evidence = {}
        try:
            if numeric_payload_checker is None:
                columns = _read_row_group_columns(parquet_file, row_group_id, names)
            else:
                table = _read_row_group_table(parquet_file, row_group_id, names)
        except Exception as exc:  # Decoding can fail after the footer was read successfully.
            report.errors.append(
                f"file {file_id}/row_group {row_group_id}: cannot read Parquet payload: {exc}"
            )
            continue
        if numeric_payload_checker is not None:
            checked = None if schema_id == wilor_mano.SCHEMA_ID else numeric_payload_checker(schema_id, table)
            if checked is not None:
                numeric_evidence = checked
            try:
                columns = {name: table[name].to_pylist() for name in table.column_names
                           if name not in numeric_evidence}
            except Exception as exc:
                report.errors.append(
                    f"file {file_id}/row_group {row_group_id}: cannot read Parquet payload: {exc}"
                )
                continue
        statuses = columns.get("status")
        if schema_id == wilor_mano.SCHEMA_ID and statuses is not None:
            try:
                mano_assets = wilor_mano.validate_schema(parquet_file.schema_arrow)
            except ValueError:
                continue  # Already reported when checking the registered Arrow schema.
            for index in range(len(statuses)):
                try:
                    wilor_mano.validate_row({key: values[index] for key, values in columns.items()},
                                            require_pred_cam="MANO_RIGHT.pkl" in mano_assets)
                except (TypeError, ValueError, KeyError) as exc:
                    report.errors.append(f"stream {stream.get('stream_id')}/{schema_id}: invalid MANO row {index}: {exc}")
                    break
        if statuses is not None and any(value not in {"valid", "fail"} for value in statuses):
            report.errors.append(
                f"stream {stream.get('stream_id')}/{schema_id}: status must be valid or fail"
            )
        for field in schema_fields:
            field_name = field.get("name")
            if field.get("required") is not True:
                continue
            if field_name in numeric_evidence:
                flags = numeric_evidence[field_name]
                expected_shape = _logical_float32_shape(field.get("logical_type"))
                for index, present in enumerate(flags["present"]):
                    status = statuses[index] if statuses is not None and index < len(statuses) else None
                    if field.get("null_when_status") == status == "fail":
                        if present:
                            report.errors.append(
                                f"stream {stream.get('stream_id')}/{schema_id}: failed observation payload field {field_name}[{index}] must be null"
                            )
                    elif not present:
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: required payload field {field_name}[{index}] is null/empty"
                        )
                    elif not flags["shape_ok"][index]:
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: payload field {field_name}[{index}] does not match logical float32{expected_shape}"
                        )
                continue
            values = columns.get(field_name)
            if values is None:
                report.errors.append(
                    f"stream {stream.get('stream_id')}/{schema_id}: required payload field {field_name} is missing"
                )
                continue
            for index, value in enumerate(values):
                status = (
                    statuses[index]
                    if statuses is not None and index < len(statuses)
                    else None
                )
                if field.get("null_when_status") == status == "fail":
                    if _is_present(value):
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: failed observation payload field {field_name}[{index}] must be null"
                        )
                    continue
                if _is_present(value):
                    if field.get("logical_type") == "uint8[H,W,3]":
                        if _rgb_frame_dimensions(value) is None:
                            report.errors.append(
                                f"stream {stream.get('stream_id')}/{schema_id}: payload field {field_name}[{index}] must be a nonempty uint8[H,W,3] RGB frame"
                            )
                        continue
                    expected_shape = _logical_float32_shape(field.get("logical_type"))
                    if (
                        expected_shape is not None
                        and not _value_matches_shape(value, expected_shape)
                    ):
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: payload field {field_name}[{index}] does not match logical float32{expected_shape}"
                        )
                    if field.get("physical_type") in {"float32", "float64"} and (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                    ):
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: payload field {field_name}[{index}] must be finite"
                        )
                    continue
                report.errors.append(
                    f"stream {stream.get('stream_id')}/{schema_id}: required payload field {field_name}[{index}] is null/empty"
                )
        for field in schema_fields:
            allowed = field.get("allowed_values")
            values = columns.get(field.get("name"))
            if allowed is not None and values is not None and any(
                value not in set(allowed) for value in values
            ):
                report.errors.append(
                    f"stream {stream.get('stream_id')}/{schema_id}: {field.get('name')} contains values outside its schema enum"
                )
        timestamps = columns.get("timestamp_ns", [])
        if any(not isinstance(value, int) or value < 0 for value in timestamps):
            report.errors.append(
                f"stream {stream.get('stream_id')}: timestamp_ns must be nonnegative integer nanoseconds"
            )
        if (
            stream.get("modality") == "camera_calibration"
            and stream.get("timestamp_origin") == "trajectory_anchor"
            and any(value != 0 for value in timestamps)
        ):
            report.errors.append(
                f"stream {stream.get('stream_id')}: static calibration using trajectory_anchor must have timestamp_ns=0"
            )
        timestamp_chunks[stream.get("stream_id")].append(
            (int(extent.get("logical_sample_start", 0)), timestamps)
        )
        payload_stream_ids = columns.get("stream_id")
        if payload_stream_ids is not None and any(
            value != stream.get("stream_id") for value in payload_stream_ids
        ):
            report.errors.append(
                f"stream {stream.get('stream_id')}/{schema_id}: payload stream_id does not match Extent target"
            )
        logical_start = int(extent.get("logical_sample_start", 0))
        for index_field in ("sample_index", "frame_index"):
            indices = columns.get(index_field)
            if indices is not None and indices != list(
                range(logical_start, logical_start + len(indices))
            ):
                report.errors.append(
                    f"stream {stream.get('stream_id')}/{schema_id}: {index_field} does not match logical Extent range"
                )
        if schema_id == "camera_pose/pose9@v1":
            if "pose9" in numeric_evidence:
                for index, proper in enumerate(numeric_evidence["pose9"]["proper_pose9"]):
                    status = statuses[index] if statuses is not None and index < len(statuses) else None
                    if status == "valid" and not proper:
                        report.errors.append(
                            f"stream {stream.get('stream_id')}: valid pose9[{index}] is not finite proper pose9"
                        )
            else:
                _validate_pose_column(
                    stream.get("stream_id"),
                    "pose9",
                    columns.get("pose9", []),
                    statuses,
                    report,
                )
        elif schema_id == "hand/wrist_pose@v1":
            _validate_pose_column(
                stream.get("stream_id"),
                "wrist_pose9",
                columns.get("wrist_pose9", []),
                statuses,
                report,
            )
        elif schema_id == "hand/joint_poses25@v1":
            _validate_pose_column(
                stream.get("stream_id"),
                "joint_pose_ref",
                columns.get("joint_pose_ref", []),
                statuses,
                report,
                nested_count=25,
            )
        if stream.get("modality") == "camera_calibration":
            calibration_chunks[stream.get("stream_id")].append(
                (logical_start, list(zip(timestamps, statuses or [])))
            )
            widths = columns.get("image_width", [])
            heights = columns.get("image_height", [])
            calibration_geometry[stream.get("stream_id")].append(
                (logical_start, list(zip(timestamps, statuses or [], widths, heights)))
            )
            expected_dimensions = rgb_dimensions.get(
                (
                    stream.get("trajectory_index"),
                    stream.get("camera_frame_id"),
                    stream.get("pixel_domain_id"),
                )
            )
            for index, (width, height) in enumerate(zip(widths, heights)):
                if (
                    not isinstance(width, int)
                    or isinstance(width, bool)
                    or width <= 0
                    or not isinstance(height, int)
                    or isinstance(height, bool)
                    or height <= 0
                ):
                    report.errors.append(
                        f"stream {stream.get('stream_id')}/{schema_id}: image dimensions[{index}] must be positive int32 values"
                    )
                elif expected_dimensions is not None and (
                    width,
                    height,
                ) != expected_dimensions:
                    report.errors.append(
                        f"stream {stream.get('stream_id')}/{schema_id}: image dimensions[{index}] "
                        f"{width}x{height} do not match bound RGB pixel domain "
                        f"{expected_dimensions[0]}x{expected_dimensions[1]}"
                    )
            if statuses is not None:
                fx_values = columns.get("fx", [])
                fy_values = columns.get("fy", [])
                for index, status in enumerate(statuses):
                    if status != "valid":
                        continue
                    fx = fx_values[index] if index < len(fx_values) else None
                    fy = fy_values[index] if index < len(fy_values) else None
                    if (
                        not isinstance(fx, (int, float))
                        or not math.isfinite(fx)
                        or fx <= 0
                        or not isinstance(fy, (int, float))
                        or not math.isfinite(fy)
                        or fy <= 0
                    ):
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: valid calibration[{index}] requires finite fx>0 and fy>0"
                        )
                    if schema_id == "camera_calibration/double_sphere@v1":
                        alpha_values = columns.get("alpha", [])
                        alpha = alpha_values[index] if index < len(alpha_values) else None
                        if (
                            not isinstance(alpha, (int, float))
                            or not math.isfinite(alpha)
                            or not (0.0 <= float(alpha) <= 1.0)
                        ):
                            report.errors.append(
                                f"stream {stream.get('stream_id')}/{schema_id}: valid double_sphere calibration[{index}] requires 0 <= alpha <= 1"
                            )
        if stream.get("modality") == "hand" and statuses is not None:
            numeric_fields = schema_spec.get("semantics", {}).get(
                "numeric_payload_fields", []
            )
            for row_index, status in enumerate(statuses):
                if status != "valid":
                    continue
                if "positions_ref" in numeric_evidence:
                    flags = numeric_evidence["positions_ref"]
                    if not flags["finite_nonempty"][row_index]:
                        report.errors.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: valid hand payload is malformed or non-finite"
                        )
                    elif flags["all_zero"][row_index]:
                        report.warnings.append(
                            f"stream {stream.get('stream_id')}/{schema_id}: valid hand observation {row_index} is all-zero and requires source-evidence review; numeric values alone do not prove fabrication"
                        )
                    continue
                flattened: list[float] = []
                malformed = False
                for field_name in numeric_fields:
                    values = columns.get(field_name)
                    if values is None or row_index >= len(values):
                        malformed = True
                        break
                    part = _flatten_finite(values[row_index])
                    if part is None or not part:
                        malformed = True
                        break
                    flattened.extend(part)
                if malformed:
                    report.errors.append(
                        f"stream {stream.get('stream_id')}/{schema_id}: valid hand payload is malformed or non-finite"
                    )
                elif schema_id not in {
                    "hand/mano@v1",
                    "hand/mano_flat_mean@v1",
                } and not any(
                    value != 0.0 for value in flattened
                ):
                    report.warnings.append(
                        f"stream {stream.get('stream_id')}/{schema_id}: valid hand observation {row_index} is all-zero and requires source-evidence review; numeric values alone do not prove fabrication"
                    )

    for stream_id, chunks in timestamp_chunks.items():
        timestamps = [
            value
            for _, chunk in sorted(chunks, key=lambda item: item[0])
            for value in chunk
        ]
        if any(right < left for left, right in zip(timestamps, timestamps[1:])):
            report.errors.append(f"stream {stream_id}: canonical timestamps are not monotonic")
        if stream_id in (aligned_rgb or {}):
            rgb_id = aligned_rgb[stream_id]
            rgb_times = [
                value
                for extent in sorted(
                    (row for row in extents if row.get("stream_id") == rgb_id),
                    key=lambda row: row.get("logical_sample_start", 0),
                )
                for value in (extent.get("video_timestamp_ns") or [])
            ]
            if timestamps != rgb_times:
                report.errors.append(f"stream {stream_id}: timestamps are not exactly equal to referenced RGB")
    _validate_calibration_coverage(streams, extents, calibration_chunks, report)
    _validate_depth_calibration(streams, depth_observations, calibration_geometry, report)
    for file_id, parquet_file in cache.items():
        unclaimed = sorted(set(range(parquet_file.num_row_groups)) - claimed[file_id])
        if unclaimed:
            report.errors.append(
                f"file {file_id}: Parquet row groups have no Extent owner: {', '.join(map(str, unclaimed))}"
            )


def _validate_depth_calibration(
    streams: dict[Any, dict[str, Any]],
    observations: dict[Any, list[tuple[int, int | None, int | None]]],
    calibration_geometry: dict[Any, list[tuple[int, list[tuple[int, str, Any, Any]]]]],
    report: ValidationReport,
) -> None:
    """Bind every depth sample to effective calibration without RGB time alignment."""
    keys = ("trajectory_index", "camera_frame_id", "pixel_domain_id")
    calibrations: dict[tuple[Any, ...], list[list[tuple[int, str, Any, Any]]]] = defaultdict(list)
    unvalidated = set()
    for sid, stream in streams.items():
        if stream.get("modality") != "camera_calibration" or not stream.get("sample_count"):
            continue
        binding = tuple(stream.get(k) for k in keys)
        if stream.get("_wmdata_unsupported_schema"):
            unvalidated.add(binding)
            continue
        rows = [row for _, chunk in sorted(calibration_geometry.get(sid, []), key=lambda c: c[0]) for row in chunk]
        if rows and all(isinstance(r[0], int) and r[0] >= 0 for r in rows):
            calibrations[binding].append(sorted(rows, key=lambda r: r[0]))
    for sid, frames in observations.items():
        binding = tuple(streams[sid].get(k) for k in keys)
        choices = [(rows, [r[0] for r in rows]) for rows in calibrations[binding]]
        for timestamp, width, height in frames:
            covered = False
            for rows, times in choices:
                index = bisect_right(times, timestamp) - 1
                if index >= 0:
                    _, status, cw, ch = rows[index]
                    if status == "valid" and (width is None or (width, height) == (cw, ch)):
                        covered = True
                        break
            if not covered and binding not in unvalidated:
                report.errors.append(
                    f"stream {sid}: depth timestamp_ns={timestamp} lacks valid effective-from camera_calibration with matching raster dimensions"
                )
                break


def _validate_calibration_coverage(
    streams: dict[Any, dict[str, Any]],
    extents: list[dict[str, Any]],
    calibration_chunks: dict[Any, list[tuple[int, list[tuple[int, str]]]]],
    report: ValidationReport,
) -> None:
    """Check effective-from coverage without selecting or merging source Streams."""
    calibrations = defaultdict(list)
    unvalidated_bindings = set()
    for stream_id, stream in streams.items():
        if stream.get("modality") != "camera_calibration" or not stream.get("sample_count"):
            continue
        binding = tuple(
            stream.get(key) for key in ("trajectory_index", "camera_frame_id", "pixel_domain_id")
        )
        if stream.get("_wmdata_unsupported_schema"):
            unvalidated_bindings.add(binding)
            continue
        observations = [
            observation
            for _, chunk in sorted(calibration_chunks.get(stream_id, []), key=lambda item: item[0])
            for observation in chunk
        ]
        times = [time for time, _ in observations]
        if not times or any(not isinstance(time, int) or time < 0 for time in times):
            continue
        if any(right < left for left, right in zip(times, times[1:])):
            continue  # The per-Stream timestamp check already reports this error.
        calibrations[binding].append((times, [status for _, status in observations]))

    for extent in extents:
        stream = streams.get(extent.get("stream_id"), {})
        if stream.get("modality") != "rgb":
            continue
        binding = tuple(
            stream.get(key) for key in ("trajectory_index", "camera_frame_id", "pixel_domain_id")
        )
        for timestamp in extent.get("video_timestamp_ns") or []:
            if not isinstance(timestamp, int):
                continue  # Invalid RGB timestamps are reported by the Extent validator.
            covered = any(
                (index := bisect_right(times, timestamp) - 1) >= 0 and statuses[index] == "valid"
                for times, statuses in calibrations[binding]
            )
            if not covered and binding not in unvalidated_bindings:
                report.errors.append(
                    f"stream {stream.get('stream_id')}: RGB timestamp_ns={timestamp} "
                    "lacks valid effective-from camera_calibration"
                )
                break


def _parse_fraction(value: Any) -> Fraction | None:
    if not isinstance(value, str) or "/" not in value:
        return None
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def _ffprobe_video(
    ffprobe: str,
    object_path: Path,
    file_id: Any,
    report: ValidationReport,
    timeout: float,
) -> dict[str, Any] | None:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_streams",
        "-show_frames",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,time_base:frame=pts,best_effort_timestamp,key_frame,pict_type",
        "-of",
        "json",
        str(object_path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        report.errors.append(f"file {file_id}: ffprobe failed: {exc}")
        return None
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()
        report.errors.append(
            f"file {file_id}: invalid/unprobeable video"
            + (f": {detail[-1]}" if detail else "")
        )
        return None
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        report.errors.append(f"file {file_id}: ffprobe returned invalid JSON: {exc}")
        return None


def _validate_deep_video(
    root: Path,
    files: dict[Any, dict[str, Any]],
    extents: list[dict[str, Any]],
    report: ValidationReport,
    ffprobe_timeout_seconds: float,
    ffprobe_executable: str = "ffprobe",
    video_probe: Callable[[Path], dict[str, Any]] | None = None,
) -> None:
    video_files = {
        file_id: row
        for file_id, row in files.items()
        if row.get("storage_type") == "video"
    }
    if not video_files:
        return
    if video_probe is None:
        ffprobe = shutil.which(ffprobe_executable)
        if ffprobe is None:
            report.errors.append(
                "deep RGB video conformance requires ffprobe; video checks were not executed"
            )
            return
    extents_by_file: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for extent in extents:
        if extent.get("file_id") in video_files:
            extents_by_file[extent.get("file_id")].append(extent)
    for file_id, file_row in video_files.items():
        relative = _safe_relative_path(file_row.get("relative_path"))
        if relative is None:
            continue
        object_path = root / relative
        if video_probe is None:
            probe = _ffprobe_video(ffprobe, object_path, file_id, report, ffprobe_timeout_seconds)
            if probe is None:
                continue
        else:
            try:
                probe = video_probe(object_path)
            except (OSError, ValueError) as exc:
                report.errors.append(f"file {file_id}: video probe failed: {exc}")
                continue
        streams = probe.get("streams")
        frames = probe.get("frames")
        if not isinstance(streams, list) or len(streams) != 1 or not isinstance(frames, list):
            report.errors.append(f"file {file_id}: expected exactly one decodable video stream")
            continue
        stream_info = streams[0]
        expected = {
            "codec_name": file_row.get("video_codec"),
            "width": file_row.get("video_width"),
            "height": file_row.get("video_height"),
            "pix_fmt": file_row.get("video_pixel_format"),
        }
        for field_name, wanted in expected.items():
            if stream_info.get(field_name) != wanted:
                report.errors.append(
                    f"file {file_id}: video {field_name}={stream_info.get(field_name)!r} does not match files.parquet {wanted!r}"
                )
        observed_time_base = _parse_fraction(stream_info.get("time_base"))
        declared_time_base = Fraction(
            int(file_row.get("video_time_base_num", 0)),
            int(file_row.get("video_time_base_den", 1)),
        )
        if observed_time_base != declared_time_base:
            report.errors.append(
                f"file {file_id}: video time_base={stream_info.get('time_base')!r} does not match files.parquet {declared_time_base}"
            )
        frames_by_pts: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for frame in frames:
            value = frame.get("pts", frame.get("best_effort_timestamp"))
            try:
                frames_by_pts[int(value)].append(frame)
            except (TypeError, ValueError):
                continue
        for extent in extents_by_file.get(file_id, []):
            start_pts = extent.get("video_pts_start")
            candidates = frames_by_pts.get(start_pts, [])
            if not candidates:
                report.errors.append(
                    f"file {file_id}: video_pts_start {start_pts!r} does not locate a decoded frame"
                )
                continue
            if not any(frame.get("key_frame") == 1 for frame in candidates):
                report.errors.append(
                    f"file {file_id}: video Extent at PTS {start_pts} does not start on a random-access keyframe"
                )
            for frame_pts in extent.get("video_frame_pts", []):
                if len(frames_by_pts.get(frame_pts, [])) != 1:
                    report.errors.append(
                        f"file {file_id}: video_frame_pts {frame_pts!r} does not locate exactly one decoded frame"
                    )


def _validate_result_sources(
    dataset: dict[str, Any],
    streams: dict[Any, dict[str, Any]],
    provenance: dict[Any, dict[str, Any]],
    report: ValidationReport,
) -> dict[Any, Any]:
    """Check local references and the actual inputs of our generated results."""
    namespace = f"wmdata:{dataset.get('dataset_id')}:{dataset.get('dataset_version')}"
    aligned_rgb = {}
    for stream_id, stream in streams.items():
        prov = provenance.get(stream.get("provenance_id"), {})
        refs = prov.get("source_refs") or []
        local = []
        for ref in refs if isinstance(refs, list) else []:
            if not isinstance(ref, dict) or ref.get("kind") != "wmdata_stream" or ref.get("namespace") != namespace:
                continue
            target = streams.get(ref.get("object_id"))
            if target is None:
                report.errors.append(f"stream {stream_id}: source_refs contains unknown Dataset Stream {ref.get('object_id')!r}")
            elif target.get("stream_id") == stream_id or target.get("trajectory_index") != stream.get("trajectory_index"):
                report.errors.append(f"stream {stream_id}: source reference must be another Stream in the same trajectory")
            else:
                local.append(target)
        is_blur = stream.get("schema_id") in {"quality/motion_blur@v1", "quality/motion_blur@v2"}
        is_rgb_exception = stream.get("schema_id") == "quality/rgb_exception@v1"
        wrist_methods = {
            "evophys/wilor_temporal_wrist_pose@v1",
            "evophys/fastgarland_wilor_temporal_wrist_pose@v1",
        }
        landmark_methods = {
            "hand/wilor_temporal@v1",
            "evophys/wilor_temporal_landmarks21@v1",
            "hand/fast-garland@v1",
            "evophys/fastgarland_wilor_temporal_landmarks21@v1",
        }
        is_hand = prov.get("method_id") in (landmark_methods | wrist_methods)
        if not (is_blur or is_rgb_exception or is_hand):
            continue
        referenced = local
        expected_hand_schema = (
            "hand/wrist_pose@v1"
            if prov.get("method_id") in wrist_methods
            else "hand/landmarks21@v1"
        )
        if is_hand and (
            stream.get("schema_id") != expected_hand_schema
            or prov.get("origin") != "derived"
        ):
            report.errors.append(
                f"stream {stream_id}: derived temporal hand stream requires a supported hand schema and derived provenance"
            )
        if (is_blur or is_rgb_exception) and prov.get("origin") != "derived":
            result_name = "motion blur" if is_blur else "RGB exception"
            report.errors.append(f"stream {stream_id}: {result_name} detector results require derived provenance")
        if not _is_present(prov.get("config_digest")):
            report.errors.append(f"stream {stream_id}: generated result requires config_digest")
        rgb = [row for row in referenced if row.get("modality") == "rgb"]
        if len(rgb) != 1:
            report.errors.append(f"stream {stream_id}: result must reference exactly one RGB Stream")
            continue
        rgb = rgb[0]
        if any(stream.get(name) != rgb.get(name) for name in ("sample_count", "timestamp_origin")):
            report.errors.append(f"stream {stream_id}: result sample count/timestamp_origin differs from RGB")
        if (is_blur or is_rgb_exception) and any(
            stream.get(name) != rgb.get(name)
            for name in ("camera_frame_id", "pixel_domain_id")
        ):
            report.errors.append(f"stream {stream_id}: result camera/pixel binding differs from RGB")
        if is_hand:
            for modality in ("camera_pose", "camera_calibration"):
                matches = [row for row in referenced if row.get("modality") == modality]
                if len(matches) != 1 or matches[0].get("camera_frame_id") != rgb.get("camera_frame_id") or (
                    modality == "camera_calibration" and matches[0].get("pixel_domain_id") != rgb.get("pixel_domain_id")
                ):
                    report.errors.append(f"stream {stream_id}: derived temporal hand stream requires one matching {modality} input")
        aligned_rgb[stream_id] = rgb["stream_id"]
    return aligned_rgb


def validate_dataset(
    root: str | Path,
    *,
    deep: bool = False,
    ffprobe_timeout_seconds: float = DEFAULT_FFPROBE_TIMEOUT_SECONDS,
    ffprobe_executable: str = "ffprobe",
    video_probe: Callable[[Path], dict[str, Any]] | None = None,
    numeric_payload_checker: Callable[[str, pa.Table], dict[str, Any] | None] | None = None,
) -> ValidationReport:
    """Validate one published WMData root without modifying it.

    An explicit video_probe supplies ffprobe-compatible streams/frames;
    the same video metadata, PTS and keyframe checks still apply.
    An explicit numeric checker may supply per-row payload evidence from Arrow;
    unsupported schemas/layouts return None and keep the ordinary CPU checks.
    """

    ffprobe_timeout_seconds = _validate_ffprobe_timeout_seconds(
        ffprobe_timeout_seconds
    )
    root_path = Path(root).expanduser().resolve()
    report = ValidationReport(
        root=str(root_path),
        level="core+storage+object" if deep else "core+storage-metadata",
    )
    _check_layout(root_path, report)
    if not root_path.is_dir():
        return report

    dataset = _load_json(root_path / "dataset.json", report)
    if dataset is not None:
        _check_dataset_json(dataset, report)

    profile_id = dataset.get("storage_profile") if dataset is not None else None
    try:
        storage_spec = storage_contract(profile_id)["tables"]
    except ValueError:
        return report
    metadata_spec = metadata_contracts()["tables"]
    tables = {
        "trajectories": _load_table(
            root_path / metadata_spec["trajectories"]["path"], report
        ),
        "streams": _load_table(root_path / metadata_spec["streams"]["path"], report),
        "provenance": _load_table(
            root_path / metadata_spec["provenance"]["path"], report
        ),
        "files": _load_table(root_path / storage_spec["files"]["path"], report),
        "extents": _load_table(root_path / storage_spec["extents"]["path"], report),
    }
    if dataset is None or any(table is None for table in tables.values()):
        return report

    extension_schemas = _load_extension_schemas(root_path, report)
    registry = {**registered_schemas()["schemas"], **extension_schemas}
    trajectory_rows, trajectories = _validate_trajectories(
        tables["trajectories"], report
    )
    provenance_rows, provenance = _validate_provenance(tables["provenance"], report)
    stream_rows, streams = _validate_streams(
        tables["streams"], trajectories, provenance, registry, report
    )
    file_rows, files = _validate_files(root_path, tables["files"], deep, report, profile_id)
    extent_rows = _validate_extents(tables["extents"], streams, files, registry, report, profile_id)
    aligned_rgb = _validate_result_sources(dataset, streams, provenance, report)
    caption_targets = validate_caption_bindings(dataset, streams, provenance, report.errors)
    declared_data = {row.get("relative_path") for row in file_rows}
    for path in (root_path / "data").rglob("*"):
        if path.is_file() and path.relative_to(root_path).as_posix() not in declared_data:
            report.errors.append(f"data object absent from files.parquet: {path.relative_to(root_path)}")
    if deep:
        numeric_options = ({"numeric_payload_checker": numeric_payload_checker}
                           if numeric_payload_checker is not None else {})
        _validate_deep_parquet(
            root_path, streams, files, extent_rows, registry, report, aligned_rgb,
            profile_id=profile_id,
            **numeric_options,
        )
        validate_caption_payloads(root_path, streams, files, extent_rows, caption_targets, report.errors)
        probe_options = {"video_probe": video_probe} if video_probe is not None else {}
        _validate_deep_video(
            root_path,
            files,
            extent_rows,
            report,
            ffprobe_timeout_seconds,
            ffprobe_executable,
            **probe_options,
        )

    report.stats.update(
        {
            "trajectory_count": len(trajectory_rows),
            "stream_count": len(stream_rows),
            "provenance_count": len(provenance_rows),
            "file_count": len(file_rows),
            "extent_count": len(extent_rows),
            "video_file_count": sum(
                row.get("storage_type") == "video" for row in file_rows
            ),
        }
    )
    return report
