"""Validation for the registered, RGB-bound caption tables.

The immutable Registry value_schema entries define physical types and nullable
nested values. This module implements the interval and relational semantics
which cannot be expressed by an Arrow schema alone.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import registered_schemas

SEGMENT = "caption/segment@v1"
CONTEXT = "caption/context@v1"
KEY_EVENT = "caption/key_event@v1"
CAPTION_SCHEMAS = frozenset({SEGMENT, CONTEXT, KEY_EVENT})
_IDENTITY = {SEGMENT: "segment_id", CONTEXT: "context_id", KEY_EVENT: "event_id"}
_ROW_METADATA = {
    SEGMENT: {"timestamp_ns", "end_timestamp_ns", "segment_id", "status", "fail_reason"},
    CONTEXT: {"timestamp_ns", "end_timestamp_ns", "context_id", "scope_kind", "status", "fail_reason"},
}


def _contract(schema_id: str) -> dict[str, Any]:
    if schema_id not in CAPTION_SCHEMAS:
        raise ValueError(f"unsupported caption schema: {schema_id}")
    return registered_schemas()["schemas"][schema_id]


def _arrow_type(spec: dict[str, Any]) -> pa.DataType:
    kind = spec["kind"]
    if kind == "struct":
        return pa.struct([
            pa.field(name, _arrow_type(child), nullable=child["nullable"])
            for name, child in spec["fields"].items()
        ])
    if kind == "list":
        item = spec["item"]
        return pa.list_(pa.field("item", _arrow_type(item), nullable=item["nullable"]))
    return {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_()}[kind]


def caption_arrow_schema(schema_id: str) -> pa.Schema:
    """Resolve all flat columns, including typed optional lists, from Registry."""
    return pa.schema([
        pa.field(field["name"], _arrow_type(field["value_schema"]), nullable=field["value_schema"]["nullable"])
        for field in _contract(schema_id)["fields"]
    ])


def _type_matches(actual: pa.DataType, spec: dict[str, Any]) -> bool:
    kind = spec["kind"]
    if kind == "string":
        return pa.types.is_string(actual) or pa.types.is_large_string(actual)
    if kind == "list":
        return (
            (pa.types.is_list(actual) or pa.types.is_large_list(actual))
            and _type_matches(actual.value_type, spec["item"])
        )
    if kind == "struct":
        if not pa.types.is_struct(actual):
            return False
        names = [field.name for field in actual]
        return (
            len(names) == len(set(names))
            and set(names) == set(spec["fields"])
            and all(_type_matches(actual.field(name).type, child) for name, child in spec["fields"].items())
        )
    return actual == _arrow_type(spec)


def _check_value(spec: dict[str, Any], value: Any, path: str, errors: list[str]) -> None:
    if value is None:
        if not spec["nullable"]:
            errors.append(f"{path}: required value is null")
        return
    kind = spec["kind"]
    if kind == "struct":
        if not isinstance(value, dict):
            errors.append(f"{path}: expected struct")
            return
        if set(value) != set(spec["fields"]):
            errors.append(f"{path}: struct fields differ from the contract")
        for name, child in spec["fields"].items():
            _check_value(child, value.get(name), f"{path}.{name}", errors)
    elif kind == "list":
        if not isinstance(value, list):
            errors.append(f"{path}: expected list")
            return
        for index, item in enumerate(value):
            _check_value(spec["item"], item, f"{path}[{index}]", errors)
    elif kind == "string":
        if not isinstance(value, str):
            errors.append(f"{path}: expected string")
            return
        if spec.get("nonempty") and not value.strip():
            errors.append(f"{path}: expected nonempty string")
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{path}: invalid enum")
    elif kind == "int64":
        if type(value) is not int or not -(2**63) <= value < 2**63:
            errors.append(f"{path}: expected int64")
    elif kind == "float64":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"{path}: expected finite float64")
        elif not spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf):
            errors.append(f"{path}: outside allowed numeric range")
    elif kind == "bool" and type(value) is not bool:
        errors.append(f"{path}: expected boolean")


def _is_time(value: Any) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _interval(start: Any, end: Any) -> bool:
    return _is_time(start) and _is_time(end) and start < end


def _context_times(value: Any, start: int, end: int, path: str, errors: list[str]) -> None:
    """All context timestamps are explicit trajectory-clock observations."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            _context_times(item, start, end, f"{path}[{index}]", errors)
    elif isinstance(value, dict):
        for key, item in value.items():
            if item is not None and key.endswith("_ns"):
                is_end = key == "end_timestamp_ns"
                if not _is_time(item) or not start <= item <= end or (not is_end and item == end):
                    errors.append(f"{path}.{key}: outside half-open context interval")
            elif isinstance(item, (dict, list)):
                _context_times(item, start, end, f"{path}.{key}", errors)


def _segment_semantics(row: dict[str, Any], path: str, errors: list[str]) -> None:
    start, end = row["timestamp_ns"], row["end_timestamp_ns"]
    kind = row.get("progress_scope_kind")
    scope_start, scope_end = row.get("progress_scope_timestamp_ns"), row.get("progress_scope_end_timestamp_ns")
    description = row.get("progress_scope_description")
    if row.get("progress") is not None and kind is None:
        errors.append(f"{path}: progress requires progress_scope_kind")
    if kind is None:
        if any(value is not None for value in (scope_start, scope_end, description)):
            errors.append(f"{path}: progress scope details require a kind")
    elif kind == "unknown":
        if scope_start is not None or scope_end is not None:
            errors.append(f"{path}: unknown progress scope must have null bounds")
    elif kind in {"task", "subsequence", "recording"}:
        if not _interval(scope_start, scope_end) or not scope_start <= start < end <= scope_end:
            errors.append(f"{path}: known progress scope must cover the segment")
        if not isinstance(description, str) or not description.strip():
            errors.append(f"{path}: known progress scope requires a goal description")
    for name in ("end_effectors", "target_objects"):
        for index, item in enumerate(row.get(name) or []):
            visibility = item.get("visibility")
            if visibility is None:
                continue
            time = visibility["first_visible_timestamp_ns"]
            basis = visibility["first_visible_time_basis"]
            if (time is None) != (basis is None):
                errors.append(f"{path}.{name}[{index}]: first visibility time and basis must be supplied together")
            if time is not None and not (_is_time(time) and start <= time < end):
                errors.append(f"{path}.{name}[{index}]: first visibility outside segment")


def _context_semantics(row: dict[str, Any], path: str, errors: list[str]) -> None:
    start, end = row["timestamp_ns"], row["end_timestamp_ns"]
    semantic = {name: value for name, value in row.items() if name not in _ROW_METADATA[CONTEXT]}
    _context_times(semantic, start, end, path, errors)
    completion = {name: value for name, value in row.items() if name.startswith("completion_")}
    if any(value is not None for value in completion.values()) and row["completion_outcome"] is None:
        errors.append(f"{path}: completion details require completion_outcome")
    task_ids: set[str] = set()
    for task in row.get("tasks") or []:
        if task["task_id"] in task_ids:
            errors.append(f"{path}: duplicate task_id within context")
        task_ids.add(task["task_id"])
        a, b, completed = task["timestamp_ns"], task["end_timestamp_ns"], task["completed_at_ns"]
        if not _interval(a, b):
            errors.append(f"{path}: invalid task interval")
        elif completed is not None and not a <= completed < b:
            errors.append(f"{path}: task completion outside its half-open task interval")
    for issue in row.get("issues") or []:
        a, b = issue["timestamp_ns"], issue["end_timestamp_ns"]
        if b is not None and not _interval(a, b):
            errors.append(f"{path}: issue end requires an increasing interval")
    for recovery in row.get("recoveries") or []:
        a, b = recovery["failure_timestamp_ns"], recovery["recovered_at_ns"]
        if a is not None and b is not None and b < a:
            errors.append(f"{path}: recovery precedes failure")
        if recovery["recovered"] is False and b is not None:
            errors.append(f"{path}: unrecovered failure cannot have a recovery time")
    goal, undone = row["completion_goal_reached_at_ns"], row["completion_undone_at_ns"]
    if goal is not None and undone is not None and undone < goal:
        errors.append(f"{path}: undo precedes goal attainment")


def validate_caption_rows(schema_id: str, rows: list[dict[str, Any]]) -> list[str]:
    """Check a complete logical Stream, including identities across row groups."""
    contract = _contract(schema_id)
    fields = {field["name"]: field for field in contract["fields"]}
    errors: list[str] = []
    seen: set[str] = set()
    previous: int | None = None
    for index, row in enumerate(rows):
        path = f"{schema_id}[{index}]"
        count = len(errors)
        if not isinstance(row, dict):
            errors.append(f"{path}: expected row object")
            continue
        if set(row) != set(fields):
            errors.append(f"{path}: payload columns must exactly match the contract")
        for name, field in fields.items():
            _check_value(field["value_schema"], row.get(name), f"{path}.{name}", errors)
        if len(errors) != count:
            continue
        identity = row[_IDENTITY[schema_id]]
        if identity in seen:
            errors.append(f"{path}: duplicate {_IDENTITY[schema_id]}")
        seen.add(identity)
        start = row["timestamp_ns"]
        if not _is_time(start):
            errors.append(f"{path}: invalid trajectory timestamp")
            continue
        if previous is not None and start < previous:
            errors.append(f"{path}: timestamps must be nondecreasing")
        previous = start
        if schema_id == KEY_EVENT:
            continue
        end = row["end_timestamp_ns"]
        if not _interval(start, end):
            errors.append(f"{path}: interval must satisfy 0 <= start < end")
            continue
        semantics = set(fields) - _ROW_METADATA[schema_id]
        if row["status"] == "fail":
            if not isinstance(row["fail_reason"], str) or not row["fail_reason"].strip():
                errors.append(f"{path}: failed row requires fail_reason")
            if any(row[name] is not None for name in semantics):
                errors.append(f"{path}: failed row must have null semantic columns")
            continue
        if row["fail_reason"] is not None:
            errors.append(f"{path}: valid row must have null fail_reason")
        for name, field in fields.items():
            if field.get("required_when_status") == "valid" and row[name] is None:
                errors.append(f"{path}: valid row requires {name}")
        if schema_id == SEGMENT:
            _segment_semantics(row, path, errors)
        else:
            _context_semantics(row, path, errors)
    return errors


def validate_caption_bindings(
    dataset: dict[str, Any],
    streams: dict[Any, dict[str, Any]],
    provenance: dict[Any, dict[str, Any]],
    errors: list[str],
) -> dict[str, str]:
    """Resolve exactly one target RGB, without imposing frame-wise alignment."""
    namespace = f"wmdata:{dataset.get('dataset_id')}:{dataset.get('dataset_version')}"
    targets: dict[str, str] = {}
    for stream_id, stream in streams.items():
        if stream.get("schema_id") not in CAPTION_SCHEMAS:
            continue
        path = f"stream {stream_id}: caption"
        prov = provenance.get(stream.get("provenance_id"), {})
        if prov.get("origin") not in {"derived", "exact_conversion"}:
            errors.append(f"{path} requires derived or exact_conversion provenance")
        if any(not isinstance(prov.get(key), str) or not prov[key].strip() for key in ("method_id", "code_version", "config_digest")):
            errors.append(f"{path} requires method_id, code_version and config_digest")
        refs = prov.get("source_refs") or []
        rgb_ids = [
            ref.get("object_id") for ref in refs if isinstance(ref, dict)
            and ref.get("kind") == "wmdata_stream" and ref.get("namespace") == namespace
            and streams.get(ref.get("object_id"), {}).get("modality") == "rgb"
        ]
        if len(rgb_ids) != 1:
            errors.append(f"{path} must reference exactly one local RGB Stream")
            continue
        rgb = streams[rgb_ids[0]]
        if any(stream.get(key) != rgb.get(key) for key in ("trajectory_index", "timestamp_origin", "camera_frame_id", "pixel_domain_id")):
            errors.append(f"{path} target RGB trajectory, clock or camera/pixel binding differs")
            continue
        targets[stream_id] = rgb_ids[0]
    return targets


def validate_caption_links(
    rows_by_stream: dict[str, list[dict[str, Any]]],
    streams: dict[str, dict[str, Any]],
    targets: dict[str, str],
) -> list[str]:
    """Check event foreign keys across all logical caption Streams."""
    errors: list[str] = []
    contexts: dict[tuple[str, str], dict[str, Any]] = {}
    for sid, rows in rows_by_stream.items():
        if streams[sid]["schema_id"] == CONTEXT:
            for row in rows:
                contexts[sid, row["context_id"]] = row
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for sid, rows in rows_by_stream.items():
        if streams[sid]["schema_id"] != KEY_EVENT:
            continue
        for row in rows:
            key = (row["context_stream_id"], row["context_id"])
            context = contexts.get(key)
            if context is None:
                errors.append(f"stream {sid}: event has an unknown context foreign key {key!r}")
                continue
            counts[key] += 1
            if targets.get(sid) is None or targets.get(sid) != targets.get(key[0]):
                errors.append(f"stream {sid}: event and context must reference the same target RGB")
            if context["status"] != "valid" or not context["timestamp_ns"] <= row["timestamp_ns"] < context["end_timestamp_ns"]:
                errors.append(f"stream {sid}: event timestamp must be inside a valid half-open context")
            if context["key_events_status"] != "provided":
                errors.append(f"stream {sid}: event contradicts context key_events_status")
    for key, context in contexts.items():
        if context["status"] == "valid" and (context["key_events_status"] == "provided") != (counts[key] > 0):
            errors.append(f"context {key!r}: key_events_status disagrees with independent event rows")
    return errors


def validate_caption_payloads(
    root: Path,
    streams: dict[Any, dict[str, Any]],
    files: dict[Any, dict[str, Any]],
    extents: list[dict[str, Any]],
    targets: dict[str, str],
    errors: list[str],
) -> None:
    """Load only caption extents; validate typed rows and Dataset-local links."""
    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for extent in extents:
        by_stream[extent.get("stream_id")].append(extent)
    rows_by_stream: dict[str, list[dict[str, Any]]] = {}
    for sid, stream in streams.items():
        schema_id = stream.get("schema_id")
        if schema_id not in CAPTION_SCHEMAS:
            continue
        spec = _contract(schema_id)
        fields = {field["name"]: field["value_schema"] for field in spec["fields"]}
        rows: list[dict[str, Any]] = []
        structurally_valid = True
        for extent in sorted(by_stream.get(sid, []), key=lambda e: e.get("logical_sample_start", 0)):
            file = files.get(extent.get("file_id"), {})
            try:
                path = (root / file["relative_path"]).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError("caption path escapes Dataset")
                table = pq.ParquetFile(path).read_row_group(extent["row_group_id"])
            except (OSError, KeyError, TypeError, ValueError, pa.ArrowException) as exc:
                errors.append(f"stream {sid}: cannot read caption extent: {exc}")
                structurally_valid = False
                continue
            if len(table.column_names) != len(set(table.column_names)) or set(table.column_names) != set(fields):
                errors.append(f"stream {sid}: caption columns must exactly match the contract")
                structurally_valid = False
                continue
            if any(not _type_matches(table.schema.field(name).type, value) for name, value in fields.items()):
                errors.append(f"stream {sid}: caption Arrow types differ from the contract")
                structurally_valid = False
                continue
            rows.extend(table.to_pylist())
        if not structurally_valid:
            continue
        row_errors = validate_caption_rows(schema_id, rows)
        errors.extend(f"stream {sid}: {message}" for message in row_errors)
        if row_errors:
            continue
        rows_by_stream[sid] = rows
        rgb_times = [
            time for extent in by_stream.get(targets.get(sid), [])
            for time in (extent.get("video_timestamp_ns") or [])
            if _is_time(time)
        ]
        # Base Storage Profile RGB is an explicitly timestamped video Stream.
        if rows and not rgb_times:
            errors.append(f"stream {sid}: caption target has no RGB timestamp support")
        elif rows:
            first, last = min(rgb_times), max(rgb_times)
            for row in rows:
                start = row["timestamp_ns"]
                end = row.get("end_timestamp_ns", start)
                if not first <= start <= end <= last:
                    errors.append(f"stream {sid}: caption boundary lies outside target RGB timestamp support")
                if schema_id == SEGMENT and row["progress_scope_kind"] in {"task", "subsequence", "recording"}:
                    if not first <= row["progress_scope_timestamp_ns"] < row["progress_scope_end_timestamp_ns"] <= last:
                        errors.append(f"stream {sid}: progress scope lies outside target RGB timestamp support")
    errors.extend(validate_caption_links(rows_by_stream, streams, targets))
