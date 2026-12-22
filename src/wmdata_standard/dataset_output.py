"""Assemble a new immutable Dataset version without changing input payloads.

Producers write new payloads into their own staging directory, then call this
helper. Validation and atomic publication remain the caller's responsibility.
No model execution, historical migration, or implicit Stream replacement occurs.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

TABLES = ("trajectories", "streams", "provenance", "files", "extents")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _path(root: Path, relative: str) -> Path:
    value = Path(relative)
    _require(bool(value.parts) and not value.is_absolute() and ".." not in value.parts,
             f"unsafe payload path: {relative!r}")
    _require(value.parts[0] in {"data", "extensions"}, f"invalid payload root: {relative}")
    result = root / value
    _require(result.resolve().is_relative_to(root), f"payload escapes Dataset: {relative}")
    return result


def _link_or_copy(source: Path, target: Path, *, verify_existing: bool = True) -> None:
    source = source.resolve(strict=True)
    _require(not target.is_symlink(), f"output cannot be a symlink: {target}")
    if target.exists():
        # Resume must never overwrite an unrelated existing object.
        _require(source.samefile(target) or (
            verify_existing and source.stat().st_size == target.stat().st_size
            and _checksum(source) == _checksum(target)
        ), f"conflicting existing payload: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP}:
            raise
        # Exclusive creation, including on cross-filesystem copies.
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _order_nested_like(value: Any, data_type: pa.DataType) -> Any:
    """Preserve values while matching existing nested struct field order."""
    if value is None:
        return None
    if pa.types.is_struct(data_type) and isinstance(value, dict):
        ordered = {
            field.name: _order_nested_like(value[field.name], field.type)
            for field in data_type
            if field.name in value
        }
        ordered.update((name, item) for name, item in value.items() if name not in ordered)
        return ordered
    if (
        pa.types.is_list(data_type)
        or pa.types.is_large_list(data_type)
        or pa.types.is_fixed_size_list(data_type)
    ) and isinstance(value, list):
        return [_order_nested_like(item, data_type.value_type) for item in value]
    return value


def _align_nested_type_order(reference: pa.DataType, inferred: pa.DataType) -> pa.DataType:
    """Return the inferred type with nested struct fields ordered like reference."""
    if pa.types.is_struct(reference) and pa.types.is_struct(inferred):
        inferred_fields = {field.name: field for field in inferred}
        ordered = []
        for reference_field in reference:
            field = inferred_fields.get(reference_field.name)
            if field is not None:
                ordered.append(pa.field(
                    field.name,
                    _align_nested_type_order(reference_field.type, field.type),
                    nullable=field.nullable,
                    metadata=field.metadata,
                ))
        ordered.extend(field for field in inferred if field.name not in {item.name for item in ordered})
        return pa.struct(ordered)
    reference_is_list = (
        pa.types.is_list(reference)
        or pa.types.is_large_list(reference)
        or pa.types.is_fixed_size_list(reference)
    )
    inferred_is_list = (
        pa.types.is_list(inferred)
        or pa.types.is_large_list(inferred)
        or pa.types.is_fixed_size_list(inferred)
    )
    if reference_is_list and inferred_is_list:
        value_type = _align_nested_type_order(reference.value_type, inferred.value_type)
        value_field = pa.field(
            inferred.value_field.name,
            value_type,
            nullable=inferred.value_field.nullable,
            metadata=inferred.value_field.metadata,
        )
        if pa.types.is_large_list(inferred):
            return pa.large_list(value_field)
        if pa.types.is_fixed_size_list(inferred):
            return pa.list_(value_field, inferred.list_size)
        return pa.list_(value_field)
    return inferred


def _append(table: pa.Table, rows: list[dict[str, Any]]) -> pa.Table:
    if not rows:
        return table
    # Arrow considers both top-level and nested struct field order part of the
    # schema. Reorder dictionaries by the existing schema before inference,
    # while retaining permissive type promotion for previously-null columns.
    normalized = []
    for row in rows:
        ordered = {
            field.name: _order_nested_like(row[field.name], field.type)
            for field in table.schema
            if field.name in row
        }
        ordered.update((name, value) for name, value in row.items() if name not in ordered)
        normalized.append(ordered)
    extra = pa.Table.from_pylist(normalized)
    # PyArrow 19 alphabetizes nested dictionary keys during inference, so
    # dictionary insertion order alone is insufficient. Rebuild only columns
    # whose nested inferred type needs reordering; leave unrelated inferred
    # types intact so permissive null/type promotion keeps working.
    for index, field in enumerate(extra.schema):
        reference_index = table.schema.get_field_index(field.name)
        if reference_index < 0:
            continue
        aligned_type = _align_nested_type_order(table.schema.field(reference_index).type, field.type)
        if aligned_type != field.type:
            column = pa.array(extra.column(index).to_pylist(), type=aligned_type)
            extra = extra.set_column(index, pa.field(
                field.name,
                aligned_type,
                nullable=field.nullable,
                metadata=field.metadata,
            ), column)
    return pa.concat_tables([table, extra], promote_options="permissive")


def write_dataset_version(
    base_root: str | Path,
    output_root: str | Path,
    dataset_version: str,
    *,
    streams: list[dict[str, Any]],
    provenance: list[dict[str, Any]],
    files: list[dict[str, Any]],
    extents: list[dict[str, Any]],
) -> Path:
    """Append result Streams to a new version; inputs and old releases stay intact.

    Existing metadata/payloads in the output are accepted only if identical,
    allowing the caller to retry an interrupted staging operation.
    """
    base, output = Path(base_root).resolve(), Path(output_root).resolve()
    _require(base != output and not base.is_relative_to(output) and not output.is_relative_to(base),
             "input and output Dataset trees must not overlap")
    if output.exists():
        _require(not any(path.is_symlink() for path in output.rglob("*")),
                 "output staging tree cannot contain symlinks")
    manifest = json.loads((base / "dataset.json").read_text())
    verify_existing = manifest.get("processing_policy", {}).get("compute_checksums", True)
    _require(isinstance(dataset_version, str) and bool(dataset_version.strip())
             and dataset_version != manifest["dataset_version"], "a new dataset_version is required")
    tables = {name: pq.read_table(base / "meta" / f"{name}.parquet") for name in TABLES}
    additions = {"streams": streams, "provenance": provenance, "files": files, "extents": extents}
    for name, key in (("streams", "stream_id"), ("provenance", "provenance_id"), ("files", "file_id")):
        old_ids = set(tables[name][key].to_pylist())
        new_ids = [row[key] for row in additions[name]]
        _require(len(new_ids) == len(set(new_ids)) and not old_ids.intersection(new_ids),
                 f"new {name} identity collides with input or another new row")
    base_streams = {row["stream_id"]: row for row in tables["streams"].to_pylist()}
    old_namespace = f"wmdata:{manifest['dataset_id']}:{manifest['dataset_version']}"
    new_namespace = f"wmdata:{manifest['dataset_id']}:{dataset_version}"
    new_provenance = []
    for row in provenance:
        _require(row.get("origin") == "derived", "new generated results must use origin=derived")
        refs = []
        for ref in row["source_refs"]:
            mapped = dict(ref)
            if ref.get("kind") == "wmdata_stream":
                _require(ref.get("namespace") == old_namespace and ref.get("object_id") in base_streams,
                         "new result must reference an actual input Dataset Stream")
                mapped["namespace"] = new_namespace
            refs.append(mapped)
        new_provenance.append({**row, "source_refs": refs})
    additions["provenance"] = new_provenance
    # Relocate only references to this exact unchanged input version. External
    # historical sources remain untouched, as do all method/code/config fields.
    old_provenance = []
    for row in tables["provenance"].to_pylist():
        refs = []
        for ref in row["source_refs"]:
            mapped = dict(ref)
            if ref.get("kind") == "wmdata_stream" and ref.get("namespace") == old_namespace:
                _require(ref.get("object_id") in base_streams, "input provenance contains a broken local Stream reference")
                mapped["namespace"] = new_namespace
            refs.append(mapped)
        old_provenance.append({**row, "source_refs": refs})
    tables["provenance"] = pa.Table.from_pylist(old_provenance, schema=tables["provenance"].schema)

    # Keep every input File and Stream. Only reorganize original hand paths.
    hand_ids = {row["stream_id"] for row in base_streams.values() if row["modality"] == "hand"}
    hand_files = {row["file_id"] for row in tables["extents"].to_pylist() if row["stream_id"] in hand_ids}
    base_files = tables["files"].to_pylist()
    transfers = []
    for row in base_files:
        original = row["relative_path"]
        relative = Path(original)
        if row["file_id"] in hand_files and not (
            relative.is_relative_to("data/hand/source")
            or relative.is_relative_to("data/hand/wilor")
            or relative.is_relative_to("data/hand/fast-garland")
        ):
            if relative.is_relative_to("data/hand"):
                suffix = relative.relative_to("data/hand")
            else:
                token = hashlib.sha256(str(row["file_id"]).encode()).hexdigest()[:16]
                suffix = Path(f"{token}-{relative.name}")
            row["relative_path"] = (Path("data/hand/source") / suffix).as_posix()
        transfers.append((_path(base, original), _path(output, row["relative_path"])))
    all_paths = [row["relative_path"] for row in base_files + files]
    _require(len(all_paths) == len(set(all_paths)), "input and result payload paths collide")
    for row in files:
        path = _path(output, row["relative_path"])
        _require(path.is_file() and not path.is_symlink(), f"new payload is missing or a symlink: {path}")
        _require(path.stat().st_size == row["byte_size"], f"new payload size mismatch: {path}")
    tables["files"] = pa.Table.from_pylist(base_files, schema=tables["files"].schema)
    merged = {name: _append(table, additions.get(name, [])) for name, table in tables.items()}

    # All conflicts and schema compatibility are checked before linking inputs.
    output.mkdir(parents=True, exist_ok=True)
    _require(not ({p.name for p in output.iterdir()} - {"dataset.json", "meta", "data", "extensions"}),
             "unexpected output top-level objects")
    for source, target in transfers:
        _link_or_copy(source, target, verify_existing=verify_existing)
    extension_root = base / "extensions"
    if extension_root.is_dir():
        payload_paths = {source for source, _ in transfers}
        for source in sorted(extension_root.rglob("*")):
            if source.is_file() and source not in payload_paths:
                relative = source.relative_to(base).as_posix()
                _link_or_copy(_path(base, relative), _path(output, relative),
                              verify_existing=verify_existing)
    (output / "meta").mkdir(exist_ok=True)
    _require(not (output / "meta").is_symlink(), "output meta cannot be a symlink")
    for name, table in merged.items():
        target = output / "meta" / f"{name}.parquet"
        _require(not target.is_symlink(), f"metadata cannot be a symlink: {target}")
        if target.exists():
            _require(pq.read_table(target).equals(table), f"conflicting existing metadata: {target}")
        else:
            with target.open("xb") as handle:
                pq.write_table(table, handle)
    value = {**manifest, "dataset_version": dataset_version}
    target = output / "dataset.json"
    _require(not target.is_symlink(), "output manifest cannot be a symlink")
    if target.exists():
        _require(json.loads(target.read_text()) == value, "conflicting output Dataset identity")
    else:
        with target.open("x") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
    return output
