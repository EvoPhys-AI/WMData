"""Bounded Arrow reader and value validation for depth/z_image@v1.

Depth remains in its camera optical frame; this reader does not resample, clip,
invent calibration, or transform values into the trajectory reference frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


DEPTH_SCHEMA_ID = "depth/z_image@v1"
DEPTH_ARROW_SCHEMA = pa.schema([
    ("timestamp_ns", pa.int64()),
    ("depth_m", pa.list_(pa.list_(pa.float32()))),
    ("valid_mask", pa.list_(pa.list_(pa.uint8()))),
    ("status", pa.string()),
    ("fail_reason", pa.string()),
])

DEPTH_U16_FORMAT = "parquet_depth_u16_mm_v1"
DEPTH_U16_ARROW_SCHEMA = pa.schema([
    ("timestamp_ns", pa.int64()),
    ("depth_mm", pa.list_(pa.list_(pa.uint16()))),
    ("valid_mask", pa.list_(pa.list_(pa.uint8()))),
    ("status", pa.string()), ("fail_reason", pa.string()),
])


def _physical_schema(format_version: str) -> pa.Schema:
    if format_version == "parquet_aligned_v1":
        return DEPTH_ARROW_SCHEMA
    if format_version == DEPTH_U16_FORMAT:
        return DEPTH_U16_ARROW_SCHEMA
    raise ValueError(f"unsupported depth format_version {format_version!r}")


def depth_physical_columns(columns: Sequence[str] | None, *,
                           format_version: str = "parquet_aligned_v1") -> list[str] | None:
    """Map logical projection; raster reads include validation dependencies."""
    _physical_schema(format_version)
    if columns is None:
        return None
    if "depth_mm" in columns:
        raise ValueError("depth_mm is physical-only; request logical depth_m")
    selected = list(columns)
    if format_version == DEPTH_U16_FORMAT and {"depth_m", "valid_mask"}.intersection(selected):
        selected = ["depth_mm" if c == "depth_m" else c for c in selected]
        selected += [c for c in DEPTH_U16_ARROW_SCHEMA.names if c not in selected]
    return selected


def _decode_codes(array: pa.Array) -> pa.Array:
    if pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
        cls = pa.LargeListArray if pa.types.is_large_list(array.type) else pa.ListArray
        start, end = array.offsets[0].as_py(), array.offsets[-1].as_py()
        offsets = pc.subtract(array.offsets, pa.scalar(start, array.offsets.type))
        return cls.from_arrays(offsets, _decode_codes(array.values.slice(start, end - start)),
                               mask=array.is_null())
    if pa.types.is_fixed_size_list(array.type):
        size = array.type.list_size
        values = array.values.slice(array.offset * size, len(array) * size)
        return pa.FixedSizeListArray.from_arrays(_decode_codes(values), size, mask=array.is_null())
    return pc.divide(pc.cast(array, pa.float32()), pa.scalar(1000, pa.float32()))


def decode_depth_table(table: pa.Table, *,
                       format_version: str = "parquet_aligned_v1") -> pa.Table:
    """Validate selected physical fields and decode millimetres to logical Z.

    Full schema validation belongs to check_depth_arrow_schema before projection.
    Raster projections must include dependencies from depth_physical_columns.
    Scalar-only projections never require or read raster columns.
    """
    expected = _physical_schema(format_version)
    if len(set(table.column_names)) != len(table.column_names):
        raise ValueError("depth payload has duplicate column names")
    for field in table.schema:
        if field.name not in expected.names:
            continue
        wanted = expected.field(field.name).type
        leaf = pa.uint16() if field.name == "depth_mm" else pa.uint8() if field.name == "valid_mask" else pa.float32() if field.name == "depth_m" else None
        if not (_raster_type(field.type, leaf) if leaf is not None else field.type == wanted):
            raise ValueError(f"depth payload {field.name} must be {wanted}")
    if format_version != DEPTH_U16_FORMAT:
        return table
    if "depth_m" in table.column_names:
        raise ValueError("compact physical depth must not contain depth_m")
    if {"depth_mm", "valid_mask"}.intersection(table.column_names):
        check_depth_arrow_schema(table.schema, format_version=format_version)
        for i in range(table.num_rows):
            depth, mask = table["depth_mm"][i], table["valid_mask"][i]
            timestamp, status, reason = (table[c][i].as_py() for c in ("timestamp_ns", "status", "fail_reason"))
            if timestamp is None or timestamp < 0:
                raise ValueError("depth timestamp_ns must be nonnegative")
            if status == "fail":
                if depth.is_valid or mask.is_valid or not isinstance(reason, str) or not reason.strip():
                    raise ValueError("failed depth frame requires null rasters and nonempty fail_reason")
                continue
            if status != "valid" or reason is not None:
                raise ValueError("depth status must be valid/fail and valid frames require null fail_reason")
            codes, width, height = _raster(depth)
            masks, mw, mh = _raster(mask)
            if (width, height) != (mw, mh):
                raise ValueError("depth and mask dimensions differ")
            if not pc.all(pc.or_(pc.and_(pc.equal(masks, 1), pc.greater(codes, 0)),
                                 pc.and_(pc.equal(masks, 0), pc.equal(codes, 0)))).as_py():
                raise ValueError("depth mask=1 requires positive code; mask=0 requires zero code")
    if "depth_mm" in table.column_names:
        index = table.schema.get_field_index("depth_mm")
        chunks = [_decode_codes(chunk) for chunk in table["depth_mm"].chunks]
        table = table.set_column(index, "depth_m", pa.chunked_array(chunks, type=pa.list_(pa.list_(pa.float32()))) if not chunks else pa.chunked_array(chunks))
    return table


@dataclass(frozen=True)
class DepthFrame:
    timestamp_ns: int
    depth_m: pa.Scalar
    valid_mask: pa.Scalar
    status: str
    fail_reason: str | None
    width: int | None
    height: int | None


def _raster_type(value: pa.DataType, leaf: pa.DataType) -> bool:
    for _ in range(2):
        if not (pa.types.is_list(value) or pa.types.is_large_list(value)
                or pa.types.is_fixed_size_list(value)):
            return False
        value = value.value_type
    return value == leaf


def check_depth_arrow_schema(schema: pa.Schema, *, format_version: str = "parquet_aligned_v1") -> None:
    if len(set(schema.names)) != len(schema.names):
        raise ValueError("depth payload has duplicate column names")
    expected = _physical_schema(format_version)
    if format_version == DEPTH_U16_FORMAT and "depth_m" in schema.names:
        raise ValueError("compact physical depth must not contain depth_m")
    for field in expected:
        if field.name not in schema.names:
            raise ValueError(f"depth payload missing {field.name}")
        actual = schema.field(field.name).type
        if field.name in {"depth_m", "depth_mm", "valid_mask"}:
            leaf = pa.float32() if field.name == "depth_m" else pa.uint16() if field.name == "depth_mm" else pa.uint8()
            matches = _raster_type(actual, leaf)
        else:
            matches = actual == field.type
        if not matches:
            raise ValueError(f"depth payload {field.name} must be {field.type}")


def _raster(scalar: pa.Scalar) -> tuple[pa.Array, int, int]:
    if not scalar.is_valid:
        raise ValueError("valid depth frame requires both raster payloads")
    rows = scalar.values
    if not len(rows) or rows.null_count:
        raise ValueError("depth raster must have nonempty nonnull rows")
    lengths = pc.list_value_length(rows)
    width = lengths[0].as_py()
    if not width or not pc.all(pc.equal(lengths, width)).as_py():
        raise ValueError("depth raster must be nonempty and rectangular")
    values = rows.flatten()
    if values.null_count:
        raise ValueError("depth raster must not contain null pixels")
    return values, width, len(rows)


def iter_depth_frames(
    source: str | Path | pq.ParquetFile,
    *,
    row_groups: Sequence[int] | None = None,
    format_version: str = "parquet_aligned_v1",
) -> Iterator[DepthFrame]:
    """Yield validated Arrow-backed frames, without materializing raster lists.

    Checks local order and fixed dimensions in the selected sequence. Dataset
    validation also checks cross-Extent order, shape, binding and calibration.
    """
    file = source if isinstance(source, pq.ParquetFile) else pq.ParquetFile(source)
    check_depth_arrow_schema(file.schema_arrow, format_version=format_version)
    previous = None
    dimensions = None
    for batch in file.iter_batches(batch_size=1, row_groups=row_groups,
                                   columns=_physical_schema(format_version).names):
        batch = decode_depth_table(pa.Table.from_batches([batch]), format_version=format_version)
        timestamp = batch.column("timestamp_ns")[0].as_py()
        status = batch.column("status")[0].as_py()
        reason = batch.column("fail_reason")[0].as_py()
        depth = batch.column("depth_m")[0]
        mask = batch.column("valid_mask")[0]
        if timestamp is None or timestamp < 0 or (previous is not None and timestamp < previous):
            raise ValueError("depth timestamp_ns must be nonnegative and nondecreasing")
        previous = timestamp
        if status == "fail":
            if depth.is_valid or mask.is_valid or not reason or not reason.strip():
                raise ValueError("failed depth frame requires null rasters and nonempty fail_reason")
            yield DepthFrame(timestamp, depth, mask, status, reason, None, None)
            continue
        if status != "valid" or reason is not None:
            raise ValueError("depth status must be valid/fail and valid frames require null fail_reason")
        values, width, height = _raster(depth)
        masks, mw, mh = _raster(mask)
        if (mw, mh) != (width, height):
            raise ValueError("depth and mask dimensions differ")
        if dimensions is not None and dimensions != (width, height):
            raise ValueError("depth dimensions must remain fixed per Stream")
        dimensions = (width, height)
        if not pc.all(pc.or_(pc.equal(masks, 0), pc.equal(masks, 1))).as_py():
            raise ValueError("depth valid_mask must contain only 0 or 1")
        valid = pc.equal(masks, 1)
        admissible = pc.if_else(valid,
            pc.and_(pc.is_finite(values), pc.greater(values, 0)), pc.equal(values, 0))
        if not pc.all(admissible).as_py():
            raise ValueError("depth mask=1 requires positive finite Z; mask=0 requires zero")
        yield DepthFrame(timestamp, depth, mask, status, reason, width, height)
