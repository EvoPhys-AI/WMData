"""Validate a new Dataset containing preserved inputs and motion-blur Streams."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_standard import validate_dataset


SCHEMA_ID = "quality/motion_blur@v2"
MODALITY = "quality"
CONTENT_TYPE = "quality/motion_blur"
METHOD_ID = "evophys/motion_blur_pose_gated_visual@v2"
LABELS = ("true", "false", "unknown")
PAYLOAD_COLUMNS = ("timestamp_ns", "motion_blur")


@dataclass
class MotionBlurDatasetReport:
    base: str
    root: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "base": self.base,
            "root": self.root,
            "schema_id": SCHEMA_ID,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }


def _read_json(path: Path, report: MotionBlurDatasetReport) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"cannot read {path}: {exc}")
        return None
    if not isinstance(value, dict):
        report.errors.append(f"{path}: JSON root must be an object")
        return None
    return value


def _read_rows(path: Path, report: MotionBlurDatasetReport) -> list[dict[str, Any]]:
    try:
        return pq.read_table(path).to_pylist()
    except Exception as exc:
        report.errors.append(f"cannot read {path}: {exc}")
        return []


def _index(rows: list[dict[str, Any]], key: str) -> dict[Any, dict[str, Any]]:
    return {row.get(key): row for row in rows if row.get(key) is not None}


def _stream_payload(
    root: Path,
    stream: dict[str, Any],
    files: dict[Any, dict[str, Any]],
    extents: list[dict[str, Any]],
    content_type: str,
    report: MotionBlurDatasetReport,
    *,
    exact_columns: tuple[str, ...] | None = None,
) -> dict[str, list[Any]]:
    selected = []
    for extent in extents:
        if extent.get("stream_id") != stream.get("stream_id"):
            continue
        file_row = files.get(extent.get("file_id"))
        if file_row is not None and file_row.get("content_type") == content_type:
            selected.append((extent, file_row))
    selected.sort(key=lambda item: item[0].get("logical_sample_start", -1))
    result: dict[str, list[Any]] = {}
    expected_start = 0
    for extent, file_row in selected:
        start = extent.get("logical_sample_start")
        count = extent.get("logical_sample_count")
        if start != expected_start:
            report.errors.append(
                f"stream {stream.get('stream_id')}: {content_type} is not contiguous at {expected_start}"
            )
            return result
        relative = file_row.get("relative_path")
        row_group_id = extent.get("row_group_id")
        if not isinstance(relative, str) or not isinstance(row_group_id, int):
            report.errors.append(
                f"stream {stream.get('stream_id')}: invalid Parquet locator"
            )
            return result
        try:
            parquet_file = pq.ParquetFile(root / relative)
            schema = parquet_file.schema_arrow
            if exact_columns is not None and tuple(schema.names) != exact_columns:
                report.errors.append(
                    f"stream {stream.get('stream_id')}: payload columns must be exactly {list(exact_columns)}"
                )
            table = parquet_file.read_row_group(row_group_id)
        except Exception as exc:
            report.errors.append(
                f"stream {stream.get('stream_id')}: cannot read {relative}/row_group {row_group_id}: {exc}"
            )
            return result
        if table.num_rows != count:
            report.errors.append(
                f"stream {stream.get('stream_id')}: row-group count {table.num_rows} != extent count {count}"
            )
        for name in table.column_names:
            result.setdefault(name, []).extend(table[name].to_pylist())
        expected_start += int(count) if isinstance(count, int) else 0
    if not selected:
        report.errors.append(
            f"stream {stream.get('stream_id')}: missing {content_type} payload"
        )
    return result


def validate_motion_blur_dataset(
    base: str | Path,
    candidate: str | Path,
    *,
    require_all_rgb: bool = True,
) -> MotionBlurDatasetReport:
    """Validate newly added motion blur while preserving every input Stream."""

    base_path = Path(base).expanduser().resolve()
    root_path = Path(candidate).expanduser().resolve()
    report = MotionBlurDatasetReport(base=str(base_path), root=str(root_path))
    core = validate_dataset(root_path, deep=False)
    if not core.ok:
        report.errors.extend(f"Core: {error}" for error in core.errors)
        return report
    report.warnings.extend(core.warnings)

    source_manifest = _read_json(base_path / "dataset.json", report)
    manifest = _read_json(root_path / "dataset.json", report)
    if source_manifest is None or manifest is None:
        return report
    if (manifest.get("dataset_id") != source_manifest.get("dataset_id")
            or manifest.get("dataset_version") == source_manifest.get("dataset_version")):
        report.errors.append("candidate must preserve dataset_id and use a new dataset_version")

    base_streams_rows = _read_rows(base_path / "meta" / "streams.parquet", report)
    base_files_rows = _read_rows(base_path / "meta" / "files.parquet", report)
    base_extents_rows = _read_rows(base_path / "meta" / "extents.parquet", report)
    base_provenance_rows = _read_rows(base_path / "meta" / "provenance.parquet", report)
    base_trajectories_rows = _read_rows(base_path / "meta" / "trajectories.parquet", report)
    streams_rows = _read_rows(root_path / "meta" / "streams.parquet", report)
    provenance_rows = _read_rows(root_path / "meta" / "provenance.parquet", report)
    files_rows = _read_rows(root_path / "meta" / "files.parquet", report)
    extents_rows = _read_rows(root_path / "meta" / "extents.parquet", report)
    trajectories_rows = _read_rows(root_path / "meta" / "trajectories.parquet", report)
    if report.errors:
        return report
    provenance = _index(provenance_rows, "provenance_id")
    file_index = _index(files_rows, "file_id")
    base_file_index = _index(base_files_rows, "file_id")
    # Arrow can materialize omitted optional fields as null while joining tables.
    def normalized(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: normalized(item) for key, item in value.items() if item is not None}
        if isinstance(value, list):
            return [normalized(item) for item in value]
        return value

    def matches(source: dict[str, Any], copied: dict[str, Any], *, skip: str = "") -> bool:
        return all(normalized(source.get(k)) == normalized(copied.get(k))
                   for k in source.keys() | copied.keys() if k != skip)

    old_namespace = f"wmdata:{source_manifest['dataset_id']}:{source_manifest['dataset_version']}"
    namespace = f"wmdata:{manifest['dataset_id']}:{manifest['dataset_version']}"
    for name, source_rows, candidate_rows, key in (
        ("streams", base_streams_rows, streams_rows, "stream_id"),
        ("provenance", base_provenance_rows, provenance_rows, "provenance_id"),
        ("trajectories", base_trajectories_rows, trajectories_rows, "trajectory_index"),
    ):
        candidate_index = _index(candidate_rows, key)
        for row in source_rows:
            copied = candidate_index.get(row[key])
            if name == "provenance":
                row = {**row, "source_refs": [
                    {**ref, "namespace": namespace} if ref.get("kind") == "wmdata_stream"
                    and ref.get("namespace") == old_namespace else ref
                    for ref in (row.get("source_refs") or [])]}
            if copied is None or not matches(row, copied):
                report.errors.append(f"input {name} row {row[key]} is missing or changed")
    extent_index = {(row["stream_id"], row["logical_sample_start"]): row for row in extents_rows}
    for row in base_extents_rows:
        copied = extent_index.get((row["stream_id"], row["logical_sample_start"]))
        if copied is None or not matches(row, copied):
            report.errors.append(f"input Extent for {row['stream_id']} is missing or changed")
    for row in base_files_rows:
        copied = file_index.get(row["file_id"])
        if copied is None or not matches(row, copied, skip="relative_path"):
            report.errors.append(f"input File {row['file_id']} is missing or changed")
        elif (root_path / copied["relative_path"]).stat().st_size != row["byte_size"]:
            report.errors.append(f"input File {row['file_id']} byte_size changed")
    rgb_streams = [
        row for row in base_streams_rows if row.get("schema_id") == "rgb/frames@v1"
    ]
    base_stream_ids = {row["stream_id"] for row in base_streams_rows}
    quality_streams = [row for row in streams_rows if row.get("schema_id") == SCHEMA_ID
                       and row["stream_id"] not in base_stream_ids
                       and provenance.get(row.get("provenance_id"), {}).get("method_id") == METHOD_ID]
    if not quality_streams:
        report.errors.append(f"Dataset has no new {SCHEMA_ID} Stream")
        return report

    rgb_by_binding: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}
    for rgb in rgb_streams:
        key = (
            rgb.get("trajectory_index"),
            rgb.get("camera_frame_id"),
            rgb.get("pixel_domain_id"),
        )
        rgb_by_binding.setdefault(key, []).append(rgb)

    labels = Counter()
    quality_bindings: set[tuple[Any, Any, Any]] = set()
    for quality in quality_streams:
        stream_id = quality.get("stream_id")
        binding = (
            quality.get("trajectory_index"),
            quality.get("camera_frame_id"),
            quality.get("pixel_domain_id"),
        )
        if binding in quality_bindings:
            report.errors.append(f"stream {stream_id}: duplicate new motion-blur RGB binding")
        quality_bindings.add(binding)
        if quality.get("modality") != MODALITY:
            report.errors.append(f"stream {stream_id}: modality must be {MODALITY}")
        if quality.get("side") not in {None, ""}:
            report.errors.append(f"stream {stream_id}: side must be null")
        matches = rgb_by_binding.get(binding, [])
        if len(matches) != 1:
            report.errors.append(
                f"stream {stream_id}: binding must identify exactly one RGB Stream; found {len(matches)}"
            )
            continue
        rgb = matches[0]
        if quality.get("sample_count") != rgb.get("sample_count"):
            report.errors.append(
                f"stream {stream_id}: sample_count must equal bound RGB sample_count"
            )
        if quality.get("timestamp_origin") != rgb.get("timestamp_origin"):
            report.errors.append(
                f"stream {stream_id}: timestamp_origin must equal bound RGB timestamp_origin"
            )
        provenance_row = provenance.get(quality.get("provenance_id"))
        if provenance_row is None:
            report.errors.append(f"stream {stream_id}: missing provenance")
        else:
            if provenance_row.get("origin") != "derived":
                report.errors.append(f"stream {stream_id}: provenance origin must be derived")
            if provenance_row.get("method_id") != METHOD_ID:
                report.errors.append(f"stream {stream_id}: unexpected motion-blur method_id")
            for name in ("method_id", "code_version", "config_digest"):
                if not provenance_row.get(name):
                    report.errors.append(
                        f"stream {stream_id}: provenance {name} must be non-empty"
                    )
            if not any(
                isinstance(ref, dict)
                and ref.get("kind") == "wmdata_stream"
                and ref.get("namespace") == namespace
                and ref.get("object_id") == rgb.get("stream_id")
                for ref in (provenance_row.get("source_refs") or [])
            ):
                report.errors.append(
                    f"stream {stream_id}: provenance must reference its bound RGB in this Dataset version"
                )
            poses = [row for row in base_streams_rows
                     if row.get("schema_id") == "camera_pose/pose9@v1"
                     and row.get("trajectory_index") == rgb.get("trajectory_index")
                     and row.get("camera_frame_id") == rgb.get("camera_frame_id")]
            if len(poses) != 1 or not any(
                isinstance(ref, dict) and ref.get("kind") == "wmdata_stream"
                and ref.get("namespace") == namespace
                and ref.get("object_id") == poses[0].get("stream_id")
                for ref in (provenance_row.get("source_refs") or [])
            ):
                report.errors.append(f"stream {stream_id}: provenance must reference its unique same-camera pose")

        payload = _stream_payload(
            root_path,
            quality,
            file_index,
            extents_rows,
            CONTENT_TYPE,
            report,
            exact_columns=PAYLOAD_COLUMNS,
        )
        timestamps = payload.get("timestamp_ns", [])
        values = payload.get("motion_blur", [])
        if len(timestamps) != quality.get("sample_count") or len(values) != len(timestamps):
            report.errors.append(f"stream {stream_id}: payload row count mismatch")
        invalid = sorted(
            {value for value in values if value not in LABELS},
            key=str,
        )
        if invalid:
            report.errors.append(f"stream {stream_id}: invalid labels {invalid}")
        labels.update(value for value in values if value in LABELS)
        rgb_timestamps = [
            timestamp
            for extent in sorted(
                (
                    extent
                    for extent in base_extents_rows
                    if extent.get("stream_id") == rgb.get("stream_id")
                    and base_file_index.get(extent.get("file_id"), {}).get("content_type")
                    == "rgb_video"
                ),
                key=lambda extent: int(extent.get("logical_sample_start", 0)),
            )
            for timestamp in (extent.get("video_timestamp_ns") or [])
        ]
        if timestamps != rgb_timestamps:
            report.errors.append(
                f"stream {stream_id}: timestamp_ns is not exactly equal to the bound RGB Stream"
            )

        quality_files = {
            extent.get("file_id")
            for extent in extents_rows
            if extent.get("stream_id") == stream_id
        }
        for file_id in quality_files:
            file_row = file_index.get(file_id, {})
            relative = file_row.get("relative_path")
            if not isinstance(relative, str):
                continue
            object_path = root_path / relative
            try:
                digest = hashlib.sha256(object_path.read_bytes()).hexdigest()
                byte_size = object_path.stat().st_size
            except OSError as exc:
                report.errors.append(f"stream {stream_id}: cannot hash {relative}: {exc}")
                continue
            if file_row.get("byte_size") != byte_size:
                report.errors.append(f"stream {stream_id}: {relative} byte_size mismatch")
            if file_row.get("checksum") != f"sha256:{digest}":
                report.errors.append(f"stream {stream_id}: {relative} checksum mismatch")
            try:
                schema = pq.ParquetFile(object_path).schema_arrow
            except Exception:
                continue
            if schema.names == list(PAYLOAD_COLUMNS):
                if not pa.types.is_int64(schema.field("timestamp_ns").type):
                    report.errors.append(f"stream {stream_id}: timestamp_ns must be int64")
                if not (
                    pa.types.is_string(schema.field("motion_blur").type)
                    or pa.types.is_large_string(schema.field("motion_blur").type)
                ):
                    report.errors.append(f"stream {stream_id}: motion_blur must be string")

    if require_all_rgb:
        missing = sorted(set(rgb_by_binding) - quality_bindings, key=str)
        extra = sorted(quality_bindings - set(rgb_by_binding), key=str)
        if missing:
            report.errors.append(
                f"motion blur coverage is missing {len(missing)} RGB binding(s)"
            )
        if extra:
            report.errors.append(
                f"motion blur coverage has {len(extra)} unknown RGB binding(s)"
            )

    report.stats = {
        "rgb_stream_count": len(rgb_streams),
        "motion_blur_stream_count": len(quality_streams),
        "label_count": sum(labels.values()),
        "labels": {label: labels[label] for label in LABELS},
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python operators/motion_blur/validate.py",
        description="Validate a new WMData Dataset containing motion-blur results.",
    )
    parser.add_argument("base", type=Path, help="Published Base WMData Dataset root")
    parser.add_argument("candidate", type=Path, help="New Dataset root including source and motion blur")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument(
        "--allow-partial-rgb-coverage",
        action="store_true",
        help="Do not require one motion-blur Stream for every RGB Stream.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = validate_motion_blur_dataset(
        args.base,
        args.candidate,
        require_all_rgb=not args.allow_partial_rgb_coverage,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"motion_blur Dataset validation: {'PASS' if report.ok else 'FAIL'}")
        print(f"base: {report.base}")
        print(f"root: {report.root}")
        for error in report.errors:
            print(f"ERROR: {error}")
        for warning in report.warnings:
            print(f"WARN: {warning}")
        if report.stats:
            print("stats: " + json.dumps(report.stats, sort_keys=True))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
