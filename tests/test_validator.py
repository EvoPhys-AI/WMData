from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import wmdata_standard.cli as cli
import wmdata_standard.validator as validator
from wmdata_standard.validator import validate_dataset


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=max(1, table.num_rows))


def _make_test_video(path: Path) -> dict[str, object]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("video conformance fixture requires ffmpeg and ffprobe")
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=32x24:rate=4",
        "-frames:v",
        "4",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "1",
        "-keyint_min",
        "1",
        "-sc_threshold",
        "0",
        "-y",
        str(path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        pytest.skip(f"cannot create H.264 fixture: {completed.stderr}")
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_frames",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,time_base:frame=pts,best_effort_timestamp,key_frame",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    value = json.loads(probe.stdout)
    stream = value["streams"][0]
    frame_pts = [
        int(frame.get("pts", frame["best_effort_timestamp"]))
        for frame in value["frames"]
    ]
    numerator, denominator = map(int, stream["time_base"].split("/"))
    return {
        "video_codec": stream["codec_name"],
        "video_width": stream["width"],
        "video_height": stream["height"],
        "video_pixel_format": stream["pix_fmt"],
        "video_time_base_num": numerator,
        "video_time_base_den": denominator,
        "video_gop_size": 1,
        "video_pts_start": frame_pts[0],
        "video_frame_pts": frame_pts,
    }


def _fixed(values: list[object], *shape: int) -> pa.Array:
    data_type: pa.DataType = pa.float32()
    for size in reversed(shape):
        data_type = pa.list_(data_type, size)
    return pa.array(values, type=data_type)


def _file_row(
    file_id: int,
    relative_path: str,
    storage_type: str,
    content_type: str,
    format_version: str,
    object_path: Path,
    video: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "file_id": file_id,
        "relative_path": relative_path,
        "storage_type": storage_type,
        "content_type": content_type,
        "format_version": format_version,
        "byte_size": object_path.stat().st_size,
        "checksum": f"sha256:{_sha256(object_path)}",
    }
    for field in (
        "video_codec",
        "video_width",
        "video_height",
        "video_pixel_format",
        "video_time_base_num",
        "video_time_base_den",
        "video_gop_size",
    ):
        row[field] = None
    if video is not None:
        row.update({key: value for key, value in video.items() if key != "video_pts_start"})
    return row


def _refresh_file_metadata(root: Path, file_id: int, object_path: Path) -> None:
    path = root / "meta" / "files.parquet"
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if row["file_id"] == file_id:
            row["byte_size"] = object_path.stat().st_size
            row["checksum"] = f"sha256:{_sha256(object_path)}"
    pq.write_table(pa.Table.from_pylist(rows), path)


def _build_dataset(root: Path, *, calibration: bool = True) -> None:
    (root / "data" / "rgb").mkdir(parents=True)
    (root / "data" / "camera_pose").mkdir(parents=True)
    (root / "data" / "hand").mkdir(parents=True)
    (root / "meta").mkdir(parents=True)
    (root / "dataset.json").write_text(
        json.dumps(
            {
                "wmdata_version": "1.0",
                "dataset_id": "synthetic",
                "dataset_version": "v1",
                "storage_profile": "wmdata_base_storage_v1",
            }
        ),
        encoding="utf-8",
    )
    _write_parquet(
        root / "meta" / "trajectories.parquet",
        pa.Table.from_pylist(
            [{"trajectory_index": 0, "trajectory_id": "trajectory-0", "status": "ready"}]
        ),
    )
    provenance_rows = []
    for name in ("rgb", "pose", "hand"):
        provenance_rows.append(
            {
                "provenance_id": f"prov-{name}",
                "origin": "exact_conversion",
                "method_id": f"synthetic/{name}@v1",
                "code_version": None,
                "config_digest": None,
                "source_refs": [
                    {
                        "kind": "external_object",
                        "namespace": "synthetic-source",
                        "object_id": name,
                        "checksum": None,
                    }
                ],
            }
        )
    _write_parquet(
        root / "meta" / "provenance.parquet",
        pa.Table.from_pylist(provenance_rows),
    )
    streams = [
        {
            "stream_id": "rgb-0",
            "trajectory_index": 0,
            "modality": "rgb",
            "schema_id": "rgb/frames@v1",
            "sample_count": 4,
            "timestamp_origin": "sensor_capture",
            "provenance_id": "prov-rgb",
            "camera_frame_id": "camera-0",
            "pixel_domain_id": "pixels-0",
            "side": None,
        },
        {
            "stream_id": "pose-0",
            "trajectory_index": 0,
            "modality": "camera_pose",
            "schema_id": "camera_pose/pose9@v1",
            "sample_count": 4,
            "timestamp_origin": "sensor_capture",
            "provenance_id": "prov-pose",
            "camera_frame_id": "camera-0",
            "pixel_domain_id": None,
            "side": None,
        },
        {
            "stream_id": "hand-0",
            "trajectory_index": 0,
            "modality": "hand",
            "schema_id": "hand/landmarks21@v1",
            "sample_count": 4,
            "timestamp_origin": "sensor_capture",
            "provenance_id": "prov-hand",
            "camera_frame_id": None,
            "pixel_domain_id": None,
            "side": "left",
        },
    ]
    _write_parquet(
        root / "meta" / "streams.parquet", pa.Table.from_pylist(streams)
    )

    timestamps = [0, 250_000_000, 500_000_000, 750_000_000]
    video_path = root / "data" / "rgb" / "video.mp4"
    video = _make_test_video(video_path)
    pose_path = root / "data" / "camera_pose" / "pose.parquet"
    identity_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    _write_parquet(
        pose_path,
        pa.table(
            {
                "timestamp_ns": pa.array(timestamps, type=pa.int64()),
                "pose9": _fixed([identity_pose] * 4, 9),
                "status": pa.array(["valid"] * 4, type=pa.string()),
                "fail_reason": pa.array([None] * 4, type=pa.string()),
            }
        ),
    )
    hand_path = root / "data" / "hand" / "landmarks.parquet"
    landmarks = [
        [[0.01 * joint, 0.1 + sample * 0.01, 0.2] for joint in range(21)]
        for sample in range(4)
    ]
    _write_parquet(
        hand_path,
        pa.table(
            {
                "timestamp_ns": pa.array(timestamps, type=pa.int64()),
                "positions_ref": _fixed(landmarks, 21, 3),
                "status": pa.array(["valid"] * 4, type=pa.string()),
                "fail_reason": pa.array([None] * 4, type=pa.string()),
            }
        ),
    )
    file_rows = [
        _file_row(
            1,
            "data/rgb/video.mp4",
            "video",
            "rgb_video",
            "example_h264_v1",
            video_path,
            video,
        ),
        _file_row(
            2,
            "data/camera_pose/pose.parquet",
            "parquet",
            "camera_pose",
            "parquet_aligned_v1",
            pose_path,
        ),
        _file_row(
            3,
            "data/hand/landmarks.parquet",
            "parquet",
            "hand_landmarks",
            "parquet_aligned_v1",
            hand_path,
        ),
    ]
    _write_parquet(
        root / "meta" / "files.parquet", pa.Table.from_pylist(file_rows)
    )
    extents = [
        {
            "stream_id": "rgb-0",
            "logical_sample_start": 0,
            "logical_sample_count": 4,
            "file_id": 1,
            "row_group_id": None,
            "row_offset_in_group": None,
            "video_pts_start": video["video_pts_start"],
            "video_frame_pts": video["video_frame_pts"],
            "video_timestamp_ns": timestamps,
        },
        {
            "stream_id": "pose-0",
            "logical_sample_start": 0,
            "logical_sample_count": 4,
            "file_id": 2,
            "row_group_id": 0,
            "row_offset_in_group": None,
            "video_pts_start": None,
        },
        {
            "stream_id": "hand-0",
            "logical_sample_start": 0,
            "logical_sample_count": 4,
            "file_id": 3,
            "row_group_id": 0,
            "row_offset_in_group": None,
            "video_pts_start": None,
        },
    ]
    _write_parquet(
        root / "meta" / "extents.parquet", pa.Table.from_pylist(extents)
    )
    if calibration:
        _add_pinhole_calibration(root)


def _replace_column(path: Path, name: str, values: list[object]) -> None:
    table = pq.read_table(path)
    index = table.schema.get_field_index(name)
    data_type = table.schema.field(name).type
    table = table.set_column(index, name, pa.array(values, type=data_type))
    pq.write_table(table, path)


def _add_extension_stream(root: Path) -> None:
    extensions = root / "extensions"
    extensions.mkdir()
    contract_path = extensions / "schemas" / "synthetic" / "measurements" / "temperature@v1.json"
    contract_path.parent.mkdir(parents=True)
    (extensions / "registry.json").write_text(
        json.dumps(
            {
                "registry_format": "wmdata_dataset_local_registry@v1",
                "schemas": [
                    {
                        "schema_id": "synthetic/measurements/temperature@v1",
                        "modality": "synthetic.measurements",
                        "contract_path": "schemas/synthetic/measurements/temperature@v1.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    contract_path.write_text(
        json.dumps(
            {
                "schema_id": "synthetic/measurements/temperature@v1",
                "modality": "synthetic.measurements",
                "spatial": False,
                "fields": [
                    {
                        "name": "timestamp_ns",
                        "required": True,
                        "semantic_type": "trajectory_relative_nanoseconds",
                    },
                    {"name": "value", "required": True},
                ],
                "semantics": {"unit": "kelvin"},
                "storage": {
                    "content_type": "synthetic.measurements/temperature",
                    "storage_type": "parquet",
                    "format_version": "parquet_aligned_v1",
                },
            }
        ),
        encoding="utf-8",
    )
    stream_path = root / "meta" / "streams.parquet"
    stream_rows = pq.read_table(stream_path).to_pylist()
    stream_rows.append(
        {
            "stream_id": "temperature-0",
            "trajectory_index": 0,
            "modality": "synthetic.measurements",
            "schema_id": "synthetic/measurements/temperature@v1",
            "sample_count": 4,
            "timestamp_origin": "sensor_capture",
            "provenance_id": "prov-hand",
            "camera_frame_id": None,
            "pixel_domain_id": None,
            "side": None,
        }
    )
    pq.write_table(pa.Table.from_pylist(stream_rows), stream_path)
    payload_path = root / "data" / "temperature.parquet"
    _write_parquet(
        payload_path,
        pa.table(
            {
                "timestamp_ns": pa.array([0, 1, 2, 3], type=pa.int64()),
                "value": pa.array([273.0, 274.0, 275.0, 276.0], type=pa.float32()),
            }
        ),
    )
    files_path = root / "meta" / "files.parquet"
    file_rows = pq.read_table(files_path).to_pylist()
    file_rows.append(
        _file_row(
            4,
            "data/temperature.parquet",
            "parquet",
            "synthetic.measurements/temperature",
            "parquet_aligned_v1",
            payload_path,
        )
    )
    pq.write_table(pa.Table.from_pylist(file_rows), files_path)
    extents_path = root / "meta" / "extents.parquet"
    extent_rows = pq.read_table(extents_path).to_pylist()
    extent_rows.append(
        {
            "stream_id": "temperature-0",
            "logical_sample_start": 0,
            "logical_sample_count": 4,
            "file_id": 4,
            "row_group_id": 0,
            "row_offset_in_group": None,
            "video_pts_start": None,
        }
    )
    pq.write_table(pa.Table.from_pylist(extent_rows), extents_path)




def _add_registered_hand_stream(
    root: Path,
    schema_id: str,
    content_type: str,
    payload_columns: dict[str, tuple[list[object], tuple[int, ...]]],
) -> None:
    stream_path = root / "meta" / "streams.parquet"
    stream_rows = pq.read_table(stream_path).to_pylist()
    stream_rows.append(
        {
            "stream_id": "hand-extra",
            "trajectory_index": 0,
            "modality": "hand",
            "schema_id": schema_id,
            "sample_count": 4,
            "timestamp_origin": "sensor_capture",
            "provenance_id": "prov-hand",
            "camera_frame_id": None,
            "pixel_domain_id": None,
            "side": "right",
        }
    )
    pq.write_table(pa.Table.from_pylist(stream_rows), stream_path)
    payload_path = root / "data" / "hand" / "extra.parquet"
    columns: dict[str, pa.Array] = {
        "timestamp_ns": pa.array([0, 1, 2, 3], type=pa.int64()),
        "status": pa.array(["valid"] * 4, type=pa.string()),
        "fail_reason": pa.array([None] * 4, type=pa.string()),
    }
    for name, (values, shape) in payload_columns.items():
        columns[name] = _fixed(values, *shape)
    _write_parquet(payload_path, pa.table(columns))
    files_path = root / "meta" / "files.parquet"
    file_rows = pq.read_table(files_path).to_pylist()
    file_rows.append(
        _file_row(
            4,
            "data/hand/extra.parquet",
            "parquet",
            content_type,
            "parquet_aligned_v1",
            payload_path,
        )
    )
    pq.write_table(pa.Table.from_pylist(file_rows), files_path)
    extents_path = root / "meta" / "extents.parquet"
    extent_rows = pq.read_table(extents_path).to_pylist()
    extent_rows.append(
        {
            "stream_id": "hand-extra",
            "logical_sample_start": 0,
            "logical_sample_count": 4,
            "file_id": 4,
            "row_group_id": 0,
            "row_offset_in_group": None,
            "video_pts_start": None,
        }
    )
    pq.write_table(pa.Table.from_pylist(extent_rows), extents_path)


def _add_pinhole_calibration(root: Path) -> Path:
    stream_path = root / "meta" / "streams.parquet"
    stream_rows = pq.read_table(stream_path).to_pylist()
    stream_rows.append(
        {
            "stream_id": "calibration-0",
            "trajectory_index": 0,
            "modality": "camera_calibration",
            "schema_id": "camera_calibration/pinhole@v1",
            "sample_count": 1,
            "timestamp_origin": "trajectory_anchor",
            "provenance_id": "prov-pose",
            "camera_frame_id": "camera-0",
            "pixel_domain_id": "pixels-0",
            "side": None,
        }
    )
    pq.write_table(pa.Table.from_pylist(stream_rows), stream_path)

    payload_path = root / "data" / "camera_calibration" / "pinhole.parquet"
    _write_parquet(
        payload_path,
        pa.table(
            {
                "timestamp_ns": pa.array([0], type=pa.int64()),
                "image_width": pa.array([32], type=pa.int32()),
                "image_height": pa.array([24], type=pa.int32()),
                "fx": pa.array([20.0], type=pa.float64()),
                "fy": pa.array([20.0], type=pa.float64()),
                "cx": pa.array([15.5], type=pa.float64()),
                "cy": pa.array([11.5], type=pa.float64()),
                "status": pa.array(["valid"], type=pa.string()),
                "fail_reason": pa.array([None], type=pa.string()),
            }
        ),
    )
    files_path = root / "meta" / "files.parquet"
    file_rows = pq.read_table(files_path).to_pylist()
    file_rows.append(
        _file_row(
            5,
            "data/camera_calibration/pinhole.parquet",
            "parquet",
            "camera_calibration",
            "parquet_aligned_v1",
            payload_path,
        )
    )
    pq.write_table(pa.Table.from_pylist(file_rows), files_path)
    extents_path = root / "meta" / "extents.parquet"
    extent_rows = pq.read_table(extents_path).to_pylist()
    extent_rows.append(
        {
            "stream_id": "calibration-0",
            "logical_sample_start": 0,
            "logical_sample_count": 1,
            "file_id": 5,
            "row_group_id": 0,
            "row_offset_in_group": None,
            "video_pts_start": None,
        }
    )
    pq.write_table(pa.Table.from_pylist(extent_rows), extents_path)
    return payload_path


def test_valid_synthetic_dataset_passes_metadata_and_deep_checks(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    metadata = validate_dataset(root)
    deep = validate_dataset(root, deep=True)
    assert metadata.ok, metadata.errors
    assert deep.ok, deep.errors
    assert metadata.validation_status == "PASS"
    assert deep.to_dict()["validation_status"] == "PASS"
    assert deep.stats == {
        "trajectory_count": 1,
        "stream_count": 4,
        "provenance_count": 3,
        "file_count": 4,
        "extent_count": 4,
        "video_file_count": 1,
    }


def test_required_camera_pose_is_enforced(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    rows = [row for row in pq.read_table(path).to_pylist() if row["modality"] != "camera_pose"]
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("requires camera_pose" in error for error in report.errors)


def test_zero_sample_stream_without_storage_is_valid(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[2]["sample_count"] = 0
    pq.write_table(pa.Table.from_pylist(rows), path)

    path = root / "meta" / "extents.parquet"
    rows = [
        row
        for row in pq.read_table(path).to_pylist()
        if row["stream_id"] != "hand-0"
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)

    path = root / "meta" / "files.parquet"
    rows = [row for row in pq.read_table(path).to_pylist() if row["file_id"] != 3]
    pq.write_table(pa.Table.from_pylist(rows), path)
    (root / "data" / "hand" / "landmarks.parquet").unlink()

    report = validate_dataset(root)
    assert report.ok, report.errors


def test_negative_sample_count_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[2]["sample_count"] = -1
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("sample_count must be a nonnegative integer" in error for error in report.errors)


def test_zero_sample_required_stream_does_not_satisfy_base_profile(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["sample_count"] = 0
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("requires RGB" in error for error in report.errors)


def test_deep_validation_rejects_non_orthonormal_pose9(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "data" / "camera_pose" / "pose.parquet"
    table = pq.read_table(path)
    values = table["pose9"].to_pylist()
    values[0] = [0.0] * 9
    _replace_column(path, "pose9", values)
    _refresh_file_metadata(root, 2, path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("proper pose9" in error for error in report.errors)


def test_deep_parquet_decode_error_is_a_structured_failure(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    before = _tree_digest(root)
    read_columns = validator._read_row_group_columns

    def broken_pose_reader(parquet_file, row_group_id, names):
        if "pose9" in names:
            raise pa.ArrowInvalid("Expected all lists to be of size=9 but index 1 had size=0")
        return read_columns(parquet_file, row_group_id, names)

    monkeypatch.setattr(validator, "_read_row_group_columns", broken_pose_reader)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert report.validation_status == "FAIL"
    assert any("file 2/row_group 0: cannot read Parquet payload" in error for error in report.errors)
    assert _tree_digest(root) == before


def test_fail_rows_must_have_null_pose_and_hand_payload(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    pose_path = root / "data" / "camera_pose" / "pose.parquet"
    pose_table = pq.read_table(pose_path)
    poses = pose_table["pose9"].to_pylist()
    poses[1] = None
    pose_table = pose_table.set_column(
        pose_table.schema.get_field_index("pose9"),
        "pose9",
        pa.array(poses, type=pa.list_(pa.float32())),
    )
    pose_table = pose_table.set_column(
        pose_table.schema.get_field_index("status"),
        "status",
        pa.array(["valid", "fail", "valid", "valid"], type=pa.string()),
    )
    pose_table = pose_table.set_column(
        pose_table.schema.get_field_index("fail_reason"),
        "fail_reason",
        pa.array([None, "missing", None, None], type=pa.string()),
    )
    pq.write_table(pose_table, pose_path)
    _refresh_file_metadata(root, 2, pose_path)
    hand_path = root / "data" / "hand" / "landmarks.parquet"
    hand_table = pq.read_table(hand_path)
    hand = hand_table["positions_ref"].to_pylist()
    hand[2] = None
    hand_table = hand_table.set_column(
        hand_table.schema.get_field_index("positions_ref"),
        "positions_ref",
        pa.array(hand, type=pa.list_(pa.list_(pa.float32()))),
    )
    hand_table = hand_table.set_column(
        hand_table.schema.get_field_index("status"),
        "status",
        pa.array(["valid", "valid", "fail", "valid"], type=pa.string()),
    )
    hand_table = hand_table.set_column(
        hand_table.schema.get_field_index("fail_reason"),
        "fail_reason",
        pa.array([None, None, "not-observed", None], type=pa.string()),
    )
    pq.write_table(hand_table, hand_path)
    _refresh_file_metadata(root, 3, hand_path)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors


def test_non_null_fail_payload_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "data" / "camera_pose" / "pose.parquet"
    table = pq.read_table(path)
    poses = table["pose9"].to_pylist()
    poses[1] = [0.0] * 8
    table = table.set_column(
        table.schema.get_field_index("pose9"),
        "pose9",
        pa.array(poses, type=pa.list_(pa.float32())),
    )
    table = table.set_column(
        table.schema.get_field_index("status"),
        "status",
        pa.array(["valid", "fail", "valid", "valid"], type=pa.string()),
    )
    pq.write_table(table, path)
    _refresh_file_metadata(root, 2, path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("failed observation payload" in error for error in report.errors)


def test_deep_validation_rejects_invalid_video(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    video_path = root / "data" / "rgb" / "video.mp4"
    video_path.write_bytes(b"not-a-video")
    _refresh_file_metadata(root, 1, video_path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("invalid/unprobeable video" in error for error in report.errors)


def test_deep_video_cannot_pass_without_probe_tool(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    import wmdata_standard.validator as validator

    monkeypatch.setattr(validator.shutil, "which", lambda _name: None)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("requires ffprobe" in error for error in report.errors)


def test_deep_video_timeout_defaults_to_600_and_accepts_explicit_value(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    seen: list[float] = []

    def capture_timeout(
        _root: Path,
        _files: dict[object, dict[str, object]],
        _extents: list[dict[str, object]],
        _report: validator.ValidationReport,
        timeout: float,
        _ffprobe_executable: str,
    ) -> None:
        seen.append(timeout)

    monkeypatch.setattr(validator, "_validate_deep_video", capture_timeout)
    validate_dataset(root, deep=True)
    validate_dataset(root, deep=True, ffprobe_timeout_seconds=12.5)
    assert seen == [600.0, 12.5]


def test_deep_video_timeout_is_reported_as_validation_failure(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    monkeypatch.setattr(validator.shutil, "which", lambda _name: "/usr/bin/ffprobe")

    def time_out(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert kwargs["timeout"] == 0.25
        raise subprocess.TimeoutExpired(command, timeout=0.25)

    monkeypatch.setattr(validator.subprocess, "run", time_out)
    report = validate_dataset(root, deep=True, ffprobe_timeout_seconds=0.25)
    assert not report.ok
    assert any(
        "ffprobe failed" in error and "timed out" in error for error in report.errors
    )


@pytest.mark.parametrize(
    "value",
    [0, -1, float("inf"), float("-inf"), float("nan"), True, "1", None],
)
def test_python_api_rejects_invalid_ffprobe_timeout(
    tmp_path: Path, value: object
) -> None:
    with pytest.raises(ValueError, match="positive finite number"):
        validate_dataset(tmp_path, ffprobe_timeout_seconds=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("option", "expected"),
    [([], 600.0), (["--ffprobe-timeout-seconds", "3.25"], 3.25)],
)
def test_cli_passes_ffprobe_timeout_to_python_api(
    tmp_path: Path,
    monkeypatch,
    option: list[str],
    expected: float,
) -> None:
    seen: list[tuple[Path, bool, float]] = []

    def capture(
        root: Path,
        *,
        deep: bool,
        ffprobe_timeout_seconds: float,
    ) -> validator.ValidationReport:
        seen.append((root, deep, ffprobe_timeout_seconds))
        return validator.ValidationReport(root=str(root), level="test")

    monkeypatch.setattr(cli, "validate_dataset", capture)
    assert cli.main([str(tmp_path), "--deep", *option]) == 0
    assert seen == [(tmp_path, True, expected)]


@pytest.mark.parametrize("value", ["0", "-1", "inf", "-inf", "nan", "nope"])
def test_cli_rejects_invalid_ffprobe_timeout(value: str) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.build_parser().parse_args(
            ["dataset", "--ffprobe-timeout-seconds", value]
        )
    assert exc_info.value.code == 2


def test_every_rgb_camera_frame_requires_camera_pose(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    rows = pq.read_table(path).to_pylist()
    second = dict(rows[0])
    second["stream_id"] = "rgb-1"
    second["camera_frame_id"] = "camera-1"
    rows.append(second)
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("lack camera_pose" in error for error in report.errors)


def test_deep_validation_warns_on_all_zero_valid_hand_observation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "data" / "hand" / "landmarks.parquet"
    zero_hand = [[0.0, 0.0, 0.0] for _ in range(21)]
    values = pq.read_table(path)["positions_ref"].to_pylist()
    values[1] = zero_hand
    _replace_column(path, "positions_ref", values)
    _refresh_file_metadata(root, 3, path)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors
    assert any("all-zero" in warning for warning in report.warnings)


def test_variable_arrow_lists_still_enforce_registered_logical_shape(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "data" / "hand" / "landmarks.parquet"
    table = pq.read_table(path)
    values = table["positions_ref"].to_pylist()
    values[0] = values[0][:-1]
    table = table.set_column(
        table.schema.get_field_index("positions_ref"),
        "positions_ref",
        pa.array(values, type=pa.list_(pa.list_(pa.float32()))),
    )
    pq.write_table(table, path)
    _refresh_file_metadata(root, 3, path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("does not match logical float32" in error for error in report.errors)


@pytest.mark.parametrize(
    "schema_id,content_type",
    [
        ("hand/wrist_pose@v1", "wrist_pose"),
        ("hand/joint_poses25@v1", "hand_joint_poses"),
        ("hand/mano@v1", "hand_mano"),
        ("hand/mano_flat_mean@v1", "hand_mano"),
    ],
)
def test_all_closed_hand_representations_are_deep_validatable(
    tmp_path: Path, schema_id: str, content_type: str
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    if schema_id == "hand/wrist_pose@v1":
        columns = {"wrist_pose9": ([identity] * 4, (9,))}
    elif schema_id == "hand/joint_poses25@v1":
        columns = {"joint_pose_ref": ([[identity] * 25] * 4, (25, 9))}
    else:
        columns = {
            "transl_ref": ([[0.0, 0.0, 0.0]] * 4, (3,)),
            "global_orient_ref": ([[0.0, 0.0, 0.0]] * 4, (3,)),
            "hand_pose_axis_angle": (
                [[([0.0, 0.0, 0.0]) for _ in range(15)]] * 4,
                (15, 3),
            ),
            "betas": ([[0.0] * 10] * 4, (10,)),
        }
    _add_registered_hand_stream(root, schema_id, content_type, columns)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors
    if schema_id in {"hand/mano@v1", "hand/mano_flat_mean@v1"}:
        assert not any(
            "hand-extra" in warning and "all-zero" in warning
            for warning in report.warnings
        )


def test_fast_garland_provenance_accepts_wrist_pose_schema(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    _add_registered_hand_stream(
        root,
        "hand/wrist_pose@v1",
        "wrist_pose",
        {"wrist_pose9": ([identity] * 4, (9,))},
    )
    wrist_path = root / "data" / "hand" / "extra.parquet"
    _replace_column(
        wrist_path,
        "timestamp_ns",
        [0, 250_000_000, 500_000_000, 750_000_000],
    )
    _refresh_file_metadata(root, 4, wrist_path)
    streams_path = root / "meta" / "streams.parquet"
    stream_rows = pq.read_table(streams_path).to_pylist()
    wrist = next(row for row in stream_rows if row["stream_id"] == "hand-extra")
    wrist["provenance_id"] = "prov-wrist"
    pq.write_table(pa.Table.from_pylist(stream_rows), streams_path)
    provenance_path = root / "meta" / "provenance.parquet"
    rows = pq.read_table(provenance_path).to_pylist()
    rows.append(
        {
            "provenance_id": "prov-wrist",
            "origin": "derived",
            "method_id": "evophys/fastgarland_wilor_temporal_wrist_pose@v1",
            "code_version": "fastgarland-test-code",
            "config_digest": "fastgarland-test-config",
            "source_refs": [
                {
                    "kind": "wmdata_stream",
                    "namespace": "wmdata:synthetic:v1",
                    "object_id": stream_id,
                    "checksum": None,
                }
                for stream_id in ("rgb-0", "pose-0", "calibration-0")
            ],
        }
    )
    pq.write_table(pa.Table.from_pylist(rows), provenance_path)

    report = validate_dataset(root, deep=True)

    assert report.ok, report.errors


def test_mano_flat_mean_fail_row_rejects_non_null_payload(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    columns = {
        "transl_ref": ([[0.0, 0.0, 0.0]] * 4, (3,)),
        "global_orient_ref": ([[0.0, 0.0, 0.0]] * 4, (3,)),
        "hand_pose_axis_angle": (
            [[([0.0, 0.0, 0.0]) for _ in range(15)]] * 4,
            (15, 3),
        ),
        "betas": ([[0.0] * 10] * 4, (10,)),
    }
    _add_registered_hand_stream(
        root,
        "hand/mano_flat_mean@v1",
        "hand_mano",
        columns,
    )
    path = root / "data" / "hand" / "extra.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("status"),
        "status",
        pa.array(["fail", "valid", "valid", "valid"], type=pa.string()),
    )
    pq.write_table(table, path)
    _refresh_file_metadata(root, 4, path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("failed observation payload" in error for error in report.errors)


def test_deep_validation_rejects_per_sample_provenance(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "data" / "hand" / "landmarks.parquet"
    table = pq.read_table(path).append_column(
        "provenance_id", pa.array(["per-sample"] * 4, type=pa.string())
    )
    pq.write_table(table, path)
    _refresh_file_metadata(root, 3, path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("forbidden per-sample" in error for error in report.errors)


def test_parquet_row_group_must_have_one_extent_owner(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "extents.parquet"
    rows = pq.read_table(path).to_pylist()
    rows.append(dict(rows[1]))
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("owned by multiple Extents" in error for error in report.errors)


def test_required_file_values_cannot_be_empty(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "files.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["content_type"] = ""
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("required values are null/empty" in error for error in report.errors)


def test_duplicate_stream_truth_fields_are_forbidden(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    table = pq.read_table(path).append_column(
        "world_anchor_camera_frame_id",
        pa.array(["camera-0", "camera-0", None, "camera-0"], type=pa.string()),
    )
    pq.write_table(table, path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("world_anchor_camera_frame_id" in error for error in report.errors)


@pytest.mark.parametrize(
    "field,value",
    [
        (
            "canonical_clock",
            {"domain": "trajectory_relative_ns", "zero_point": "trajectory_start"},
        ),
        ("default_units", {"length": "meter", "time": "nanosecond"}),
        ("schema_registry_version", "v1"),
    ],
)
def test_dataset_duplicate_truth_is_forbidden(
    tmp_path: Path, field: str, value: object
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "dataset.json"
    dataset = json.loads(path.read_text(encoding="utf-8"))
    dataset[field] = value
    path.write_text(json.dumps(dataset), encoding="utf-8")
    report = validate_dataset(root)
    assert not report.ok
    assert any(field in error for error in report.errors)


def test_trajectories_dataset_id_is_forbidden(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "trajectories.parquet"
    table = pq.read_table(path).append_column(
        "dataset_id", pa.array(["synthetic"], type=pa.string())
    )
    pq.write_table(table, path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("dataset_id" in error for error in report.errors)


def test_video_spec_id_is_forbidden_and_direct_fields_are_required(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "files.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["video_codec"] = None
    rows[0]["video_gop_size"] = None
    table = pa.Table.from_pylist(rows).append_column(
        "video_spec_id",
        pa.array(["forbidden-spec", None, None, None], type=pa.string()),
    )
    pq.write_table(table, path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("video_spec_id" in error for error in report.errors)
    assert any("video fields are required" in error for error in report.errors)
    assert not any("video_gop_size" in error for error in report.errors)


def test_compatible_rgb_streams_may_share_one_video_file(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    streams_path = root / "meta" / "streams.parquet"
    streams = pq.read_table(streams_path).to_pylist()
    shared = dict(streams[0])
    shared["stream_id"] = "rgb-shared"
    streams.append(shared)
    pq.write_table(pa.Table.from_pylist(streams), streams_path)
    extents_path = root / "meta" / "extents.parquet"
    extents = pq.read_table(extents_path).to_pylist()
    duplicate = dict(extents[0])
    duplicate["stream_id"] = "rgb-shared"
    extents.append(duplicate)
    pq.write_table(pa.Table.from_pylist(extents), extents_path)
    report = validate_dataset(root)
    assert report.ok, report.errors


def test_video_extents_carry_complete_per_frame_mappings(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "extents.parquet"
    rows = pq.read_table(path).to_pylist()
    video = rows[0]
    first = dict(video)
    first["logical_sample_count"] = 2
    first["video_frame_pts"] = video["video_frame_pts"][:2]
    first["video_timestamp_ns"] = video["video_timestamp_ns"][:2]
    second = dict(video)
    second["logical_sample_start"] = 2
    second["logical_sample_count"] = 2
    second["video_frame_pts"] = video["video_frame_pts"][2:]
    second["video_timestamp_ns"] = video["video_timestamp_ns"][2:]
    second["video_pts_start"] = second["video_frame_pts"][0]
    rows = [first, second, *rows[1:]]
    pq.write_table(pa.Table.from_pylist(rows), path)
    shallow = validate_dataset(root)
    assert shallow.ok, shallow.errors
    deep = validate_dataset(root, deep=True)
    assert deep.ok, deep.errors


def test_video_extent_rejects_incomplete_frame_mapping(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "extents.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["video_timestamp_ns"] = rows[0]["video_timestamp_ns"][:-1]
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any(
        "video_timestamp_ns must contain exactly logical_sample_count"
        in error
        for error in report.errors
    )


def test_deep_video_extent_start_must_locate_a_random_access_frame(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "extents.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["video_pts_start"] = 9_999_999
    rows[0]["video_frame_pts"][0] = 9_999_999
    pq.write_table(pa.Table.from_pylist(rows), path)
    shallow = validate_dataset(root)
    assert shallow.ok, shallow.errors
    deep = validate_dataset(root, deep=True)
    assert not deep.ok
    assert any("does not locate a decoded frame" in error for error in deep.errors)


def test_rgb_parquet_content_type_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "files.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["content_type"] = "rgb_frames"
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("unregistered content_type 'rgb_frames'" in error for error in report.errors)


def test_packed_parquet_is_not_a_base_format(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "extents.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1]["row_offset_in_group"] = 0
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("requires null row_offset_in_group" in error for error in report.errors)


def test_explicit_nonspatial_extension_is_parseable(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    _add_extension_stream(root)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors


def test_dataset_local_payload_may_be_stored_under_extensions(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    _add_extension_stream(root)
    source = root / "data" / "temperature.parquet"
    target = root / "extensions" / "payload" / "temperature.parquet"
    target.parent.mkdir(parents=True)
    shutil.move(source, target)
    files_path = root / "meta" / "files.parquet"
    rows = pq.read_table(files_path).to_pylist()
    next(row for row in rows if row["file_id"] == 4)["relative_path"] = "extensions/payload/temperature.parquet"
    pq.write_table(pa.Table.from_pylist(rows), files_path)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors


def test_dataset_local_contract_may_use_any_safe_json_path_under_extensions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    _add_extension_stream(root)
    registry_path = root / "extensions" / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    old_path = (
        root
        / "extensions"
        / registry["schemas"][0]["contract_path"]
    )
    new_path = root / "extensions" / "contracts" / "temperature@v1.json"
    new_path.parent.mkdir(parents=True)
    shutil.move(old_path, new_path)
    registry["schemas"][0]["contract_path"] = "contracts/temperature@v1.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors


def test_unknown_future_central_schema_is_not_a_dataset_error(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    stream_path = root / "meta" / "streams.parquet"
    rows = pq.read_table(stream_path).to_pylist()
    rows[0]["schema_id"] = "rgb/frames@v2"
    pq.write_table(pa.Table.from_pylist(rows), stream_path)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors
    assert report.validation_status == "PASS_WITH_UNVALIDATED_STREAMS"
    assert report.stats["unsupported_schema_ids"] == ["rgb/frames@v2"]
    assert any("unsupported_by_reader" in warning for warning in report.warnings)
    assert any("conformance_unvalidated" in warning for warning in report.warnings)


def test_dataset_local_registry_requires_matching_contract_identity(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    _add_extension_stream(root)
    contract_path = (
        root
        / "extensions"
        / "schemas"
        / "synthetic"
        / "measurements"
        / "temperature@v1.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["modality"] = "synthetic.other"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    report = validate_dataset(root)
    assert not report.ok
    assert any("self-declared modality" in error for error in report.errors)



def test_extension_cannot_redefine_a_standardized_modality(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    extension_dir = root / "extensions"
    extension_dir.mkdir()
    (extension_dir / "registry.json").write_text(
        json.dumps(
            {
                "registry_format": "wmdata_dataset_local_registry@v1",
                "schemas": [
                    {
                        "schema_id": "synthetic/annotations/custom_hand@v1",
                        "modality": "hand",
                        "contract_path": "schemas/synthetic/annotations/custom_hand@v1.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = validate_dataset(root)
    assert not report.ok
    assert any("namespaced token" in error for error in report.errors)


def test_dataset_local_extension_cannot_claim_wmdata_namespace(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    extension_dir = root / "extensions"
    extension_dir.mkdir()
    (extension_dir / "registry.json").write_text(
        json.dumps(
            {
                "registry_format": "wmdata_dataset_local_registry@v1",
                "schemas": [
                    {
                        "schema_id": "wmdata/quality/custom@v1",
                        "modality": "custom.quality",
                        "contract_path": "schemas/wmdata/quality/custom@v1.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = validate_dataset(root)
    assert not report.ok
    assert any("reserved for the Central Registry" in error for error in report.errors)


def test_core_defers_dataset_local_deep_semantics_to_extension_tooling(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    extension_dir = root / "extensions"
    extension_dir.mkdir()
    contract_path = extension_dir / "schemas" / "synthetic" / "geometry" / "depth@v1.json"
    contract_path.parent.mkdir(parents=True)
    (extension_dir / "registry.json").write_text(
        json.dumps(
            {
                "registry_format": "wmdata_dataset_local_registry@v1",
                "schemas": [
                    {
                        "schema_id": "synthetic/geometry/depth@v1",
                        "modality": "synthetic.geometry",
                        "contract_path": "schemas/synthetic/geometry/depth@v1.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    contract_path.write_text(
        json.dumps(
            {
                "schema_id": "synthetic/geometry/depth@v1",
                "modality": "synthetic.geometry",
                "spatial": True,
                "fields": [{"name": "timestamp_ns", "required": True}],
                "semantics": {"length_unit": "meter"},
                "storage": {
                    "content_type": "synthetic.geometry/depth",
                    "storage_type": "parquet",
                    "format_version": "parquet_aligned_v1",
                },
            }
        ),
        encoding="utf-8",
    )
    report = validate_dataset(root)
    assert report.ok, report.errors
    assert any("extension-specific toolchain" in warning for warning in report.warnings)


def test_derived_provenance_requires_code_version_but_not_unobservable_config(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[2]["origin"] = "derived"
    rows[2]["code_version"] = "abc123"
    rows[2]["config_digest"] = "opaque digest defined by the Conversion Plan"
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert report.ok, report.errors
    rows[2]["code_version"] = None
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("code_version is required" in error for error in report.errors)


def test_source_ref_values_are_defined_outside_core(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[2]["origin"] = "derived"
    rows[2]["code_version"] = "code-v1"
    rows[2]["source_refs"] = [
        {
            "kind": "vendor-recording",
            "namespace": "example:archive",
            "object_id": "not-a-local-stream-id",
            "checksum": "opaque-checksum-value",
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert report.ok, report.errors


def test_rgb_exception_result_source_binding_is_validated() -> None:
    dataset = {"dataset_id": "synthetic", "dataset_version": "v2"}
    streams = {
        "rgb-0": {
            "stream_id": "rgb-0", "trajectory_index": 0, "modality": "rgb",
            "sample_count": 4, "timestamp_origin": "sensor_capture",
            "camera_frame_id": "camera-0", "pixel_domain_id": "pixels-0",
        },
        "rgbx-0": {
            "stream_id": "rgbx-0", "trajectory_index": 0,
            "schema_id": "quality/rgb_exception@v1", "modality": "quality",
            "sample_count": 4, "timestamp_origin": "sensor_capture",
            "camera_frame_id": "camera-0", "pixel_domain_id": "pixels-0",
            "provenance_id": "prov-rgbx-0",
        },
    }
    provenance = {
        "prov-rgbx-0": {
            "origin": "derived", "config_digest": "sha256:" + "a" * 64,
            "source_refs": [{
                "kind": "wmdata_stream",
                "namespace": "wmdata:synthetic:v2",
                "object_id": "rgb-0",
            }],
        }
    }
    report = validator.ValidationReport(root="synthetic", level="core")
    aligned = validator._validate_result_sources(dataset, streams, provenance, report)
    assert report.ok, report.errors
    assert aligned == {"rgbx-0": "rgb-0"}

    streams["rgbx-0"]["pixel_domain_id"] = "wrong-pixels"
    report = validator.ValidationReport(root="synthetic", level="core")
    validator._validate_result_sources(dataset, streams, provenance, report)
    assert not report.ok
    assert any("camera/pixel binding differs" in error for error in report.errors)


def test_source_refs_must_be_a_list_but_core_sets_no_minimum_length(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["source_refs"] = []
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert report.ok, report.errors


def test_source_ref_requires_the_fixed_struct_fields(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["source_refs"] = [
        {
            "kind": None,
            "namespace": "example:archive",
            "object_id": "source-0",
            "checksum": None,
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("source_refs[0].kind is required" in error for error in report.errors)


def test_unregistered_hand_schema_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta" / "streams.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[2]["schema_id"] = "synthetic/experimental/unregistered_hand@v1"
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("invalid or unresolved" in error for error in report.errors)


def test_registered_pinhole_calibration_is_deep_validatable(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=False)
    _add_pinhole_calibration(root)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors


def test_static_calibration_requires_one_sample_at_timestamp_zero(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=False)
    payload_path = _add_pinhole_calibration(root)
    streams_path = root / "meta" / "streams.parquet"
    streams = pq.read_table(streams_path).to_pylist()
    streams[-1]["sample_count"] = 2
    pq.write_table(pa.Table.from_pylist(streams), streams_path)
    metadata = validate_dataset(root)
    assert not metadata.ok
    assert any("static calibration" in error for error in metadata.errors)

    streams[-1]["sample_count"] = 1
    pq.write_table(pa.Table.from_pylist(streams), streams_path)
    _replace_column(payload_path, "timestamp_ns", [1])
    _refresh_file_metadata(root, 5, payload_path)
    deep = validate_dataset(root, deep=True)
    assert not deep.ok
    assert any("must have timestamp_ns=0" in error for error in deep.errors)


def test_registered_calibration_must_bind_exact_rgb_pixel_domain(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=False)
    _add_pinhole_calibration(root)
    path = root / "meta" / "streams.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[-1]["pixel_domain_id"] = "wrong-pixels"
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert any("calibration binding" in error for error in report.errors)


def test_registered_calibration_dimensions_must_match_rgb_pixel_domain(
    tmp_path: Path,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=False)
    payload_path = _add_pinhole_calibration(root)
    _replace_column(payload_path, "image_width", [31])
    _refresh_file_metadata(root, 5, payload_path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any(
        "do not match bound RGB pixel domain 32x24" in error
        for error in report.errors
    )


def test_registered_calibration_requires_positive_focal_lengths(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=False)
    payload_path = _add_pinhole_calibration(root)
    _replace_column(payload_path, "fx", [-1.0])
    _refresh_file_metadata(root, 5, payload_path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("finite fx>0 and fy>0" in error for error in report.errors)


def test_failed_calibration_requires_null_model_parameters(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=False)
    payload_path = _add_pinhole_calibration(root)
    table = pq.read_table(payload_path)
    table = table.set_column(
        table.schema.get_field_index("status"),
        "status",
        pa.array(["fail"], type=pa.string()),
    )
    pq.write_table(table, payload_path)
    _refresh_file_metadata(root, 5, payload_path)
    report = validate_dataset(root, deep=True)
    assert not report.ok
    assert any("failed observation payload" in error for error in report.errors)


@pytest.mark.parametrize("empty_stream", [False, True])
def test_missing_or_empty_calibration_cannot_satisfy_required_profile(
    tmp_path: Path, empty_stream: bool,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root, calibration=empty_stream)
    (root / "data/camera_calibration").mkdir(exist_ok=True)
    if empty_stream:
        path = root / "meta/streams.parquet"
        rows = pq.read_table(path).to_pylist()
        rows[-1].update(sample_count=0, timestamp_origin="sensor_capture")
        pq.write_table(pa.Table.from_pylist(rows), path)
        for name in ("files", "extents"):
            path = root / f"meta/{name}.parquet"
            table = pq.read_table(path)
            rows = [row for row in table.to_pylist() if row["file_id"] != 5]
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        (root / "data/camera_calibration/pinhole.parquet").unlink()
    report = validate_dataset(root)
    assert not report.ok
    assert len(report.errors) == 1
    assert "requires nonempty camera_calibration" in report.errors[0]


def test_every_rgb_pixel_domain_requires_its_own_calibration(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    for name in ("streams", "extents"):
        path = root / f"meta/{name}.parquet"
        rows = pq.read_table(path).to_pylist()
        extra = {**rows[0], "stream_id": "rgb-other-pixels"}
        if name == "streams":
            extra["pixel_domain_id"] = "pixels-other"
        rows.append(extra)
        pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root)
    assert not report.ok
    assert len(report.errors) == 1
    assert "pixels-other" in report.errors[0]
    assert "requires nonempty camera_calibration" in report.errors[0]


@pytest.mark.parametrize("times,statuses,ok", [
    ([0, 400_000_000], ["valid", "valid"], True),
    ([1], ["valid"], False),
    ([0], ["fail"], False),
    ([0, 250_000_000, 500_000_000], ["valid", "fail", "valid"], False),
    ([0, 100_000_000, 200_000_000], ["valid", "fail", "valid"], True),
    ([0, 750_000_000], ["valid", "fail"], False),
    ([0, 800_000_000], ["valid", "fail"], True),
])
def test_calibration_effective_from_coverage_at_every_rgb_timestamp(
    tmp_path: Path, times: list[int], statuses: list[str], ok: bool,
) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    payload = root / "data/camera_calibration/pinhole.parquet"
    table = pq.read_table(payload)
    template = table.to_pylist()[0]
    observations = []
    for timestamp, status in zip(times, statuses):
        row = {**template, "timestamp_ns": timestamp, "status": status}
        if status == "fail":
            row.update({field: None for field in ("fx", "fy", "cx", "cy")})
            row["fail_reason"] = "synthetic-calibration-failure"
        observations.append(row)
    pq.write_table(pa.Table.from_pylist(observations, schema=table.schema), payload, row_group_size=1)
    _refresh_file_metadata(root, 5, payload)
    path = root / "meta/streams.parquet"
    streams = pq.read_table(path).to_pylist()
    streams[-1].update(sample_count=len(times), timestamp_origin="sensor_capture")
    pq.write_table(pa.Table.from_pylist(streams), path)
    path = root / "meta/extents.parquet"
    extents = pq.read_table(path).to_pylist()
    calibration = extents.pop()
    # Physical table order must not replace logical Stream order.
    extents.extend({**calibration, "logical_sample_start": i, "row_group_id": i}
                   for i in reversed(range(len(times))))
    pq.write_table(pa.Table.from_pylist(extents), path)

    metadata = validate_dataset(root)
    assert metadata.ok, metadata.errors
    deep = validate_dataset(root, deep=True)
    assert deep.ok == ok, deep.errors
    if not ok:
        assert len(deep.errors) == 1
        assert "lacks valid effective-from camera_calibration" in deep.errors[0]


def test_calibration_cannot_be_borrowed_from_another_trajectory(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    streams = pq.read_table(root / "meta/streams.parquet").to_pylist()
    streams = [row for row in streams if row["modality"] != "hand"]
    streams.extend({**row, "trajectory_index": 1, "stream_id": f"other-{row['stream_id']}"}
                   for row in list(streams) if row["modality"] != "camera_calibration")
    # Only the second trajectory has calibration for otherwise identical bindings.
    next(row for row in streams if row["modality"] == "camera_calibration")["trajectory_index"] = 1
    report = validator.ValidationReport(str(root), "metadata")
    provenance = {row["provenance_id"]: row for row in pq.read_table(root / "meta/provenance.parquet").to_pylist()}
    validator._validate_streams(
        pa.Table.from_pylist(streams),
        {index: {"trajectory_id": f"trajectory-{index}"} for index in (0, 1)},
        provenance, validator.registered_schemas()["schemas"], report,
    )
    assert len(report.errors) == 1
    assert "trajectory-0" in report.errors[0]
    assert "requires nonempty camera_calibration" in report.errors[0]


def test_future_calibration_schema_remains_explicitly_unvalidated(tmp_path: Path) -> None:
    root = tmp_path / "wmdata"
    _build_dataset(root)
    path = root / "meta/streams.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[-1]["schema_id"] = "camera_calibration/pinhole@v99"
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors
    assert report.validation_status == "PASS_WITH_UNVALIDATED_STREAMS"
