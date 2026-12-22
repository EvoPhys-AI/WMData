from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return count


def path_token(trajectory_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", trajectory_id).strip("._")[:72] or "trajectory"
    return f"{stem}-{hashlib.sha256(trajectory_id.encode()).hexdigest()[:16]}"


def read_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    result: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("{"):
                value = json.loads(line)
                trajectory_id = value.get("trajectory_id") or value.get("video_name")
            else:
                trajectory_id = line.split("\t", 1)[0]
            if not isinstance(trajectory_id, str) or not trajectory_id:
                raise ValueError(f"invalid trajectory id line in {path}: {line[:120]}")
            result.add(trajectory_id)
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)


def _fraction(value: str) -> Fraction:
    parsed = Fraction(value)
    if parsed <= 0:
        raise ValueError(f"invalid positive fraction: {value}")
    return parsed


def derived_cfr_timestamps(count: int, fps: Fraction) -> list[int]:
    # Deterministic nearest-integer ns; this does not claim capture-clock truth.
    return [int((i * 1_000_000_000 * fps.denominator + fps.numerator // 2) // fps.numerator) for i in range(count)]


def probe_video(path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,time_base,avg_frame_rate,r_frame_rate:frame=pts,best_effort_timestamp,key_frame",
        "-of", "json", str(path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=600)
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {completed.stderr.strip()[-500:]}")
    value = json.loads(completed.stdout)
    streams = value.get("streams") or []
    frames = value.get("frames") or []
    if len(streams) != 1 or not frames:
        raise ValueError(f"expected one nonempty video stream: {path}")
    stream = streams[0]
    pts = [int(frame.get("pts", frame.get("best_effort_timestamp"))) for frame in frames]
    if len(set(pts)) != len(pts):
        raise ValueError(f"video frame PTS are not unique: {path}")
    if int(frames[0].get("key_frame", 0)) != 1:
        raise ValueError(f"video does not begin at a random-access keyframe: {path}")
    fps_text = stream.get("avg_frame_rate")
    if not fps_text or fps_text == "0/0":
        fps_text = stream.get("r_frame_rate")
    fps = _fraction(str(fps_text))
    time_base = _fraction(str(stream["time_base"]))
    return {
        "codec": str(stream["codec_name"]),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "pixel_format": str(stream["pix_fmt"]),
        "time_base_num": time_base.numerator,
        "time_base_den": time_base.denominator,
        "fps_num": fps.numerator,
        "fps_den": fps.denominator,
        "frame_pts": pts,
        "frame_count": len(pts),
    }


def pose9_rows(c2ws: Any) -> list[list[float] | None]:
    import numpy as np

    matrices = np.asarray(c2ws, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"camera transforms must be [N,4,4], got {matrices.shape}")
    rows: list[list[float] | None] = []
    for matrix in matrices:
        if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
            rows.append(None)
            continue
        rotation = matrix[:3, :3]
        if np.linalg.det(rotation) <= 0 or np.max(np.abs(rotation.T @ rotation - np.eye(3))) > 1e-2:
            rows.append(None)
            continue
        u, _, vt = np.linalg.svd(rotation)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        values = np.concatenate([matrix[:3, 3], rotation[:, 0], rotation[:, 1]]).astype(np.float32)
        rows.append(values.tolist())
    return rows


def source_ref(namespace: str, object_id: str, *, kind: str = "external_object", checksum: str | None = None) -> dict[str, Any]:
    return {"kind": kind, "namespace": namespace, "object_id": object_id, "checksum": checksum}


def provenance(origin: str, source_refs: list[dict[str, Any]], *, method_id: str | None = None,
               code_version: str | None = None, config_digest: str | None = None) -> dict[str, Any]:
    return {
        "origin": origin,
        "method_id": method_id,
        "code_version": code_version,
        "config_digest": config_digest,
        "source_refs": source_refs,
    }


def write_package(
    root: Path,
    *,
    base_dataset_id: str,
    dataset_version: str,
    trajectory_id: str,
    source_recording_id: str,
    rgb_source: Path,
    video: dict[str, Any],
    rgb_timestamps_ns: list[int],
    pose_timestamps_ns: list[int],
    pose_values: list[list[float] | None],
    calibration: dict[str, Any] | None,
    hands: dict[str, tuple[list[int], list[Any]]] | None,
    provenance_specs: dict[str, dict[str, Any]],
    deep_validate: bool = False,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from wmdata_standard.validator import validate_dataset

    if root.exists():
        raise FileExistsError(root)
    if len(rgb_timestamps_ns) != int(video["frame_count"]):
        raise ValueError("RGB timestamp count does not match probed video frames")
    if len(pose_timestamps_ns) != len(pose_values) or not pose_values:
        raise ValueError("camera pose stream is empty or timestamp-mismatched")
    if not any(value is not None for value in pose_values):
        raise ValueError("camera pose stream has no valid observations")

    root.mkdir(parents=True)
    (root / "meta").mkdir()
    (root / "data" / "rgb").mkdir(parents=True)
    (root / "data" / "camera_pose").mkdir(parents=True)
    token = path_token(trajectory_id)
    dataset_id = f"{base_dataset_id}-fragment-{hashlib.sha256(trajectory_id.encode()).hexdigest()[:16]}"
    (root / "dataset.json").write_text(json.dumps({
        "wmdata_version": "1.0",
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "storage_profile": "wmdata_base_storage_v1",
    }, sort_keys=True) + "\n", encoding="utf-8")

    rgb_path = root / "data" / "rgb" / "source.mp4"
    copy_file(rgb_source, rgb_path)
    pose_path = root / "data" / "camera_pose" / "pose.parquet"
    pose_type = pa.list_(pa.float32(), 9)
    pose_status = ["valid" if value is not None else "fail" for value in pose_values]
    pq.write_table(pa.table({
        "timestamp_ns": pa.array(pose_timestamps_ns, pa.int64()),
        "pose9": pa.array(pose_values, type=pose_type),
        "status": pa.array(pose_status, pa.string()),
        "fail_reason": pa.array([None if value is not None else "invalid_source_pose" for value in pose_values], pa.string()),
    }), pose_path, row_group_size=len(pose_values))

    streams: list[dict[str, Any]] = []
    provenances: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    extents: list[dict[str, Any]] = []
    camera_frame_id = "camera-primary"
    pixel_domain_id = "rgb-source-pixels"

    def add_provenance(name: str) -> str:
        spec = provenance_specs[name]
        prov_id = f"prov-{name}"
        provenances.append({"provenance_id": prov_id, **spec})
        return prov_id

    streams.append({
        "stream_id": "rgb", "trajectory_index": 0, "modality": "rgb", "schema_id": "rgb/frames@v1",
        "sample_count": len(rgb_timestamps_ns), "timestamp_origin": "derived_cfr", "provenance_id": add_provenance("rgb"),
        "camera_frame_id": camera_frame_id, "pixel_domain_id": pixel_domain_id, "side": None,
    })
    streams.append({
        "stream_id": "camera-pose", "trajectory_index": 0, "modality": "camera_pose", "schema_id": "camera_pose/pose9@v1",
        "sample_count": len(pose_values), "timestamp_origin": "derived_cfr", "provenance_id": add_provenance("pose"),
        "camera_frame_id": camera_frame_id, "pixel_domain_id": None, "side": None,
    })

    video_digest = sha256_file(rgb_path)
    files.append({
        "file_id": 0, "relative_path": "data/rgb/source.mp4", "storage_type": "video", "content_type": "rgb_video",
        "format_version": f"{video['codec']}_source_container_v1", "byte_size": rgb_path.stat().st_size,
        "checksum": f"sha256:{video_digest}", "video_codec": video["codec"], "video_width": video["width"],
        "video_height": video["height"], "video_pixel_format": video["pixel_format"],
        "video_time_base_num": video["time_base_num"], "video_time_base_den": video["time_base_den"], "video_gop_size": None,
    })
    files.append({
        "file_id": 1, "relative_path": "data/camera_pose/pose.parquet", "storage_type": "parquet", "content_type": "camera_pose",
        "format_version": "parquet_aligned_v1", "byte_size": pose_path.stat().st_size, "checksum": f"sha256:{sha256_file(pose_path)}",
        "video_codec": None, "video_width": None, "video_height": None, "video_pixel_format": None,
        "video_time_base_num": None, "video_time_base_den": None, "video_gop_size": None,
    })
    extents.extend([
        {"stream_id": "rgb", "logical_sample_start": 0, "logical_sample_count": len(rgb_timestamps_ns), "file_id": 0,
         "row_group_id": None, "row_offset_in_group": None, "video_pts_start": video["frame_pts"][0],
         "video_frame_pts": video["frame_pts"], "video_timestamp_ns": rgb_timestamps_ns},
        {"stream_id": "camera-pose", "logical_sample_start": 0, "logical_sample_count": len(pose_values), "file_id": 1,
         "row_group_id": 0, "row_offset_in_group": None, "video_pts_start": None,
         "video_frame_pts": None, "video_timestamp_ns": None},
    ])

    next_file_id = 2
    if calibration is not None:
        (root / "data" / "camera_calibration").mkdir()
        cal_path = root / "data" / "camera_calibration" / "pinhole.parquet"
        pq.write_table(pa.table({
            "timestamp_ns": pa.array([0], pa.int64()), "image_width": pa.array([int(calibration["image_width"])], pa.int32()),
            "image_height": pa.array([int(calibration["image_height"])], pa.int32()), "fx": pa.array([float(calibration["fx"])], pa.float64()),
            "fy": pa.array([float(calibration["fy"])], pa.float64()), "cx": pa.array([float(calibration["cx"])], pa.float64()),
            "cy": pa.array([float(calibration["cy"])], pa.float64()), "status": pa.array(["valid"], pa.string()),
            "fail_reason": pa.array([None], pa.string()),
        }), cal_path, row_group_size=1)
        streams.append({
            "stream_id": "calibration", "trajectory_index": 0, "modality": "camera_calibration",
            "schema_id": "camera_calibration/pinhole@v1", "sample_count": 1, "timestamp_origin": "trajectory_anchor",
            "provenance_id": add_provenance("calibration"), "camera_frame_id": camera_frame_id,
            "pixel_domain_id": pixel_domain_id, "side": None,
        })
        files.append({
            "file_id": next_file_id, "relative_path": "data/camera_calibration/pinhole.parquet", "storage_type": "parquet",
            "content_type": "camera_calibration", "format_version": "parquet_aligned_v1", "byte_size": cal_path.stat().st_size,
            "checksum": f"sha256:{sha256_file(cal_path)}", "video_codec": None, "video_width": None, "video_height": None,
            "video_pixel_format": None, "video_time_base_num": None, "video_time_base_den": None, "video_gop_size": None,
        })
        extents.append({"stream_id": "calibration", "logical_sample_start": 0, "logical_sample_count": 1,
                        "file_id": next_file_id, "row_group_id": 0, "row_offset_in_group": None,
                        "video_pts_start": None, "video_frame_pts": None, "video_timestamp_ns": None})
        next_file_id += 1

    for side, (timestamps, values) in sorted((hands or {}).items()):
        if side not in {"left", "right"} or len(timestamps) != len(values) or not values:
            raise ValueError(f"invalid {side} hand stream")
        (root / "data" / "hand").mkdir(exist_ok=True)
        hand_path = root / "data" / "hand" / f"{side}.parquet"
        # Parquet cannot encode a null parent FixedSizeList with non-zero
        # length.  The registered schema permits a nullable observation and
        # the validator enforces length 21 on every valid row, so keep xyz
        # fixed and use a nullable variable outer list for fail/null rows.
        hand_type = pa.list_(pa.list_(pa.float32(), 3))
        status = ["valid" if value is not None else "fail" for value in values]
        pq.write_table(pa.table({
            "timestamp_ns": pa.array(timestamps, pa.int64()), "positions_ref": pa.array(values, type=hand_type),
            "status": pa.array(status, pa.string()),
            "fail_reason": pa.array([None if value is not None else "invalid_source_hand" for value in values], pa.string()),
        }), hand_path, row_group_size=len(values))
        stream_id = f"hand-{side}"
        streams.append({
            "stream_id": stream_id, "trajectory_index": 0, "modality": "hand", "schema_id": "hand/landmarks21@v1",
            "sample_count": len(values), "timestamp_origin": "derived_cfr", "provenance_id": add_provenance(stream_id),
            "camera_frame_id": None, "pixel_domain_id": None, "side": side,
        })
        files.append({
            "file_id": next_file_id, "relative_path": f"data/hand/{side}.parquet", "storage_type": "parquet",
            "content_type": "hand_landmarks", "format_version": "parquet_aligned_v1", "byte_size": hand_path.stat().st_size,
            "checksum": f"sha256:{sha256_file(hand_path)}", "video_codec": None, "video_width": None, "video_height": None,
            "video_pixel_format": None, "video_time_base_num": None, "video_time_base_den": None, "video_gop_size": None,
        })
        extents.append({"stream_id": stream_id, "logical_sample_start": 0, "logical_sample_count": len(values),
                        "file_id": next_file_id, "row_group_id": 0, "row_offset_in_group": None,
                        "video_pts_start": None, "video_frame_pts": None, "video_timestamp_ns": None})
        next_file_id += 1

    partial = any(value is None for value in pose_values) or any(value is None for _, values in (hands or {}).values() for value in values)
    pq.write_table(pa.Table.from_pylist([{
        "trajectory_index": 0, "trajectory_id": trajectory_id, "status": "partial" if partial else "ready",
        "source_recording_id": source_recording_id, "parent_recording_id": None, "participant_group_id": None,
    }]), root / "meta" / "trajectories.parquet")
    pq.write_table(pa.Table.from_pylist(streams), root / "meta" / "streams.parquet")
    pq.write_table(pa.Table.from_pylist(provenances), root / "meta" / "provenance.parquet")
    pq.write_table(pa.Table.from_pylist(files), root / "meta" / "files.parquet")
    pq.write_table(pa.Table.from_pylist(extents), root / "meta" / "extents.parquet")

    report = validate_dataset(root, deep=deep_validate)
    if not report.ok:
        raise ValueError("WMData validation failed: " + " | ".join(report.errors[:12]))
    return {
        "dataset_id": dataset_id, "trajectory_id": trajectory_id, "trajectory_token": token,
        "trajectory_status": "partial" if partial else "ready", "stream_count": len(streams),
        "rgb_samples": len(rgb_timestamps_ns), "pose_samples": len(pose_values),
        "hand_streams": len(hands or {}), "validation": report.to_dict(),
    }
