#!/usr/bin/env python3
"""Inventory and shardable HoloAssist -> WMData trajectory conversion.

The adapter intentionally publishes one atomic, validator-compatible WMData
fragment per source recording.  A later release assembly step may pool the
fragment objects without changing trajectory or stream semantics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ADAPTER_VERSION = "holoassist-scale-adapter@v1"
def _default_raw_root() -> Path:
    return Path(
        os.environ.get("WMDATA_HOLOASSIST_RAW_ROOT", "./data/raw/holoassist")
    )


def _default_context_root() -> Path:
    return Path(
        os.environ.get(
            "WMDATA_HOLOASSIST_CONTEXT_ROOT", "./data/raw/holoassist_context"
        )
    )


DEFAULT_RAW_ROOT = _default_raw_root()
DEFAULT_CONTEXT_ROOT = _default_context_root()
CONTEXT_C2W_BASIS = np.asarray(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
CONTEXT_TO_OPTICAL = np.linalg.inv(CONTEXT_C2W_BASIS)
POSE_SYNC_TO_OPTICAL = np.asarray(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
HOLO_26_TO_21 = np.asarray(
    [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25],
    dtype=np.int64,
)
VIDEO_FIELDS = (
    "video_codec",
    "video_width",
    "video_height",
    "video_pixel_format",
    "video_time_base_num",
    "video_time_base_den",
    "video_gop_size",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def opaque_id(namespace: str, value: str) -> str:
    digest = hashlib.sha256(
        f"wmdata-v1-final:{namespace}:{value}".encode("utf-8")
    ).hexdigest()
    return f"id-{digest[:24]}"


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    with temporary.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression="zstd",
        version="2.6",
        row_group_size=max(1, table.num_rows),
    )


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "1.0"}:
        return True
    if normalized in {"false", "0", "0.0"}:
        return False
    return bool(int(float(normalized)))


def validate_c2ws(name: str, matrices: np.ndarray) -> np.ndarray:
    values = np.asarray(matrices, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (4, 4):
        raise ValueError(f"{name}: camera pose array must have shape [N,4,4]")
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: camera pose contains non-finite values")
    if not np.allclose(values[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError(f"{name}: invalid homogeneous row")
    rotations = values[:, :3, :3]
    orth = float(
        np.max(np.abs(np.swapaxes(rotations, 1, 2) @ rotations - np.eye(3)))
    )
    determinants = np.linalg.det(rotations)
    if orth > 5e-3 or not np.allclose(determinants, 1.0, atol=5e-3):
        raise ValueError(
            f"{name}: camera rotations are not proper SO(3): "
            f"orth={orth}, det={determinants.min()}..{determinants.max()}"
        )
    normalized = values.copy()
    for index, rotation in enumerate(rotations):
        left, _, right = np.linalg.svd(rotation)
        result = left @ right
        if np.linalg.det(result) < 0:
            left[:, -1] *= -1
            result = left @ right
        normalized[index, :3, :3] = result
    return normalized


def pose9_rows(matrices: np.ndarray) -> list[list[float]]:
    values = np.asarray(matrices, dtype=np.float64)
    return np.concatenate(
        [values[:, :3, 3], values[:, :3, 0], values[:, :3, 1]], axis=1
    ).astype(np.float32).tolist()


def _run_json(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def probe_video(path: Path, ffprobe: str) -> dict[str, Any]:
    payload = _run_json(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_frames",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,time_base:"
            "frame=pts,best_effort_timestamp,key_frame",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = payload.get("streams", [])
    frames = payload.get("frames", [])
    if len(streams) != 1 or not frames:
        raise ValueError(f"{path}: expected one non-empty video stream")
    stream = streams[0]
    pts = [
        int(frame.get("pts", frame.get("best_effort_timestamp"))) for frame in frames
    ]
    if any(right <= left for left, right in zip(pts, pts[1:])):
        raise ValueError(f"{path}: video PTS is not strictly increasing")
    keyframes = [
        index for index, frame in enumerate(frames) if int(frame.get("key_frame", 0))
    ]
    if not keyframes or keyframes[0] != 0:
        raise ValueError(f"{path}: first frame is not random-access")
    numerator, denominator = map(int, stream["time_base"].split("/"))
    timestamps_ns = [
        ((point - pts[0]) * numerator * 1_000_000_000 + denominator // 2)
        // denominator
        for point in pts
    ]
    gop_gaps = [b - a for a, b in zip(keyframes, keyframes[1:])]
    gop_size = max([len(frames) - keyframes[-1], *gop_gaps])
    return {
        "frame_count": len(frames),
        "video_codec": str(stream["codec_name"]),
        "video_width": int(stream["width"]),
        "video_height": int(stream["height"]),
        "video_pixel_format": str(stream["pix_fmt"]),
        "video_time_base_num": numerator,
        "video_time_base_den": denominator,
        "video_gop_size": int(gop_size),
        "video_pts_start": pts[0],
        "video_frame_pts": pts,
        "video_timestamp_ns": timestamps_ns,
    }


def _resolve_export_rgb(export: Path) -> Path:
    for name in ("Video_compress.mp4", "Video_pitchshift.mp4"):
        candidate = export / name
        if candidate.is_file():
            return candidate
    return export / "Video_compress.mp4"


def inventory_rows(
    raw_root: Path,
    context_root: Path | None = None,
    *,
    expected_recordings: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if context_root is not None and context_root.exists():
        json_root = context_root / "jsons"
        video_root = context_root / "videos"
        if not json_root.is_dir() or not video_root.is_dir():
            raise FileNotFoundError(
                f"full HoloAssist context is incomplete: {context_root}"
            )
        json_ids = {path.stem for path in json_root.glob("*.json")}
        video_ids = {path.stem for path in video_root.glob("*.mp4")}
        if json_ids != video_ids:
            raise ValueError(
                f"full context JSON/video identity mismatch: "
                f"json_only={len(json_ids-video_ids)}, video_only={len(video_ids-json_ids)}"
            )
        for source_id in sorted(json_ids):
            export = raw_root / source_id / "Export_py"
            required = {
                "rgb": _resolve_export_rgb(export),
                "pose_sync": export / "Video" / "Pose_sync.txt",
                "video_timing": export / "Video" / "VideoMp4Timing.txt",
                "intrinsics": export / "Video" / "Intrinsics.txt",
                "left_hand": export / "Hands" / "Left_sync.txt",
                "right_hand": export / "Hands" / "Right_sync.txt",
                "context_json": json_root / f"{source_id}.json",
            }
            missing = sorted(
                name for name, path in required.items() if not path.is_file()
            )
            trajectory_id = opaque_id("holoassist-trajectory", source_id)
            rows.append(
                {
                    "inventory_schema": "holoassist.trajectory_inventory@v1",
                    "trajectory_id": trajectory_id,
                    "source_recording_id": source_id,
                    "source_regime_id": "holoassist-extracted-context-v2",
                    "eligible": not missing,
                    "exclusion_reason": None
                    if not missing
                    else "missing_required_source",
                    "missing": missing,
                    "source_locator": {
                        name: str(path) for name, path in sorted(required.items())
                    },
                }
            )
    else:
        if not raw_root.is_dir():
            raise FileNotFoundError(f"HoloAssist raw root does not exist: {raw_root}")
        exports = sorted(
            child / "Export_py"
            for child in raw_root.iterdir()
            if child.is_dir()
            and not child.name.startswith(".")
            and (child / "Export_py").is_dir()
        )
        if not exports and (raw_root / "Export_py").is_dir():
            exports = [raw_root / "Export_py"]
        if not exports:
            raise FileNotFoundError(
                f"no HoloAssist Export_py recordings found under {raw_root}"
            )
        for export in exports:
            source_id = export.parent.name
            required = {
                "rgb": _resolve_export_rgb(export),
                "pose_sync": export / "Video" / "Pose_sync.txt",
                "video_timing": export / "Video" / "VideoMp4Timing.txt",
                "intrinsics": export / "Video" / "Intrinsics.txt",
                "left_hand": export / "Hands" / "Left_sync.txt",
                "right_hand": export / "Hands" / "Right_sync.txt",
            }
            missing = sorted(
                name for name, path in required.items() if not path.is_file()
            )
            trajectory_id = opaque_id("holoassist-trajectory", source_id)
            rows.append(
                {
                    "inventory_schema": "holoassist.trajectory_inventory@v1",
                    "trajectory_id": trajectory_id,
                    "source_recording_id": source_id,
                    "source_regime_id": "holoassist-raw-export-py-v1",
                    "eligible": not missing,
                    "exclusion_reason": None
                    if not missing
                    else "missing_required_source",
                    "missing": missing,
                    "source_locator": {
                        name: str(path) for name, path in sorted(required.items())
                    },
                }
            )
    if expected_recordings > 0 and len(rows) != expected_recordings:
        raise ValueError(
            f"HoloAssist inventory expected {expected_recordings} recordings, found {len(rows)}"
        )
    return rows


def prepare_camera(context_json: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    payload = json.loads(context_json.read_text(encoding="utf-8"))
    metadata = payload.get("_meta") or {}
    required_contract = {
        "position_unit_in_json": "centimeter",
        "segmentation_mode": "none_one_recording_one_scene",
        "pose_sync_interpretation": "pose_as_c2w",
    }
    for key, expected in required_contract.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"context contract changed: {key}={metadata.get(key)!r}, expected {expected!r}"
            )
    context_c2ws = np.asarray(payload["c2ws"], dtype=np.float64)
    if context_c2ws.ndim != 3 or context_c2ws.shape[1:] != (4, 4):
        raise ValueError("context c2ws has unexpected shape")
    reference = validate_c2ws(
        "holoassist-reference", context_c2ws @ CONTEXT_TO_OPTICAL
    )
    actor = payload.get("CineCameraActor")
    if not isinstance(actor, dict) or len(actor) != len(reference):
        raise ValueError("context CineCameraActor timeline is missing")
    ticks = np.asarray(
        [int(actor[str(index)]["timestamp_ns"]) for index in range(len(reference))],
        dtype=np.int64,
    )
    timestamps = (ticks - ticks[0]) * 100
    if np.any(np.diff(timestamps) < 0):
        raise ValueError("camera timeline is non-monotonic")
    actor_m = np.asarray(
        [actor[str(index)]["position"] for index in range(len(reference))],
        dtype=np.float64,
    ) / 100.0
    if not np.allclose(actor_m, reference[:, :3, 3], atol=1e-9):
        raise ValueError("context actor centimetre-to-metre closure failed")
    return reference, timestamps, int(ticks[0]), int(ticks[-1])


def _parse_timing_ticks(
    video_timing_path: Path, pose_ticks: list[int]
) -> np.ndarray:
    lines = [
        line
        for line in video_timing_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{video_timing_path}: empty video timing file")
    rows = [
        line.split("\t") if "\t" in line else line.split() for line in lines
    ]
    if all(len(parts) == 1 for parts in rows):
        return np.asarray([int(parts[0]) for parts in rows], dtype=np.int64)
    if any(len(parts) < 2 for parts in rows):
        raise ValueError(f"{video_timing_path}: inconsistent timing columns")
    col1 = [int(parts[1]) for parts in rows]
    try:
        col0 = [int(parts[0]) for parts in rows]
    except ValueError:
        return np.asarray(col1, dtype=np.int64)
    count = len(rows)
    if (
        col1 == list(range(count)) or (count > 1 and col1 == list(range(1, count + 1)))
    ) and col0[0] > count:
        return np.asarray(col0, dtype=np.int64)
    if len(pose_ticks) == count and col0 == pose_ticks and col1 != pose_ticks:
        return np.asarray(col0, dtype=np.int64)
    return np.asarray(col1, dtype=np.int64)


def prepare_raw_camera(
    pose_sync_path: Path, video_timing_path: Path
) -> tuple[np.ndarray, np.ndarray, int, int]:
    lines = [
        line
        for line in pose_sync_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{pose_sync_path}: empty pose sync file")
    pose_ticks: list[int] = []
    matrices: list[np.ndarray] = []
    for line in lines:
        fields = line.split("\t") if "\t" in line else line.split()
        prefix = len(fields) - 16
        if prefix < 1:
            raise ValueError(f"{pose_sync_path}: unrecognized pose row")
        tick = int(fields[1]) if prefix >= 2 else int(fields[0])
        pose_ticks.append(tick)
        matrices.append(
            np.asarray(fields[prefix : prefix + 16], dtype=np.float64).reshape(4, 4)
        )
    raw_c2ws = np.stack(matrices, axis=0)
    reference = validate_c2ws(
        "holoassist-reference", raw_c2ws @ POSE_SYNC_TO_OPTICAL
    )
    ticks = _parse_timing_ticks(video_timing_path, pose_ticks)
    if len(ticks) != len(reference):
        raise ValueError(
            f"VideoMp4Timing/Pose_sync count mismatch: {len(ticks)} != {len(reference)}"
        )
    timestamps = (ticks - ticks[0]) * 100
    if np.any(np.diff(timestamps) < 0):
        raise ValueError("camera timeline is non-monotonic")
    return reference, timestamps, int(ticks[0]), int(ticks[-1])


def prepare_hand(
    path: Path, camera_start_tick: int, camera_end_tick: int
) -> tuple[np.ndarray, list[Any], list[str], list[str | None]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    timestamps: list[int] = []
    positions: list[Any] = []
    statuses: list[str] = []
    reasons: list[str | None] = []
    seen: set[int] = set()
    previous: int | None = None
    tail = 1 + 26 * 16 + 26 + 26
    for line in lines:
        fields = line.split("\t")
        prefix = len(fields) - tail
        if prefix < 2:
            raise ValueError(f"{path}: unrecognized hand row")
        tick = int(fields[1])
        if not camera_start_tick <= tick <= camera_end_tick:
            continue
        if previous is not None and tick < previous:
            raise ValueError(f"{path}: hand timeline is non-monotonic")
        previous = tick
        if tick in seen:
            continue
        seen.add(tick)
        active = parse_bool(fields[prefix])
        matrix_start = prefix + 1
        matrices = np.asarray(
            fields[matrix_start : matrix_start + 26 * 16], dtype=np.float64
        ).reshape(26, 4, 4)
        valid_start = matrix_start + 26 * 16
        valid = np.asarray(
            [parse_bool(value) for value in fields[valid_start : valid_start + 26]],
            dtype=bool,
        )
        tracked = np.asarray(
            [
                parse_bool(value)
                for value in fields[valid_start + 26 : valid_start + 52]
            ],
            dtype=bool,
        )
        mapped = matrices[HOLO_26_TO_21, :3, 3]
        ok = (
            active
            and bool(valid[HOLO_26_TO_21].all())
            and bool(tracked[HOLO_26_TO_21].all())
            and bool(np.isfinite(mapped).all())
        )
        timestamps.append((tick - camera_start_tick) * 100)
        positions.append(mapped.astype(np.float32).tolist() if ok else None)
        statuses.append("valid" if ok else "fail")
        reasons.append(None if ok else "source_invalid")
    time_array = np.asarray(timestamps, dtype=np.int64)
    if not len(time_array) or time_array[0] < 0 or np.any(np.diff(time_array) <= 0):
        raise ValueError(f"{path}: no valid hand timeline")
    return time_array, positions, statuses, reasons


def fit_pinhole(intrinsics_path: Path, width: int, height: int) -> dict[str, Any]:
    tokens = intrinsics_path.read_text(encoding="utf-8").split()
    if len(tokens) != 25:
        raise ValueError(f"{intrinsics_path}: expected 25 numeric tokens")
    values = np.asarray([float(token) for token in tokens], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{intrinsics_path}: non-finite intrinsics")
    if not np.allclose(values[6:9], [0.0, 0.0, 1.0], atol=0.0):
        raise ValueError(f"{intrinsics_path}: K bottom row changed")
    if not np.array_equal(values[9:17], np.zeros(8)):
        raise ValueError(f"{intrinsics_path}: non-zero distortion is a new Source Regime")
    source_width, source_height = int(values[-2]), int(values[-1])
    if (source_width, source_height) != (896, 504):
        raise ValueError(
            f"{intrinsics_path}: unexpected calibration domain "
            f"{source_width}x{source_height}"
        )
    scale_x = width / source_width
    scale_y = height / source_height
    return {
        "image_width": width,
        "image_height": height,
        "fx": float(values[0] * scale_x),
        "fy": float(values[4] * scale_y),
        "cx": float(values[2] * scale_x),
        "cy": float(values[5] * scale_y),
        "source_width": source_width,
        "source_height": source_height,
        "source_profile_sha256": sha256_file(intrinsics_path),
    }


def stream_row(
    stream_id: str,
    modality: str,
    schema_id: str,
    sample_count: int,
    timestamp_origin: str,
    provenance_id: str,
    *,
    camera_frame_id: str | None = None,
    pixel_domain_id: str | None = None,
    side: str | None = None,
) -> dict[str, Any]:
    return {
        "stream_id": stream_id,
        "trajectory_index": 0,
        "modality": modality,
        "schema_id": schema_id,
        "sample_count": sample_count,
        "timestamp_origin": timestamp_origin,
        "provenance_id": provenance_id,
        "camera_frame_id": camera_frame_id,
        "pixel_domain_id": pixel_domain_id,
        "side": side,
    }


def source_ref(namespace: str, object_id: str, path: Path) -> list[dict[str, Any]]:
    return [
        {
            "kind": "external_object",
            "namespace": namespace,
            "object_id": object_id,
            "checksum": f"sha256:{sha256_file(path)}",
        }
    ]


def provenance_row(
    provenance_id: str,
    origin: str,
    method_id: str,
    refs: list[dict[str, Any]],
    *,
    code_version: str | None = None,
    config_digest: str | None = None,
) -> dict[str, Any]:
    return {
        "provenance_id": provenance_id,
        "origin": origin,
        "method_id": method_id,
        "code_version": code_version,
        "config_digest": config_digest,
        "source_refs": refs,
    }


def file_row(
    file_id: int,
    root: Path,
    relative_path: str,
    storage_type: str,
    content_type: str,
    format_version: str,
    video: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = root / relative_path
    row: dict[str, Any] = {
        "file_id": file_id,
        "relative_path": relative_path,
        "storage_type": storage_type,
        "content_type": content_type,
        "format_version": format_version,
        "byte_size": path.stat().st_size,
        "checksum": f"sha256:{sha256_file(path)}",
    }
    row.update({field: None for field in VIDEO_FIELDS})
    if video is not None:
        row.update({field: video[field] for field in VIDEO_FIELDS})
    return row


def parquet_extent(stream_id: str, file_id: int, count: int) -> dict[str, Any]:
    return {
        "stream_id": stream_id,
        "logical_sample_start": 0,
        "logical_sample_count": count,
        "file_id": file_id,
        "row_group_id": 0,
        "row_offset_in_group": None,
        "video_pts_start": None,
        "video_frame_pts": None,
        "video_timestamp_ns": None,
    }


def video_extent(stream_id: str, file_id: int, video: dict[str, Any]) -> dict[str, Any]:
    return {
        "stream_id": stream_id,
        "logical_sample_start": 0,
        "logical_sample_count": video["frame_count"],
        "file_id": file_id,
        "row_group_id": None,
        "row_offset_in_group": None,
        "video_pts_start": video["video_pts_start"],
        "video_frame_pts": video["video_frame_pts"],
        "video_timestamp_ns": video["video_timestamp_ns"],
    }


def optional_validate(root: Path, standard_root: Path | None = None) -> dict[str, Any]:
    """Validate with the installed Standard; the legacy path argument is ignored."""
    from wmdata_standard.validator import validate_dataset

    report = validate_dataset(root, deep=False)
    value = report.to_dict()
    if not report.ok:
        raise ValueError(f"WMData validator failed: {value}")
    return value


def build_fragment(
    entry: dict[str, Any],
    build_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    source_id = entry["source_recording_id"]
    paths = {name: Path(path) for name, path in entry["source_locator"].items()}
    video = probe_video(paths["rgb"], args.ffprobe)
    if "context_json" in paths:
        camera, camera_timestamps, start_tick, end_tick = prepare_camera(
            paths["context_json"]
        )
        camera_refs = source_ref(
            "holoassist-full-context", f"{source_id}.json", paths["context_json"]
        )
    else:
        camera, camera_timestamps, start_tick, end_tick = prepare_raw_camera(
            paths["pose_sync"], paths["video_timing"]
        )
        camera_refs = [
            *source_ref(
                "holoassist-extracted",
                f"{source_id}/Video/Pose_sync.txt",
                paths["pose_sync"],
            ),
            *source_ref(
                "holoassist-extracted",
                f"{source_id}/Video/VideoMp4Timing.txt",
                paths["video_timing"],
            ),
        ]
    if video["frame_count"] != len(camera):
        raise ValueError(
            f"RGB/camera count mismatch: {video['frame_count']} != {len(camera)}"
        )
    left = prepare_hand(paths["left_hand"], start_tick, end_tick)
    right = prepare_hand(paths["right_hand"], start_tick, end_tick)
    calibration = fit_pinhole(
        paths["intrinsics"], video["video_width"], video["video_height"]
    )

    (build_root / "meta").mkdir(parents=True)
    rgb_target = build_root / "data" / "rgb" / "video.mp4"
    rgb_target.parent.mkdir(parents=True)
    shutil.copy2(paths["rgb"], rgb_target)
    pose_path = build_root / "data" / "camera_pose" / "camera.parquet"
    calibration_path = (
        build_root / "data" / "camera_calibration" / "camera.parquet"
    )
    hand_paths = {
        "left": build_root / "data" / "hand" / "left_landmarks21.parquet",
        "right": build_root / "data" / "hand" / "right_landmarks21.parquet",
    }
    pose_schema = pa.schema(
        [
            pa.field("timestamp_ns", pa.int64(), False),
            pa.field("pose9", pa.list_(pa.float32(), 9), False),
            pa.field("status", pa.string(), False),
            pa.field("fail_reason", pa.string(), True),
        ]
    )
    write_parquet(
        pose_path,
        pa.Table.from_arrays(
            [
                pa.array(camera_timestamps, type=pa.int64()),
                pa.array(pose9_rows(camera), type=pa.list_(pa.float32(), 9)),
                pa.array(["valid"] * len(camera), type=pa.string()),
                pa.array([None] * len(camera), type=pa.string()),
            ],
            schema=pose_schema,
        ),
    )
    write_parquet(
        calibration_path,
        pa.table(
            {
                "timestamp_ns": pa.array([0], type=pa.int64()),
                "image_width": pa.array([calibration["image_width"]], type=pa.int32()),
                "image_height": pa.array([calibration["image_height"]], type=pa.int32()),
                "fx": pa.array([calibration["fx"]], type=pa.float64()),
                "fy": pa.array([calibration["fy"]], type=pa.float64()),
                "cx": pa.array([calibration["cx"]], type=pa.float64()),
                "cy": pa.array([calibration["cy"]], type=pa.float64()),
                "status": pa.array(["valid"], type=pa.string()),
                "fail_reason": pa.array([None], type=pa.string()),
            }
        ),
    )
    hand_results: dict[str, dict[str, int]] = {}
    for side, prepared in (("left", left), ("right", right)):
        timestamps, positions, statuses, reasons = prepared
        write_parquet(
            hand_paths[side],
            pa.table(
                {
                    "timestamp_ns": pa.array(timestamps, type=pa.int64()),
                    # Variable-list physical storage preserves a true outer null.
                    "positions_ref": pa.array(
                        positions, type=pa.list_(pa.list_(pa.float32()))
                    ),
                    "status": pa.array(statuses, type=pa.string()),
                    "fail_reason": pa.array(reasons, type=pa.string()),
                }
            ),
        )
        hand_results[side] = {
            "sample_count": len(timestamps),
            "valid": statuses.count("valid"),
            "fail": statuses.count("fail"),
        }

    camera_frame_id = opaque_id("holoassist-camera", source_id)
    pixel_domain_id = opaque_id("holoassist-pixel", source_id)
    fit_contract = {
        "method_id": "evophys/calibration_source_contract_fit@v1",
        "fit_scope": "source_parameter_fit",
        "source_domain": [calibration["source_width"], calibration["source_height"]],
        "target_domain": [calibration["image_width"], calibration["image_height"]],
        "mapping": "fx,cx scale by target_width/source_width; fy,cy analogously",
        "assigned_schema": "camera_calibration/pinhole@v1",
    }
    provenance = [
        provenance_row(
            "prov-rgb",
            "exact_conversion",
            "evophys/holoassist_source_mp4_copy@v1",
            source_ref(
                "holoassist-extracted",
                f"{source_id}/{paths['rgb'].name}",
                paths["rgb"],
            ),
        ),
        provenance_row(
            "prov-camera",
            "exact_conversion",
            "evophys/holoassist_camera_reference_frame@v1",
            camera_refs,
        ),
        provenance_row(
            "prov-calibration",
            "fitted",
            "evophys/calibration_source_contract_fit@v1",
            source_ref("holoassist-extracted", f"{source_id}/Intrinsics.txt", paths["intrinsics"]),
            code_version=ADAPTER_VERSION,
            config_digest=digest_json(fit_contract),
        ),
        provenance_row(
            "prov-hand-left",
            "exact_conversion",
            "evophys/holoassist_hand_landmarks21_reference_frame@v1",
            source_ref("holoassist-extracted", f"{source_id}/Hands/Left_sync.txt", paths["left_hand"]),
        ),
        provenance_row(
            "prov-hand-right",
            "exact_conversion",
            "evophys/holoassist_hand_landmarks21_reference_frame@v1",
            source_ref("holoassist-extracted", f"{source_id}/Hands/Right_sync.txt", paths["right_hand"]),
        ),
    ]
    streams = [
        stream_row(
            "rgb-camera",
            "rgb",
            "rgb/frames@v1",
            video["frame_count"],
            "container_pts",
            "prov-rgb",
            camera_frame_id=camera_frame_id,
            pixel_domain_id=pixel_domain_id,
        ),
        stream_row(
            "pose-camera",
            "camera_pose",
            "camera_pose/pose9@v1",
            len(camera_timestamps),
            "synchronized_capture",
            "prov-camera",
            camera_frame_id=camera_frame_id,
        ),
        stream_row(
            "calibration-camera",
            "camera_calibration",
            "camera_calibration/pinhole@v1",
            1,
            "trajectory_anchor",
            "prov-calibration",
            camera_frame_id=camera_frame_id,
            pixel_domain_id=pixel_domain_id,
        ),
        stream_row(
            "hand-left-landmarks21",
            "hand",
            "hand/landmarks21@v1",
            hand_results["left"]["sample_count"],
            "synchronized_capture",
            "prov-hand-left",
            side="left",
        ),
        stream_row(
            "hand-right-landmarks21",
            "hand",
            "hand/landmarks21@v1",
            hand_results["right"]["sample_count"],
            "synchronized_capture",
            "prov-hand-right",
            side="right",
        ),
    ]
    files: list[dict[str, Any]] = []
    extents: list[dict[str, Any]] = []
    files.append(
        file_row(
            1,
            build_root,
            "data/rgb/video.mp4",
            "video",
            "rgb_video",
            "holoassist_source_mp4_v1",
            video,
        )
    )
    extents.append(video_extent("rgb-camera", 1, video))
    parquet_objects = [
        ("pose-camera", pose_path, "camera_pose", len(camera_timestamps)),
        ("calibration-camera", calibration_path, "camera_calibration", 1),
        (
            "hand-left-landmarks21",
            hand_paths["left"],
            "hand_landmarks",
            hand_results["left"]["sample_count"],
        ),
        (
            "hand-right-landmarks21",
            hand_paths["right"],
            "hand_landmarks",
            hand_results["right"]["sample_count"],
        ),
    ]
    for file_id, (stream_id, path, content_type, count) in enumerate(
        parquet_objects, start=2
    ):
        relative = path.relative_to(build_root).as_posix()
        files.append(
            file_row(
                file_id,
                build_root,
                relative,
                "parquet",
                content_type,
                "parquet_aligned_v1",
            )
        )
        extents.append(parquet_extent(stream_id, file_id, count))

    atomic_json(
        build_root / "dataset.json",
        {
            "wmdata_version": "1.0",
            "dataset_id": args.dataset_id,
            "dataset_version": args.dataset_version,
            "storage_profile": "wmdata_base_storage_v1",
        },
    )
    write_parquet(
        build_root / "meta" / "trajectories.parquet",
        pa.Table.from_pylist(
            [
                {
                    "trajectory_index": 0,
                    "trajectory_id": entry["trajectory_id"],
                    "status": "ready",
                    "source_recording_id": source_id,
                    "parent_recording_id": None,
                    "participant_group_id": None,
                }
            ]
        ),
    )
    write_parquet(build_root / "meta" / "streams.parquet", pa.Table.from_pylist(streams))
    write_parquet(
        build_root / "meta" / "provenance.parquet", pa.Table.from_pylist(provenance)
    )
    write_parquet(build_root / "meta" / "files.parquet", pa.Table.from_pylist(files))
    write_parquet(build_root / "meta" / "extents.parquet", pa.Table.from_pylist(extents))
    validation = optional_validate(build_root, args.standard_root)
    return {
        "receipt_schema": "holoassist.wmdata_fragment_receipt@v1",
        "adapter_version": ADAPTER_VERSION,
        "trajectory_id": entry["trajectory_id"],
        "source_recording_id": source_id,
        "reference_frame": "right-handed metric reference frame; stable; no rebasing",
        "rgb": {
            "sample_count": video["frame_count"],
            "dimensions": [video["video_width"], video["video_height"]],
            "codec": video["video_codec"],
        },
        "camera_pose": {"sample_count": len(camera_timestamps)},
        "hand": hand_results,
        "calibration": {
            **calibration,
            "origin": "fitted",
            "fit_scope": "source_parameter_fit",
            "fit_method_id": "evophys/calibration_source_contract_fit@v1",
            "config_digest": digest_json(fit_contract),
        },
        "validator": validation,
        "enrichment": {"wilor": False, "blur_processing": False, "wrist": False},
    }


def marker_path(output_root: Path, state: str, trajectory_id: str) -> Path:
    return output_root / "markers" / state / f"{trajectory_id}.json"


def process_entry(entry: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    trajectory_id = entry["trajectory_id"]
    output_root = args.output_root.resolve()
    final = output_root / "trajectories" / trajectory_id
    complete = marker_path(output_root, "complete", trajectory_id)
    quarantine = marker_path(output_root, "quarantine", trajectory_id)
    if final.is_dir():
        if not complete.exists():
            atomic_json(
                complete,
                {
                    "marker_schema": "wmdata.trajectory_completion@v1",
                    "trajectory_id": trajectory_id,
                    "state": "complete",
                    "output": str(final),
                    "recovered_existing_atomic_output": True,
                },
            )
        return {"trajectory_id": trajectory_id, "state": "skipped_complete"}
    if quarantine.exists() and not args.retry_quarantine:
        return {"trajectory_id": trajectory_id, "state": "skipped_quarantine"}
    if not entry.get("eligible", False):
        value = {
            "marker_schema": "wmdata.trajectory_quarantine@v1",
            "trajectory_id": trajectory_id,
            "source_recording_id": entry["source_recording_id"],
            "state": "quarantine",
            "reason": entry.get("exclusion_reason") or "inventory_ineligible",
            "details": entry.get("missing", []),
        }
        atomic_json(quarantine, value)
        return {"trajectory_id": trajectory_id, "state": "quarantine"}
    build = output_root / ".building" / f"{trajectory_id}-{uuid.uuid4().hex}"
    build.mkdir(parents=True, exist_ok=False)
    try:
        receipt = build_fragment(entry, build, args)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(build, final)
        receipt_path = output_root / "receipts" / f"{trajectory_id}.json"
        receipt["dataset_root"] = str(final)
        atomic_json(receipt_path, receipt)
        atomic_json(
            complete,
            {
                "marker_schema": "wmdata.trajectory_completion@v1",
                "trajectory_id": trajectory_id,
                "source_recording_id": entry["source_recording_id"],
                "state": "complete",
                "output": str(final),
                "receipt": str(receipt_path),
            },
        )
        quarantine.unlink(missing_ok=True)
        return {"trajectory_id": trajectory_id, "state": "complete"}
    except Exception as exc:  # noqa: BLE001 - per-trajectory quarantine boundary
        retained: str | None = None
        if build.exists():
            failed = output_root / "quarantine" / "build" / build.name
            failed.parent.mkdir(parents=True, exist_ok=True)
            os.replace(build, failed)
            retained = str(failed)
        atomic_json(
            quarantine,
            {
                "marker_schema": "wmdata.trajectory_quarantine@v1",
                "trajectory_id": trajectory_id,
                "source_recording_id": entry["source_recording_id"],
                "state": "quarantine",
                "reason": "conversion_error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "retained_build": retained,
            },
        )
        return {
            "trajectory_id": trajectory_id,
            "state": "quarantine",
            "error": str(exc),
        }


def read_ids(path: Path) -> set[str]:
    values: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("{"):
            row = json.loads(stripped)
            value = row.get("trajectory_id") or row.get("source_recording_id")
            if not value:
                raise ValueError(f"{path}: JSONL ID row has no identity")
            values.add(str(value))
        else:
            values.add(stripped)
    return values


def load_inventory(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identities = [row["trajectory_id"] for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError(f"{path}: duplicate trajectory_id")
    return rows


def select_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.ids_file is not None:
        requested = read_ids(args.ids_file)
        known = {
            identity
            for row in rows
            for identity in (row["trajectory_id"], row["source_recording_id"])
        }
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"unknown IDs in --ids-file: {unknown[:10]}")
        rows = [
            row
            for row in rows
            if row["trajectory_id"] in requested
            or row["source_recording_id"] in requested
        ]
    rows = [
        row
        for row in rows
        if int(hashlib.sha256(row["trajectory_id"].encode()).hexdigest(), 16)
        % args.shard_count
        == args.shard_index
    ]
    rows.sort(key=lambda row: row["trajectory_id"])
    if args.max_trajectories is not None:
        rows = rows[: args.max_trajectories]
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--context-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inventory-path", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument(
        "--expected-recordings",
        type=int,
        default=0,
        help="Optional expected recording count assertion (0 disables)",
    )
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--standard-root", type=Path, help="Deprecated and ignored; the installed Standard always validates output")
    parser.add_argument("--dataset-id", default="holoassist")
    parser.add_argument("--dataset-version", default="2026-08-23-scale-v1")
    parser.add_argument("--retry-quarantine", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.raw_root is None:
        args.raw_root = _default_raw_root()
    if args.context_root is None:
        if os.environ.get("WMDATA_HOLOASSIST_CONTEXT_ROOT"):
            args.context_root = _default_context_root()
        else:
            candidate = _default_context_root()
            args.context_root = candidate if candidate.exists() else None
    if args.expected_recordings < 0:
        raise SystemExit("--expected-recordings must be non-negative")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("invalid shard index/count")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.max_trajectories is not None and args.max_trajectories <= 0:
        raise SystemExit("--max-trajectories must be positive")
    args.output_root = args.output_root.resolve()
    inventory_path = (
        args.inventory_path.resolve()
        if args.inventory_path is not None
        else args.output_root / "inventory.jsonl"
    )
    resolved_context = (
        args.context_root.resolve() if args.context_root is not None else None
    )
    if args.inventory_only or not inventory_path.is_file():
        rows = inventory_rows(
            args.raw_root.resolve(),
            resolved_context,
            expected_recordings=args.expected_recordings,
        )
        atomic_jsonl(inventory_path, rows)
        if args.inventory_only:
            summary = {
                "result": "inventory_written",
                "path": str(inventory_path),
                "trajectory_count": len(rows),
                "eligible_count": sum(bool(row["eligible"]) for row in rows),
            }
            print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
            return 0
    rows = select_rows(load_inventory(inventory_path), args)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_entry, row, args) for row in rows]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    summary = {
        "result": "finished",
        "selected": len(rows),
        "complete": sum(row["state"] == "complete" for row in results),
        "quarantine": sum(row["state"] == "quarantine" for row in results),
        "skipped": sum(row["state"].startswith("skipped_") for row in results),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
