#!/usr/bin/env python3
"""Inventory and shardable H2O ETHZ -> WMData trajectory conversion.

Each subject split archive is consumed as one forward-only stream.  Selected
recordings are extracted once, converted into independent atomic WMData
fragments, and then removed from transient staging or retained in quarantine.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


ADAPTER_VERSION = "h2o-scale-adapter@v2"
DEFAULT_RAW_ROOT = Path(
    os.environ.get("WMDATA_H2O_RAW_ROOT", "./data/raw/h2o")
)
SUBJECTS = tuple(f"subject{index}" for index in range(1, 5))
CAMERAS = tuple(f"cam{index}" for index in range(5))
VIDEO_FORMAT_VERSION = "h2o_pillow_rgb24_ffv1_matroska_all_intra_v1"
VIDEO_FIELDS = (
    "video_codec",
    "video_width",
    "video_height",
    "video_pixel_format",
    "video_time_base_num",
    "video_time_base_den",
    "video_gop_size",
)


class ConcatenatedParts(io.RawIOBase):
    """Read completed split members as one logical gzip byte stream."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        self.index = -1
        self.current: io.BufferedReader | None = None
        self._advance()

    def readable(self) -> bool:
        return True

    def _advance(self) -> bool:
        if self.current is not None:
            self.current.close()
        self.index += 1
        if self.index >= len(self.paths):
            self.current = None
            return False
        self.current = self.paths[self.index].open("rb")
        return True

    def readinto(self, buffer: bytearray) -> int:
        view = memoryview(buffer)
        written = 0
        while written < len(view):
            if self.current is None:
                break
            count = self.current.readinto(view[written:])
            if count:
                written += count
            elif not self._advance():
                break
        return written

    def close(self) -> None:
        if self.current is not None:
            self.current.close()
            self.current = None
        super().close()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def opaque_id(namespace: str, value: str) -> str:
    digest = hashlib.sha256(
        f"wmdata-v1-final:{namespace}:{value}".encode("utf-8")
    ).hexdigest()
    return f"id-{digest[:24]}"


def normalized_member(name: str) -> PurePosixPath:
    while name.startswith("./"):
        name = name[2:]
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise ValueError(f"unsafe tar member path: {name!r}")
    return path


def discover_parts(raw_root: Path, subject: str) -> list[Path]:
    expression = re.compile(rf"{re.escape(subject)}_v1_1\.tar\.gz\.part[a-z]{{2}}$")
    parts = sorted(
        path.resolve()
        for path in raw_root.iterdir()
        if path.is_file() and expression.fullmatch(path.name)
    )
    if not parts:
        raise FileNotFoundError(f"no completed split archive members for {subject}")
    # Deliberately excludes trailing download remnants such as `.partaa.part`.
    expected_suffixes = [f"part{chr(ord('a') + index // 26)}{chr(ord('a') + index % 26)}" for index in range(len(parts))]
    actual_suffixes = [path.name.rsplit(".", 1)[-1] for path in parts]
    if actual_suffixes != expected_suffixes:
        raise ValueError(
            f"{subject}: non-contiguous completed parts: {actual_suffixes}"
        )
    return parts


def recording_id_from_member(path: PurePosixPath, subject: str) -> str | None:
    parts = path.parts
    if (
        len(parts) >= 3
        and parts[0] == subject
        and re.fullmatch(r"[hko]\d+", parts[1])
        and parts[2].isdigit()
    ):
        return "/".join(parts[:3])
    return None


def _new_inventory_state(recording_id: str, member_index: int) -> dict[str, Any]:
    return {
        "recording_id": recording_id,
        "first_member_index": member_index,
        "last_member_index": member_index,
        "member_count": 0,
        "file_count": 0,
        "contiguous": True,
        "frame_ids": {
            camera: {"rgb": set(), "depth": set(), "cam_pose": set()} for camera in CAMERAS
        },
        "cam0_hand": set(),
        "cam0_mano": set(),
        "intrinsics_cameras": set(),
    }


def scan_subject_inventory(raw_root: Path, subject: str) -> list[dict[str, Any]]:
    parts = discover_parts(raw_root, subject)
    states: dict[str, dict[str, Any]] = {}
    closed: set[str] = set()
    previous_recording: str | None = None
    concatenated = ConcatenatedParts(parts)
    buffered = io.BufferedReader(concatenated, buffer_size=8 * 1024 * 1024)
    try:
        with tarfile.open(fileobj=buffered, mode="r|gz") as archive:
            for member_index, member in enumerate(archive):
                pure = normalized_member(member.name)
                recording_id = recording_id_from_member(pure, subject)
                if recording_id is None:
                    continue
                if previous_recording is not None and recording_id != previous_recording:
                    closed.add(previous_recording)
                if recording_id in closed:
                    states[recording_id]["contiguous"] = False
                previous_recording = recording_id
                state = states.setdefault(
                    recording_id, _new_inventory_state(recording_id, member_index)
                )
                state["last_member_index"] = member_index
                state["member_count"] += 1
                if not member.isfile():
                    continue
                state["file_count"] += 1
                relative = pure.parts[3:]
                if len(relative) == 2 and relative[0] in CAMERAS and relative[1] == "cam_intrinsics.txt":
                    state["intrinsics_cameras"].add(relative[0])
                if len(relative) != 3 or relative[0] not in CAMERAS:
                    continue
                camera, field, filename = relative
                stem = PurePosixPath(filename).stem
                if not stem.isdigit():
                    continue
                frame_id = int(stem)
                if field in {"rgb", "depth", "cam_pose"}:
                    state["frame_ids"][camera][field].add(frame_id)
                if camera == "cam0" and field == "hand_pose":
                    state["cam0_hand"].add(frame_id)
                if camera == "cam0" and field == "hand_pose_mano":
                    state["cam0_mano"].add(frame_id)
    finally:
        buffered.close()

    rows: list[dict[str, Any]] = []
    part_names = [path.name for path in parts]
    for recording_id, state in sorted(states.items()):
        cam0_pose = state["frame_ids"]["cam0"]["cam_pose"]
        frame_count = len(cam0_pose)
        expected = set(range(frame_count))
        issues: list[str] = []
        if not state["contiguous"]:
            issues.append("recording_members_not_contiguous")
        if frame_count == 0 or cam0_pose != expected:
            issues.append("cam0_pose_frame_ids_not_contiguous_from_zero")
        for camera in CAMERAS:
            for field in ("rgb", "depth", "cam_pose"):
                if state["frame_ids"][camera][field] != expected:
                    issues.append(f"{camera}_{field}_coverage_mismatch")
        if state["cam0_hand"] != expected:
            issues.append("cam0_hand_coverage_mismatch")
        if state["cam0_mano"] != expected:
            issues.append("cam0_mano_coverage_mismatch")
        if state["intrinsics_cameras"] != set(CAMERAS):
            issues.append("camera_intrinsics_coverage_mismatch")
        trajectory_id = opaque_id("h2o-trajectory", recording_id)
        rows.append(
            {
                "inventory_schema": "h2o.trajectory_inventory@v1",
                "trajectory_id": trajectory_id,
                "source_recording_id": recording_id,
                "subject": recording_id.split("/", 1)[0],
                "source_regime_id": "h2o-ethz-v1_1",
                "eligible": not issues,
                "exclusion_reason": None if not issues else "source_structure_mismatch",
                "issues": issues,
                "frame_count": frame_count,
                "member_count": state["member_count"],
                "file_count": state["file_count"],
                "first_member_index": state["first_member_index"],
                "last_member_index": state["last_member_index"],
                "archive_parts": part_names,
            }
        )
    return rows


def inventory_rows(raw_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for subject in SUBJECTS:
        rows.extend(scan_subject_inventory(raw_root, subject))
    if len(rows) != 184:
        raise ValueError(f"H2O inventory expected 184 recordings, found {len(rows)}")
    return sorted(rows, key=lambda row: row["trajectory_id"])


def inventory_rows_from_source_list(
    raw_root: Path, source_list_inventory: Path
) -> list[dict[str, Any]]:
    """Build the 184-recording inventory from the audited official lists.

    The official action list supplies the inclusive full-recording frame bound;
    the independently parsed pose list must cover the identical recording IDs.
    Archive member/file closure is checked while each recording is extracted.
    """

    payload = json.loads(source_list_inventory.read_text(encoding="utf-8"))
    if payload.get("inventory_kind") != "official_source_list_structural_inventory":
        raise ValueError(
            f"{source_list_inventory}: unexpected inventory_kind="
            f"{payload.get('inventory_kind')!r}"
        )
    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"{source_list_inventory}: missing splits mapping")
    action: dict[str, dict[str, Any]] = {}
    pose_ids: set[str] = set()
    for split_name, split in splits.items():
        if not isinstance(split, dict):
            raise ValueError(f"{source_list_inventory}: invalid split {split_name!r}")
        action_rows = split.get("action", {}).get("recordings", [])
        pose_rows = split.get("pose", {}).get("recordings", [])
        for row in action_rows:
            recording_id = str(row["recording_id"])
            if recording_id in action:
                raise ValueError(f"duplicate official action recording: {recording_id}")
            action[recording_id] = row
        for row in pose_rows:
            recording_id = str(row["recording_id"])
            if recording_id in pose_ids:
                raise ValueError(f"duplicate official pose recording: {recording_id}")
            pose_ids.add(recording_id)
    if len(action) != 184 or set(action) != pose_ids:
        raise ValueError(
            "official H2O action/pose identity closure failed: "
            f"action={len(action)}, pose={len(pose_ids)}, "
            f"action_only={len(set(action) - pose_ids)}, "
            f"pose_only={len(pose_ids - set(action))}"
        )

    part_names = {
        subject: [path.name for path in discover_parts(raw_root, subject)]
        for subject in SUBJECTS
    }
    rows: list[dict[str, Any]] = []
    for recording_id, source in sorted(action.items()):
        fields = recording_id.split("/")
        if len(fields) != 3 or fields[0] not in SUBJECTS:
            raise ValueError(f"invalid official recording ID: {recording_id!r}")
        subject = fields[0]
        if recording_id_from_member(PurePosixPath(recording_id), subject) != recording_id:
            raise ValueError(f"unsupported official recording ID: {recording_id!r}")
        start_frame = int(source["start_frame"])
        end_frame = int(source["end_frame"])
        if start_frame != 0 or end_frame < start_frame:
            raise ValueError(
                f"{recording_id}: unexpected official full-recording bounds "
                f"{start_frame}..{end_frame}"
            )
        rows.append(
            {
                "inventory_schema": "h2o.trajectory_inventory@v1",
                "trajectory_id": opaque_id("h2o-trajectory", recording_id),
                "source_recording_id": recording_id,
                "subject": subject,
                "source_regime_id": "h2o-ethz-v1_1",
                "eligible": True,
                "exclusion_reason": None,
                "issues": [],
                "frame_count": end_frame + 1,
                "member_count": None,
                "file_count": None,
                "first_member_index": None,
                "last_member_index": None,
                "archive_parts": part_names[subject],
                "inventory_origin": "audited_official_action_pose_lists",
                "source_list_inventory": str(source_list_inventory.resolve()),
            }
        )
    return sorted(rows, key=lambda row: row["trajectory_id"])


def cfr_timestamp(frame_id: int) -> int:
    return (frame_id * 1_000_000_000 + 15) // 30


def parse_floats(path: Path, expected: int) -> list[float]:
    values = [float(token) for token in path.read_text(encoding="utf-8").split()]
    if len(values) != expected:
        raise ValueError(f"{path}: expected {expected} tokens, got {len(values)}")
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError(f"{path}: non-finite Source token")
    return values


def source_frame_paths(directory: Path, suffix: str, count: int) -> list[Path]:
    paths = [directory / f"{frame_id:06d}{suffix}" for frame_id in range(count)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing Source frames, first={missing[:3]}")
    if {p.name for p in directory.glob(f"*{suffix}")} != {p.name for p in paths}:
        raise ValueError(f"{directory}: Source frame coverage differs from inventory")
    return paths


def read_intrinsics(path: Path) -> list[float]:
    values = parse_floats(path, 6)
    if any(value <= 0 or not value.is_integer() for value in values[4:]):
        raise ValueError(f"{path}: Source image dimensions must be positive integers")
    return values


def write_depth(
    source_paths: list[Path], output: Path, width: int, height: int, *, row_group_frames: int = 8,
    compression_level: int | None = None, depth_storage: str = "parquet",
) -> list[int]:
    """Stream published H2O uint16-mm Z rasters into bounded Parquet row groups."""
    from wmdata_standard.depth import DEPTH_ARROW_SCHEMA, DEPTH_U16_ARROW_SCHEMA

    if depth_storage not in {"parquet", "uint16-mm"}:
        raise ValueError("unsupported depth storage")
    compact = depth_storage == "uint16-mm"
    schema = DEPTH_U16_ARROW_SCHEMA if compact else DEPTH_ARROW_SCHEMA
    compression_level = (9 if compact else 3) if compression_level is None else compression_level

    if row_group_frames <= 0 or not source_paths:
        raise ValueError("depth requires source frames and a positive row-group size")
    if not 1 <= compression_level <= 22:
        raise ValueError("depth Zstd compression level must be between 1 and 22")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = []

    def raster(values: np.ndarray, leaf: pa.DataType) -> pa.Array:
        count, h, w = values.shape
        rows = pa.ListArray.from_arrays(pa.array(np.arange(count*h+1)*w, type=pa.int32()),
                                       pa.array(values.ravel(), type=leaf))
        return pa.ListArray.from_arrays(pa.array(np.arange(count+1)*h, type=pa.int32()), rows)

    options = dict(compression="zstd", compression_level=compression_level)
    if compact:
        options.update(use_dictionary=False, use_byte_stream_split=["depth_mm.list.element.list.element"])
    with pq.ParquetWriter(output, schema, **options) as writer:
        for start in range(0, len(source_paths), row_group_frames):
            paths = source_paths[start:start+row_group_frames]
            native = []
            for path in paths:
                with path.open("rb") as source:
                    header = source.read(26)
                if len(header) < 26 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != b"\x10\x00":
                    raise ValueError(f"{path}: depth Source must be uint16 grayscale PNG")
                with Image.open(path) as image:
                    values = np.asarray(image)
                    if values.shape != (height, width):
                        raise ValueError(f"{path}: depth dimensions differ from Source calibration")
                    if values.dtype.kind not in "ui" or values.min() < 0 or values.max() > 65535:
                        raise ValueError(f"{path}: depth Source codes are not uint16")
                    native.append(values.astype(np.uint16))
            codes = np.stack(native)
            count = len(paths)
            table = pa.Table.from_arrays([
                pa.array([cfr_timestamp(int(p.stem)) for p in paths], type=pa.int64()),
                raster(codes, pa.uint16()) if compact else raster(codes.astype(np.float32)/np.float32(1000), pa.float32()),
                raster((codes != 0).astype(np.uint8), pa.uint8()),
                pa.array(["valid"]*count), pa.array([None]*count, type=pa.string()),
            ], schema=schema)
            writer.write_table(table, row_group_size=count)
            counts.append(count)
    return counts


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
    keyframes = [
        index for index, frame in enumerate(frames) if int(frame.get("key_frame", 0))
    ]
    if any(right <= left for left, right in zip(pts, pts[1:])):
        raise ValueError(f"{path}: video PTS is not strictly increasing")
    if len(keyframes) != len(frames):
        raise ValueError(f"{path}: H2O FFV1 output is not all-intra")
    numerator, denominator = map(int, stream["time_base"].split("/"))
    return {
        "frame_count": len(frames),
        "video_codec": str(stream["codec_name"]),
        "video_width": int(stream["width"]),
        "video_height": int(stream["height"]),
        "video_pixel_format": str(stream["pix_fmt"]),
        "video_time_base_num": numerator,
        "video_time_base_den": denominator,
        "video_gop_size": 1,
        "video_pts_start": pts[0],
        "video_frame_pts": pts,
    }


def encode_video(
    source_paths: list[Path], output: Path, ffmpeg: str, ffprobe: str
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_paths[0]) as image:
        width, height = image.size
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-frames:v",
        str(len(source_paths)),
        "-an",
        "-c:v",
        "ffv1",
        "-level",
        "3",
        "-g",
        "1",
        "-pix_fmt",
        "bgr0",
        "-flags:v",
        "+bitexact",
        "-bitexact",
        "-fps_mode",
        "passthrough",
        "-y",
        str(output),
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    if process.stdin is None:
        raise RuntimeError("failed to open FFmpeg stdin")
    try:
        for source_path in source_paths:
            with Image.open(source_path) as image:
                frame = image.convert("RGB")
                if frame.size != (width, height):
                    raise ValueError(f"{source_path}: RGB dimensions changed")
                process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes(order="C"))
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command, stderr=stderr)
    result = probe_video(output, ffprobe)
    if result["frame_count"] != len(source_paths) or result["video_codec"] != "ffv1":
        raise ValueError(f"{output}: encoded video declaration mismatch")
    result["video_timestamp_ns"] = [cfr_timestamp(i) for i in range(len(source_paths))]
    return result


def validate_pose_matrices(name: str, matrices: np.ndarray) -> np.ndarray:
    values = np.asarray(matrices, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (4, 4) or not np.isfinite(values).all():
        raise ValueError(f"{name}: invalid camera pose array")
    if not np.allclose(values[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError(f"{name}: invalid homogeneous row")
    rotations = values[:, :3, :3]
    orth = float(
        np.max(np.abs(np.swapaxes(rotations, 1, 2) @ rotations - np.eye(3)))
    )
    determinants = np.linalg.det(rotations)
    if orth > 5e-4 or not np.allclose(determinants, 1.0, atol=5e-4):
        raise ValueError(
            f"{name}: camera rotations are not proper: orth={orth}, "
            f"det={determinants.min()}..{determinants.max()}"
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


def load_camera_poses(recording: Path, frame_count: int) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for camera in CAMERAS:
        rows = [
            np.asarray(
                parse_floats(
                    recording / camera / "cam_pose" / f"{frame_id:06d}.txt", 16
                ),
                dtype=np.float64,
            ).reshape(4, 4)
            for frame_id in range(frame_count)
        ]
        result[camera] = validate_pose_matrices(camera, np.stack(rows))
    return result


def camera_poses_in_reference(
    source: dict[str, np.ndarray], tolerance: float
) -> tuple[dict[str, np.ndarray], float]:
    anchor = source["cam0"][0]
    deviation = float(np.max(np.abs(source["cam0"] - anchor[None])))
    if deviation > tolerance:
        raise ValueError(
            f"cam0 is not trajectory-stable: max_matrix_delta={deviation}, "
            f"tolerance={tolerance}"
        )
    world_to_reference = np.linalg.inv(anchor)
    result = {
        camera: validate_pose_matrices(
            f"reference-{camera}", world_to_reference[None] @ matrices
        )
        for camera, matrices in source.items()
    }
    return result, deviation


def pose9_rows(matrices: np.ndarray) -> list[list[float]]:
    values = np.asarray(matrices, dtype=np.float64)
    return np.concatenate(
        [values[:, :3, 3], values[:, :3, 0], values[:, :3, 1]], axis=1
    ).astype(np.float32).tolist()


def rotvec_to_matrix(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        skew = np.asarray(
            [[0.0, -vector[2], vector[1]], [vector[2], 0.0, -vector[0]], [-vector[1], vector[0], 0.0]]
        )
        return np.eye(3) + skew
    axis = vector / angle
    skew = np.asarray(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    rotation = np.asarray(matrix, dtype=np.float64)
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-10:
        return 0.5 * np.asarray(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
    if math.pi - angle < 1e-6:
        values, vectors = np.linalg.eigh((rotation + np.eye(3)) / 2.0)
        axis = vectors[:, int(np.argmax(values))]
        pivot = int(np.argmax(np.abs(axis)))
        if axis[pivot] < 0:
            axis = -axis
        return axis * angle
    axis = np.asarray(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    ) / (2.0 * math.sin(angle))
    return axis * angle


def transform_mano_placement(
    translation_c: np.ndarray, global_orient_c: np.ndarray, transform_r_from_c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    transform = np.asarray(transform_r_from_c, dtype=np.float64)
    if np.allclose(transform, np.eye(4), atol=1e-10):
        # Preserve Source parameter bytes when the explicit C->R transform is identity.
        return translation_c.copy(), global_orient_c.copy()
    translation_r = transform[:3, :3] @ translation_c + transform[:3, 3]
    orientation_r = matrix_to_rotvec(
        transform[:3, :3] @ rotvec_to_matrix(global_orient_c)
    )
    return translation_r, orientation_r


def read_hand_landmarks(
    recording: Path, reference_cam0: np.ndarray, frame_count: int, side_index: int
) -> tuple[list[Any], list[str], list[str | None]]:
    positions: list[Any] = []
    statuses: list[str] = []
    reasons: list[str | None] = []
    offset = side_index * 64
    for frame_id in range(frame_count):
        values = parse_floats(
            recording / "cam0" / "hand_pose" / f"{frame_id:06d}.txt", 128
        )
        validity = values[offset]
        if validity not in {0.0, 1.0}:
            raise ValueError(f"frame {frame_id}: invalid hand validity token")
        if validity == 0.0:
            positions.append(None)
            statuses.append("fail")
            reasons.append("source_invalid")
            continue
        points_c = np.asarray(values[offset + 1 : offset + 64], dtype=np.float64).reshape(21, 3)
        transform = reference_cam0[frame_id]
        points_r = points_c @ transform[:3, :3].T + transform[:3, 3]
        positions.append(points_r.astype(np.float32).tolist())
        statuses.append("valid")
        reasons.append(None)
    return positions, statuses, reasons


def read_mano(
    recording: Path, reference_cam0: np.ndarray, frame_count: int, side_index: int
) -> dict[str, list[Any]]:
    result: dict[str, list[Any]] = {
        "transl_ref": [],
        "global_orient_ref": [],
        "hand_pose_axis_angle": [],
        "betas": [],
        "status": [],
        "fail_reason": [],
    }
    offset = side_index * 62
    for frame_id in range(frame_count):
        values = parse_floats(
            recording / "cam0" / "hand_pose_mano" / f"{frame_id:06d}.txt", 124
        )
        validity = values[offset]
        if validity not in {0.0, 1.0}:
            raise ValueError(f"frame {frame_id}: invalid MANO validity token")
        if validity == 0.0:
            for field in (
                "transl_ref",
                "global_orient_ref",
                "hand_pose_axis_angle",
                "betas",
            ):
                result[field].append(None)
            result["status"].append("fail")
            result["fail_reason"].append("source_invalid")
            continue
        translation_c = np.asarray(values[offset + 1 : offset + 4], dtype=np.float64)
        pose = np.asarray(values[offset + 4 : offset + 52], dtype=np.float64)
        betas = np.asarray(values[offset + 52 : offset + 62], dtype=np.float64)
        translation_r, orientation_r = transform_mano_placement(
            translation_c, pose[:3], reference_cam0[frame_id]
        )
        result["transl_ref"].append(translation_r.astype(np.float32).tolist())
        result["global_orient_ref"].append(orientation_r.astype(np.float32).tolist())
        result["hand_pose_axis_angle"].append(
            pose[3:].reshape(15, 3).astype(np.float32).tolist()
        )
        result["betas"].append(betas.astype(np.float32).tolist())
        result["status"].append("valid")
        result["fail_reason"].append(None)
    return result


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


def provenance_row(
    provenance_id: str, method_id: str, refs: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "provenance_id": provenance_id,
        "origin": "exact_conversion",
        "method_id": method_id,
        "code_version": None,
        "config_digest": None,
        "source_refs": refs,
    }


def source_refs(entry: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "kind": "archive_part",
            "namespace": "h2o.ethz",
            "object_id": name,
            "checksum": None,
        }
        for name in entry["archive_parts"]
    ]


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


def optional_validate(root: Path, standard_root: Path | None = None, *, ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Validate with the installed Standard; the legacy path argument is ignored."""
    from wmdata_standard.validator import validate_dataset

    report = validate_dataset(root, deep=True, ffprobe_executable=ffprobe)
    value = report.to_dict()
    if report.validation_status != "PASS":
        raise ValueError(f"WMData validator failed: {value}")
    return value


def build_fragment(
    entry: dict[str, Any], recording: Path, build_root: Path, args: argparse.Namespace
) -> dict[str, Any]:
    frame_count = int(entry["frame_count"])
    frame_ids = sorted(
        int(path.stem) for path in (recording / "cam0" / "cam_pose").glob("*.txt")
    )
    if frame_ids != list(range(frame_count)):
        raise ValueError("extracted recording frame count differs from inventory")
    source_poses = load_camera_poses(recording, frame_count)
    reference_poses, cam0_deviation = camera_poses_in_reference(
        source_poses, args.cam0_static_tolerance
    )
    timestamps = [cfr_timestamp(index) for index in range(frame_count)]

    (build_root / "meta").mkdir(parents=True)
    video_paths = {
        camera: build_root / "data" / "rgb" / f"{camera}.mkv"
        for camera in CAMERAS
    }
    source_rgb = {
        camera: source_frame_paths(recording / camera / "rgb", ".png", frame_count)
        for camera in CAMERAS
    }
    videos: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.encode_workers) as executor:
        futures = {
            executor.submit(
                encode_video,
                source_rgb[camera],
                video_paths[camera],
                args.ffmpeg,
                args.ffprobe,
            ): camera
            for camera in CAMERAS
        }
        for future, camera in ((future, futures[future]) for future in futures):
            videos[camera] = future.result()

    pose_paths: dict[str, Path] = {}
    calibration_paths: dict[str, Path] = {}
    streams: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    extents: list[dict[str, Any]] = []
    refs = source_refs(entry)
    provenance = [
        provenance_row(
            "prov-rgb", "evophys/h2o_pillow_rgb24_to_lossless_video@v1", refs
        ),
        provenance_row(
            "prov-pose", "evophys/h2o_camera_pose_to_cam0_reference@v1", refs
        ),
        provenance_row(
            "prov-calibration", "evophys/h2o_pinhole_calibration@v1", refs
        ),
        provenance_row(
            "prov-depth", "evophys/h2o_uint16_mm_z_to_depth_z_image@v1", refs
        ),
        provenance_row(
            "prov-landmarks", "evophys/h2o_cam0_landmarks_to_reference@v1", refs
        ),
        provenance_row(
            "prov-mano", "evophys/h2o_mano_flat_mean_cam0_to_reference@v1", refs
        ),
    ]

    for camera in CAMERAS:
        camera_frame_id = opaque_id(
            "h2o-camera", f"{entry['source_recording_id']}:{camera}"
        )
        pixel_domain_id = opaque_id(
            "h2o-pixel", f"{entry['source_recording_id']}:{camera}:original"
        )
        video = videos[camera]
        stream_id = f"rgb-{camera}"
        streams.append(
            stream_row(
                stream_id,
                "rgb",
                "rgb/frames@v1",
                frame_count,
                "derived_cfr",
                "prov-rgb",
                camera_frame_id=camera_frame_id,
                pixel_domain_id=pixel_domain_id,
            )
        )
        file_id = len(files) + 1
        relative = video_paths[camera].relative_to(build_root).as_posix()
        files.append(
            file_row(
                file_id,
                build_root,
                relative,
                "video",
                "rgb_video",
                VIDEO_FORMAT_VERSION,
                video,
            )
        )
        extents.append(video_extent(stream_id, file_id, video))

        pose_path = build_root / "data" / "camera_pose" / f"{camera}.parquet"
        pose_paths[camera] = pose_path
        write_parquet(
            pose_path,
            pa.table(
                {
                    "timestamp_ns": pa.array(timestamps, type=pa.int64()),
                    "pose9": pa.array(
                        pose9_rows(reference_poses[camera]),
                        type=pa.list_(pa.float32(), 9),
                    ),
                    "status": pa.array(["valid"] * frame_count, type=pa.string()),
                    "fail_reason": pa.array([None] * frame_count, type=pa.string()),
                }
            ),
        )
        pose_stream = f"pose-{camera}"
        streams.append(
            stream_row(
                pose_stream,
                "camera_pose",
                "camera_pose/pose9@v1",
                frame_count,
                "derived_cfr",
                "prov-pose",
                camera_frame_id=camera_frame_id,
            )
        )
        file_id = len(files) + 1
        relative = pose_path.relative_to(build_root).as_posix()
        files.append(
            file_row(
                file_id,
                build_root,
                relative,
                "parquet",
                "camera_pose",
                "parquet_aligned_v1",
            )
        )
        extents.append(parquet_extent(pose_stream, file_id, frame_count))

        intrinsics = read_intrinsics(recording / camera / "cam_intrinsics.txt")
        width, height = int(intrinsics[4]), int(intrinsics[5])
        if (width, height) != (video["video_width"], video["video_height"]):
            raise ValueError(f"{camera}: calibration/RGB pixel-domain mismatch")
        calibration_path = (
            build_root / "data" / "camera_calibration" / f"{camera}.parquet"
        )
        calibration_paths[camera] = calibration_path
        write_parquet(
            calibration_path,
            pa.table(
                {
                    "timestamp_ns": pa.array([0], type=pa.int64()),
                    "image_width": pa.array([width], type=pa.int32()),
                    "image_height": pa.array([height], type=pa.int32()),
                    "fx": pa.array([intrinsics[0]], type=pa.float64()),
                    "fy": pa.array([intrinsics[1]], type=pa.float64()),
                    "cx": pa.array([intrinsics[2]], type=pa.float64()),
                    "cy": pa.array([intrinsics[3]], type=pa.float64()),
                    "status": pa.array(["valid"], type=pa.string()),
                    "fail_reason": pa.array([None], type=pa.string()),
                }
            ),
        )
        calibration_stream = f"calibration-{camera}"
        streams.append(
            stream_row(
                calibration_stream,
                "camera_calibration",
                "camera_calibration/pinhole@v1",
                1,
                "trajectory_anchor",
                "prov-calibration",
                camera_frame_id=camera_frame_id,
                pixel_domain_id=pixel_domain_id,
            )
        )
        file_id = len(files) + 1
        relative = calibration_path.relative_to(build_root).as_posix()
        files.append(
            file_row(
                file_id,
                build_root,
                relative,
                "parquet",
                "camera_calibration",
                "parquet_aligned_v1",
            )
        )
        extents.append(parquet_extent(calibration_stream, file_id, 1))

        depth_path = build_root / "data" / "depth" / f"{camera}.parquet"
        counts = write_depth(source_frame_paths(recording / camera / "depth", ".png", frame_count),
                             depth_path, width, height,
                             compression_level=depth_compression_level(args),
                             depth_storage=getattr(args, "depth_storage", "parquet"))
        depth_stream = f"depth-{camera}"
        streams.append(stream_row(depth_stream, "depth", "depth/z_image@v1", frame_count,
                                  "derived_cfr", "prov-depth", camera_frame_id=camera_frame_id,
                                  pixel_domain_id=pixel_domain_id))
        file_id = len(files) + 1
        files.append(file_row(file_id, build_root, depth_path.relative_to(build_root).as_posix(),
                              "parquet", "depth_image", depth_format(args)))
        logical_start = 0
        for group, count in enumerate(counts):
            extent = parquet_extent(depth_stream, file_id, count)
            extent.update(row_group_id=group, logical_sample_start=logical_start)
            extents.append(extent)
            logical_start += count

    hand_summary: dict[str, dict[str, int]] = {}
    for side_index, side in enumerate(("left", "right")):
        landmarks, statuses, reasons = read_hand_landmarks(
            recording, reference_poses["cam0"], frame_count, side_index
        )
        landmark_path = (
            build_root / "data" / "hand" / f"{side}_landmarks21.parquet"
        )
        write_parquet(
            landmark_path,
            pa.table(
                {
                    "timestamp_ns": pa.array(timestamps, type=pa.int64()),
                    "positions_ref": pa.array(
                        landmarks, type=pa.list_(pa.list_(pa.float32()))
                    ),
                    "status": pa.array(statuses, type=pa.string()),
                    "fail_reason": pa.array(reasons, type=pa.string()),
                }
            ),
        )
        landmark_stream = f"hand-{side}-landmarks21"
        streams.append(
            stream_row(
                landmark_stream,
                "hand",
                "hand/landmarks21@v1",
                frame_count,
                "derived_cfr",
                "prov-landmarks",
                side=side,
            )
        )
        file_id = len(files) + 1
        relative = landmark_path.relative_to(build_root).as_posix()
        files.append(
            file_row(
                file_id,
                build_root,
                relative,
                "parquet",
                "hand_landmarks",
                "parquet_aligned_v1",
            )
        )
        extents.append(parquet_extent(landmark_stream, file_id, frame_count))

        mano = read_mano(recording, reference_poses["cam0"], frame_count, side_index)
        mano_path = build_root / "data" / "hand" / f"{side}_mano_flat_mean.parquet"
        write_parquet(
            mano_path,
            pa.table(
                {
                    "timestamp_ns": pa.array(timestamps, type=pa.int64()),
                    "transl_ref": pa.array(mano["transl_ref"], type=pa.list_(pa.float32())),
                    "global_orient_ref": pa.array(
                        mano["global_orient_ref"], type=pa.list_(pa.float32())
                    ),
                    "hand_pose_axis_angle": pa.array(
                        mano["hand_pose_axis_angle"],
                        type=pa.list_(pa.list_(pa.float32())),
                    ),
                    "betas": pa.array(mano["betas"], type=pa.list_(pa.float32())),
                    "status": pa.array(mano["status"], type=pa.string()),
                    "fail_reason": pa.array(mano["fail_reason"], type=pa.string()),
                }
            ),
        )
        mano_stream = f"hand-{side}-mano-flat-mean"
        streams.append(
            stream_row(
                mano_stream,
                "hand",
                "hand/mano_flat_mean@v1",
                frame_count,
                "derived_cfr",
                "prov-mano",
                side=side,
            )
        )
        file_id = len(files) + 1
        relative = mano_path.relative_to(build_root).as_posix()
        files.append(
            file_row(
                file_id,
                build_root,
                relative,
                "parquet",
                "hand_mano",
                "parquet_aligned_v1",
            )
        )
        extents.append(parquet_extent(mano_stream, file_id, frame_count))
        hand_summary[side] = {
            "landmarks_valid": statuses.count("valid"),
            "landmarks_fail": statuses.count("fail"),
            "mano_valid": mano["status"].count("valid"),
            "mano_fail": mano["status"].count("fail"),
        }

    atomic_json(
        build_root / "dataset.json",
        {
            "wmdata_version": "1.0",
            "dataset_id": args.dataset_id,
            "dataset_version": args.dataset_version,
            "storage_profile": depth_profile(args),
        },
    )
    source_id = entry["source_recording_id"]
    subject, sequence, _ = source_id.split("/")
    write_parquet(
        build_root / "meta" / "trajectories.parquet",
        pa.Table.from_pylist(
            [
                {
                    "trajectory_index": 0,
                    "trajectory_id": entry["trajectory_id"],
                    "status": "ready",
                    "source_recording_id": source_id,
                    "parent_recording_id": f"{subject}/{sequence}",
                    "participant_group_id": subject,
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
    validation = optional_validate(build_root, args.standard_root, ffprobe=args.ffprobe)
    return {
        "receipt_schema": "h2o.wmdata_fragment_receipt@v1",
        "adapter_version": ADAPTER_VERSION,
        "trajectory_id": entry["trajectory_id"],
        "source_recording_id": source_id,
        "frame_count": frame_count,
        "depth": {
            "schema_id": "depth/z_image@v1", "source_dtype": "uint16", "source_unit": "millimeter",
            "quantity": "optical_axis_z", "invalid_source_code": 0, "row_group_frames": 8,
            "compression": "zstd", "compression_level": depth_compression_level(args),
            "storage_profile": depth_profile(args), "format_version": depth_format(args),
            "physical_depth_column": "depth_mm" if depth_profile(args) == "wmdata_depth_u16_mm_v1" else "depth_m",
            "byte_stream_split": depth_profile(args) == "wmdata_depth_u16_mm_v1",
            "pixel_domain": "published depth registered to the corresponding RGB domain",
            "authority_commit": "6f30a287f04e50bb96c6ba5e986ff72c75dd05e5",
            "authority_sha256": {
                "utils.py": "0912a1720f7acbbe4af15301f89e415fcb799dd404d1570d84771a65bc2608ab",
                "h2oplayer.py": "3d6c19c94932aef517dae7dbe3a66dd3ee910a81603a9f5ac3723903be6e8cf6",
            },
            "source_retention_complete": False, "deletion_ready": False,
        },
        "reference_frame": "cam0 optical frame at source frame 0",
        "cam0_static_max_matrix_delta": cam0_deviation,
        "camera_pose": "T_R_from_Ci = inv(T_W_from_C0_at_anchor) @ T_W_from_Ci",
        "mano": {
            "schema_id": "hand/mano_flat_mean@v1",
            "source_camera": "cam0",
            "coordinate_conversion": "explicit T_R_from_C0 placement transform",
            "use_pca": False,
            "flat_hand_mean": True,
        },
        "hand": hand_summary,
        "validator": validation,
        "enrichment": {"wilor": False, "blur_processing": False, "mano_fitting": False},
    }


def depth_profile(args) -> str:
    return "wmdata_depth_u16_mm_v1" if getattr(args, "depth_storage", "parquet") == "uint16-mm" else "wmdata_base_storage_v1"


def depth_format(args) -> str:
    return "parquet_depth_u16_mm_v1" if depth_profile(args) == "wmdata_depth_u16_mm_v1" else "parquet_aligned_v1"


def depth_compression_level(args) -> int:
    explicit = getattr(args, "depth_zstd_level", None)
    return explicit if explicit is not None else (9 if depth_profile(args) == "wmdata_depth_u16_mm_v1" else 3)


def check_existing_profile(final: Path, args) -> None:
    actual = json.loads((final / "dataset.json").read_text())["storage_profile"]
    if actual != depth_profile(args):
        raise ValueError(f"existing output storage_profile {actual!r} differs from requested {depth_profile(args)!r}; use a new output root/version")


def marker_path(output_root: Path, state: str, trajectory_id: str) -> Path:
    return output_root / "markers" / state / f"{trajectory_id}.json"


def cleanup_extracted(stage: Path, output_root: Path) -> None:
    expected_parent = output_root / "staging" / "extracted"
    if stage.parent != expected_parent or not stage.name.startswith("id-"):
        raise ValueError(f"refusing to clean unexpected staging path: {stage}")
    shutil.rmtree(stage)


def process_extracted(
    entry: dict[str, Any], extracted: Path, args: argparse.Namespace
) -> dict[str, Any]:
    trajectory_id = entry["trajectory_id"]
    output_root = args.output_root
    final = output_root / "trajectories" / trajectory_id
    complete = marker_path(output_root, "complete", trajectory_id)
    quarantine = marker_path(output_root, "quarantine", trajectory_id)
    build = output_root / ".building" / f"{trajectory_id}-{uuid.uuid4().hex}"
    if final.exists():
        check_existing_profile(final, args)
        raise ValueError(f"completed output already exists: {final}")
    build.mkdir(parents=True, exist_ok=False)
    try:
        recording = extracted.joinpath(*entry["source_recording_id"].split("/"))
        receipt = build_fragment(entry, recording, build, args)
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
        cleanup_extracted(extracted, output_root)
        return {"trajectory_id": trajectory_id, "state": "complete"}
    except Exception as exc:  # noqa: BLE001 - per-trajectory quarantine boundary
        retained_build: str | None = None
        if build.exists():
            failed = output_root / "quarantine" / "build" / build.name
            failed.parent.mkdir(parents=True, exist_ok=True)
            os.replace(build, failed)
            retained_build = str(failed)
        retained_source: str | None = None
        if extracted.exists():
            failed_source = output_root / "quarantine" / "source" / extracted.name
            failed_source.parent.mkdir(parents=True, exist_ok=True)
            if not failed_source.exists():
                os.replace(extracted, failed_source)
                retained_source = str(failed_source)
            else:
                retained_source = str(extracted)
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
                "retained_build": retained_build,
                "retained_source": retained_source,
            },
        )
        return {
            "trajectory_id": trajectory_id,
            "state": "quarantine",
            "error": str(exc),
        }


def pre_disposition(entry: dict[str, Any], args: argparse.Namespace) -> str | None:
    trajectory_id = entry["trajectory_id"]
    final = args.output_root / "trajectories" / trajectory_id
    complete = marker_path(args.output_root, "complete", trajectory_id)
    quarantine = marker_path(args.output_root, "quarantine", trajectory_id)
    if final.is_dir():
        check_existing_profile(final, args)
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
        return "skipped_complete"
    if quarantine.exists() and not args.retry_quarantine:
        return "skipped_quarantine"
    if not entry.get("eligible", False):
        atomic_json(
            quarantine,
            {
                "marker_schema": "wmdata.trajectory_quarantine@v1",
                "trajectory_id": trajectory_id,
                "source_recording_id": entry["source_recording_id"],
                "state": "quarantine",
                "reason": entry.get("exclusion_reason") or "inventory_ineligible",
                "details": entry.get("issues", []),
            },
        )
        return "quarantine"
    return None


def extract_member(archive: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    if not member.isfile():
        return
    source = archive.extractfile(member)
    if source is None:
        raise ValueError(f"cannot read Source member: {member.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with target.open("xb") as destination:
        while True:
            chunk = source.read(8 * 1024 * 1024)
            if not chunk:
                break
            destination.write(chunk)
            size += len(chunk)
    if size != member.size:
        raise ValueError(f"{member.name}: extracted byte size mismatch")


def run_subject(
    subject: str, entries: list[dict[str, Any]], args: argparse.Namespace
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    needed: dict[str, dict[str, Any]] = {}
    for entry in entries:
        disposition = pre_disposition(entry, args)
        if disposition is None:
            needed[entry["source_recording_id"]] = entry
        else:
            results.append({"trajectory_id": entry["trajectory_id"], "state": disposition})
    if not needed:
        return results
    parts = discover_parts(args.raw_root, subject)
    expected_part_names = next(iter(needed.values()))["archive_parts"]
    if [path.name for path in parts] != expected_part_names:
        raise ValueError(f"{subject}: archive parts changed since inventory")
    pending: set[Future[dict[str, Any]]] = set()
    seen: set[str] = set()
    submitted: set[str] = set()

    def drain(block: bool) -> None:
        nonlocal pending
        if not pending:
            return
        done, remaining = wait(
            pending,
            return_when=FIRST_COMPLETED if not block else FIRST_COMPLETED,
        )
        pending = set(remaining)
        for future in done:
            value = future.result()
            results.append(value)

    concatenated = ConcatenatedParts(parts)
    buffered = io.BufferedReader(concatenated, buffer_size=8 * 1024 * 1024)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        active_recording: str | None = None
        active_stage: Path | None = None
        active_file_count = 0

        def submit_active() -> None:
            nonlocal active_recording, active_stage, active_file_count
            if active_recording is None or active_stage is None:
                return
            entry = needed[active_recording]
            expected_file_count = entry.get("file_count")
            if (
                expected_file_count is not None
                and active_file_count != int(expected_file_count)
            ):
                raise ValueError(
                    f"{active_recording}: extraction closure mismatch: "
                    f"{active_file_count} != {expected_file_count}"
                )
            pending.add(
                executor.submit(process_extracted, entry, active_stage, args)
            )
            submitted.add(active_recording)
            active_recording = None
            active_stage = None
            active_file_count = 0
            if len(pending) >= max(1, args.workers * 2):
                drain(block=True)

        try:
            with tarfile.open(fileobj=buffered, mode="r|gz") as archive:
                for member in archive:
                    pure = normalized_member(member.name)
                    recording_id = recording_id_from_member(pure, subject)
                    if (
                        active_recording is not None
                        and recording_id != active_recording
                    ):
                        submit_active()
                        if len(submitted) == len(needed):
                            break
                    if recording_id not in needed:
                        continue
                    if recording_id in submitted:
                        raise ValueError(
                            f"{recording_id}: archive members are not contiguous"
                        )
                    if active_recording is None:
                        entry = needed[recording_id]
                        active_recording = recording_id
                        active_stage = (
                            args.output_root
                            / "staging"
                            / "extracted"
                            / f"{entry['trajectory_id']}-{uuid.uuid4().hex}"
                        )
                        active_stage.mkdir(parents=True, exist_ok=False)
                        active_file_count = 0
                        seen.add(recording_id)
                    if member.isfile():
                        if active_stage is None:
                            raise RuntimeError("active extraction stage is missing")
                        extract_member(
                            archive, member, active_stage.joinpath(*pure.parts)
                        )
                        active_file_count += 1
                submit_active()
                while pending:
                    drain(block=True)
        finally:
            buffered.close()
    not_seen = sorted(set(needed) - seen)
    for recording_id in not_seen:
        entry = needed[recording_id]
        marker = marker_path(args.output_root, "quarantine", entry["trajectory_id"])
        atomic_json(
            marker,
            {
                "marker_schema": "wmdata.trajectory_quarantine@v1",
                "trajectory_id": entry["trajectory_id"],
                "source_recording_id": recording_id,
                "state": "quarantine",
                "reason": "recording_not_found_during_subject_stream",
            },
        )
        results.append({"trajectory_id": entry["trajectory_id"], "state": "quarantine"})
    return results


def read_ids(path: Path) -> set[str]:
    values: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("{"):
            row = json.loads(stripped)
            identity = row.get("trajectory_id") or row.get("source_recording_id")
            if not identity:
                raise ValueError(f"{path}: JSONL ID row has no identity")
            values.add(str(identity))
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
    # Subject-coherent sharding ensures a complete scale shard set opens every
    # 180-207 GB subject archive on exactly one reader, never once per ID.
    rows = [
        row
        for row in rows
        if (int(row["subject"].removeprefix("subject")) - 1) % args.shard_count
        == args.shard_index
    ]
    rows.sort(
        key=lambda row: (
            row["subject"],
            row["source_recording_id"],
        )
    )
    if args.max_trajectories is not None:
        rows = rows[: args.max_trajectories]
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inventory-path", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--source-list-inventory", type=Path)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--encode-workers", type=int, default=1)
    parser.add_argument("--depth-storage", choices=("parquet", "uint16-mm"), default="parquet")
    parser.add_argument("--depth-zstd-level", type=int, choices=range(1, 23), default=None,
                        help="Depth Zstd level; default 3 for parquet, 9 for uint16-mm; explicit value overrides")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--standard-root", type=Path, help="Deprecated and ignored; the installed Standard always validates output")
    parser.add_argument("--dataset-id", default="h2o-ethz")
    parser.add_argument("--dataset-version", default="2026-09-20-depth-v2")
    parser.add_argument("--cam0-static-tolerance", type=float, default=1e-8)
    parser.add_argument("--retry-quarantine", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("invalid shard index/count")
    if args.workers <= 0 or args.encode_workers <= 0:
        raise SystemExit("worker counts must be positive")
    if args.max_trajectories is not None and args.max_trajectories <= 0:
        raise SystemExit("--max-trajectories must be positive")
    if args.cam0_static_tolerance <= 0:
        raise SystemExit("--cam0-static-tolerance must be positive")
    args.raw_root = args.raw_root.resolve()
    args.output_root = args.output_root.resolve()
    inventory_path = (
        args.inventory_path.resolve()
        if args.inventory_path is not None
        else args.output_root / "inventory.jsonl"
    )
    if args.inventory_only:
        rows = (
            inventory_rows_from_source_list(
                args.raw_root, args.source_list_inventory.resolve()
            )
            if args.source_list_inventory is not None
            else inventory_rows(args.raw_root)
        )
        atomic_jsonl(inventory_path, rows)
        summary = {
            "result": "inventory_written",
            "path": str(inventory_path),
            "trajectory_count": len(rows),
            "eligible_count": sum(bool(row["eligible"]) for row in rows),
        }
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0
    if not inventory_path.is_file():
        raise SystemExit(
            f"inventory is required before conversion: {inventory_path}; run --inventory-only"
        )
    rows = select_rows(load_inventory(inventory_path), args)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["subject"], []).append(row)
    results: list[dict[str, Any]] = []
    for subject in sorted(grouped):
        values = run_subject(subject, grouped[subject], args)
        results.extend(values)
        for value in values:
            print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)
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
