#!/usr/bin/env python3
"""EgoVerse accepted-partial inventory and raw numeric canonical conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import re
import shutil
import sys
import traceback
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._package import (
    atomic_json,
    atomic_jsonl,
    derived_cfr_timestamps,
    path_token,
    pose9_rows,
    probe_video,
    provenance,
    read_ids,
    source_ref,
    write_package,
)


def _default_raw_root() -> Path:
    return Path(os.environ.get("WMDATA_EGOVERSE_RAW_ROOT", "./data/raw/egoverse"))


def _resolve_default_context_root(raw_root: Path) -> Path:
    if os.environ.get("WMDATA_EGOVERSE_CONTEXT_ROOT"):
        return Path(os.environ["WMDATA_EGOVERSE_CONTEXT_ROOT"])
    candidates = [
        raw_root.parent / f"{raw_root.name}_context",
        raw_root / "context",
        Path("./data/raw/egoverse_context"),
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


DEFAULT_RAW_ROOT = _default_raw_root()
DEFAULT_CONTEXT_ROOT = _resolve_default_context_root(DEFAULT_RAW_ROOT)
DEFAULT_ACCEPTED_INDEX = Path(os.environ.get("WMDATA_EGOVERSE_ACCEPTED_INDEX", str(DEFAULT_RAW_ROOT / "accepted_index.json")))
ADAPTER_VERSION = "egoverse-accepted-partial-canonical-v2"
VIDEO_NAME_RE = re.compile(rb'"video_name"\s*:\s*("(?:[^"\\]|\\.)*")')


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--inventory-path", type=Path)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--context-root", type=Path, default=None)
    parser.add_argument("--accepted-index", type=Path, default=None)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--dataset-version", default="canonical-fragment-v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retry-quarantine", action="store_true")
    parser.add_argument("--deep-validate", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    if args.raw_root is None:
        args.raw_root = _default_raw_root()
    if args.context_root is None:
        args.context_root = _resolve_default_context_root(args.raw_root)
    if args.accepted_index is None:
        if os.environ.get("WMDATA_EGOVERSE_ACCEPTED_INDEX"):
            args.accepted_index = Path(os.environ["WMDATA_EGOVERSE_ACCEPTED_INDEX"])
        else:
            candidate = args.raw_root / "accepted_index.json"
            if candidate.is_file():
                args.accepted_index = candidate
    return args


def accepted_ids(index_path: Path) -> list[str]:
    result: set[str] = set()
    with index_path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for match in VIDEO_NAME_RE.finditer(data):
                result.add(json.loads(match.group(1).decode("utf-8")))
    if not result:
        raise RuntimeError(f"no video_name values found in {index_path}")
    return sorted(result)


def _array_shape(path: Path) -> list[int] | None:
    try:
        value = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
        return [int(item) for item in value["shape"]]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def discover_zarr_episodes(raw_root: Path) -> list[tuple[str, Path]]:
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    episodes: list[tuple[str, Path]] = []

    def _walk(directory: Path) -> None:
        for child in sorted(directory.iterdir()):
            if child.name.startswith(".") or not child.is_dir():
                continue
            if child.name.endswith(".zarr"):
                rel = child.relative_to(raw_root).as_posix()
                episodes.append((rel[: -len(".zarr")], child))
            else:
                _walk(child)

    _walk(raw_root)
    return sorted(episodes, key=lambda item: item[0])


def resolve_episode_video(
    scene: Path, trajectory_id: str, raw_root: Path, context_root: Path | None
) -> Path:
    candidates: list[Path] = []
    if context_root is not None:
        candidates.append(context_root / "videos" / f"{trajectory_id}.mp4")
        if scene.stem != trajectory_id:
            candidates.append(context_root / "videos" / f"{scene.stem}.mp4")
    candidates.extend([
        scene.with_suffix(".mp4"),
        raw_root / f"{trajectory_id}.mp4",
        raw_root / "videos" / f"{trajectory_id}.mp4",
        raw_root / "videos" / f"{scene.stem}.mp4",
        scene / f"{scene.stem}.mp4",
        scene / "video.mp4",
        scene / "front_1.mp4",
        scene / "images.front_1.mp4",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def build_inventory(args: argparse.Namespace) -> list[dict[str, Any]]:
    context_root = getattr(args, "context_root", None)
    accepted_index = getattr(args, "accepted_index", None)
    if accepted_index is not None:
        episodes = [
            (trajectory_id, args.raw_root / f"{trajectory_id}.zarr")
            for trajectory_id in accepted_ids(accepted_index)
        ]
        scope = "egoverse-sample-v2-handproj-partial-20260521/unique-video-name"
    else:
        episodes = discover_zarr_episodes(args.raw_root)
        if not episodes:
            raise RuntimeError(f"no EgoVerse *.zarr directories found under {args.raw_root}")
        scope = "raw-direct-discovery"

    rows = []
    for trajectory_id, scene in episodes:
        video_path = resolve_episode_video(scene, trajectory_id, args.raw_root, context_root)
        json_path = (
            context_root / "jsons" / f"{trajectory_id}.json"
            if context_root is not None
            else args.raw_root / "jsons" / f"{trajectory_id}.json"
        )
        rows.append({
            "trajectory_id": trajectory_id,
            "source_regime_id": "egoverse_mecka_freeform_zarr_v3",
            "source_zarr": str(scene),
            "context_video": str(video_path),
            "context_json": str(json_path),
            "pose_shape": _array_shape(scene / "obs_head_pose"),
            "left_hand_shape": _array_shape(scene / "left.obs_keypoints"),
            "right_hand_shape": _array_shape(scene / "right.obs_keypoints"),
            "accepted_scope": scope,
        })
    return rows


def load_inventory(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(rows, key=lambda row: row["trajectory_id"])


def _product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _dtype(name: str) -> np.dtype[Any]:
    mapping = {"float64": "<f8", "float32": "<f4", "int64": "<i8", "int32": "<i4", "uint8": "u1", "bool": "?"}
    if name not in mapping:
        raise ValueError(f"unsupported EgoVerse zarr dtype: {name}")
    return np.dtype(mapping[name])


class ShardedNumericArray:
    """Frozen reader for the accepted EgoVerse zarr-v3 sharding_indexed layout."""

    def __init__(self, array_dir: Path):
        self.array_dir = array_dir
        meta = json.loads((array_dir / "zarr.json").read_text(encoding="utf-8"))
        codecs = meta.get("codecs") or []
        if not codecs or codecs[0].get("name") != "sharding_indexed":
            raise ValueError(f"unsupported EgoVerse array layout: {array_dir}")
        self.shape = tuple(int(value) for value in meta["shape"])
        self.dtype = _dtype(str(meta["data_type"]))
        self.fill_value = meta.get("fill_value", 0)
        self.outer_chunk = tuple(int(value) for value in meta["chunk_grid"]["configuration"]["chunk_shape"])
        config = codecs[0]["configuration"]
        self.inner_chunk = tuple(int(value) for value in config["chunk_shape"])
        self.inner_grid = tuple(int(math.ceil(outer / inner)) for outer, inner in zip(self.outer_chunk, self.inner_chunk))
        self.index_size = _product(self.inner_grid) * 16 + 4
        try:
            from numcodecs import Zstd

            self.zstd = Zstd()
        except ImportError:
            from zstandard import ZstdDecompressor

            self.zstd = ZstdDecompressor()

    def _chunk_path(self, coords: tuple[int, ...]) -> Path:
        path = self.array_dir / "c"
        for coord in coords:
            path /= str(coord)
        return path

    def _linear_index(self, coords: tuple[int, ...]) -> int:
        value = 0
        for coord, size in zip(coords, self.inner_grid):
            value = value * size + coord
        return value

    def _decode(self, outer: tuple[int, ...], inner: tuple[int, ...]) -> np.ndarray[Any, Any]:
        path = self._chunk_path(outer)
        data = path.read_bytes()
        if len(data) < self.index_size:
            raise ValueError(f"truncated zarr shard: {path}")
        table = np.frombuffer(data[-self.index_size:-4], dtype="<u8").reshape(-1, 2)
        offset, size = (int(value) for value in table[self._linear_index(inner)])
        if size <= 0:
            return np.full(self.inner_chunk, self.fill_value, dtype=self.dtype)
        payload = data[offset:offset + size]
        decode = getattr(self.zstd, "decode", None)
        raw = decode(payload) if decode is not None else self.zstd.decompress(payload)
        expected = _product(self.inner_chunk) * self.dtype.itemsize
        if len(raw) != expected:
            raise ValueError(f"decoded zarr chunk size mismatch: {path}")
        return np.frombuffer(raw, dtype=self.dtype).reshape(self.inner_chunk)

    def read(self, count: int | None = None) -> np.ndarray[Any, Any]:
        stop = self.shape[0] if count is None else min(int(count), self.shape[0])
        result = np.empty((stop, *self.shape[1:]), dtype=self.dtype)
        row = 0
        trailing_outer = tuple(0 for _ in self.shape[1:])
        trailing_inner = tuple(0 for _ in self.shape[1:])
        while row < stop:
            outer_row = row // self.outer_chunk[0]
            local_row = row % self.outer_chunk[0]
            inner_row = local_row // self.inner_chunk[0]
            inner_start = local_row % self.inner_chunk[0]
            take = min(stop - row, self.inner_chunk[0] - inner_start)
            chunk = self._decode((outer_row, *trailing_outer), (inner_row, *trailing_inner))
            result[row:row + take] = chunk[inner_start:inner_start + take]
            row += take
        return result


class RegularNumericArray:
    """Strict reader for the observed EgoVerse zarr-v3 regular bytes+zstd layout."""

    def __init__(self, array_dir: Path):
        self.array_dir = array_dir
        meta = json.loads((array_dir / "zarr.json").read_text(encoding="utf-8"))
        codecs = meta.get("codecs") or []
        codec_names = [codec.get("name") for codec in codecs if isinstance(codec, dict)]
        chunk_grid = meta.get("chunk_grid") or {}
        chunk_encoding = meta.get("chunk_key_encoding") or {}
        if (
            meta.get("zarr_format") != 3
            or meta.get("node_type") != "array"
            or meta.get("storage_transformers") not in (None, [])
            or chunk_grid.get("name") != "regular"
            or chunk_encoding.get("name") != "default"
            or (chunk_encoding.get("configuration") or {}).get("separator") != "/"
            or len(codecs) != 2
            or codec_names != ["bytes", "zstd"]
            or (codecs[0].get("configuration") or {}).get("endian") != "little"
        ):
            raise ValueError(f"unsupported EgoVerse regular array layout: {array_dir}")
        self.shape = tuple(int(value) for value in meta["shape"])
        self.chunk_shape = tuple(
            int(value) for value in chunk_grid["configuration"]["chunk_shape"]
        )
        if (
            len(self.shape) != 2
            or len(self.chunk_shape) != 2
            or any(value <= 0 for value in self.shape)
            or any(value <= 0 for value in self.chunk_shape)
            or self.chunk_shape[1] != self.shape[1]
        ):
            raise ValueError(f"unsupported EgoVerse regular array shape/chunks: {array_dir}")
        self.dtype = _dtype(str(meta["data_type"]))
        try:
            from numcodecs import Zstd

            self.zstd = Zstd()
        except ImportError:
            from zstandard import ZstdDecompressor

            self.zstd = ZstdDecompressor()

    def _chunk_path(self, row_chunk: int) -> Path:
        return self.array_dir / "c" / str(row_chunk) / "0"

    def _decode(self, row_chunk: int) -> np.ndarray[Any, Any]:
        path = self._chunk_path(row_chunk)
        if not path.is_file():
            raise FileNotFoundError(f"missing zarr chunk: {path}")
        payload = path.read_bytes()
        decode = getattr(self.zstd, "decode", None)
        raw = decode(payload) if decode is not None else self.zstd.decompress(payload)
        expected = _product(self.chunk_shape) * self.dtype.itemsize
        if len(raw) != expected:
            raise ValueError(
                f"decoded zarr chunk size mismatch: {path}; got {len(raw)}, expected {expected}"
            )
        return np.frombuffer(raw, dtype=self.dtype).reshape(self.chunk_shape)

    def read(self, count: int | None = None) -> np.ndarray[Any, Any]:
        stop = self.shape[0] if count is None else int(count)
        if stop < 0 or stop > self.shape[0]:
            raise ValueError(
                f"requested {stop} rows from EgoVerse array with shape {self.shape}: {self.array_dir}"
            )
        result = np.empty((stop, self.shape[1]), dtype=self.dtype)
        for row_chunk in range(int(math.ceil(stop / self.chunk_shape[0]))):
            start = row_chunk * self.chunk_shape[0]
            take = min(stop - start, self.chunk_shape[0])
            result[start:start + take] = self._decode(row_chunk)[:take]
        return result


def open_numeric_array(array_dir: Path) -> ShardedNumericArray | RegularNumericArray:
    meta = json.loads((array_dir / "zarr.json").read_text(encoding="utf-8"))
    codecs = meta.get("codecs") or []
    if codecs and isinstance(codecs[0], dict) and codecs[0].get("name") == "sharding_indexed":
        return ShardedNumericArray(array_dir)
    if (meta.get("chunk_grid") or {}).get("name") == "regular":
        return RegularNumericArray(array_dir)
    raise ValueError(f"unsupported EgoVerse array layout: {array_dir}")


def pose7_to_c2ws(rows: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    result = np.full((len(rows), 4, 4), np.nan, dtype=np.float64)
    for index, row in enumerate(np.asarray(rows, dtype=np.float64)):
        if row.shape != (7,) or not np.isfinite(row).all():
            continue
        t = row[:3]
        w, x, y, z = row[3:]
        norm = math.sqrt(w*w + x*x + y*y + z*z)
        if norm <= 1e-12:
            continue
        w, x, y, z = w/norm, x/norm, y/norm, z/norm
        result[index] = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), t[0]],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), t[1]],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), t[2]],
            [0, 0, 0, 1],
        ], dtype=np.float64)
    return result


def hand_rows(values: np.ndarray[Any, Any]) -> list[list[list[float]] | None]:
    result: list[list[list[float]] | None] = []
    for row in np.asarray(values, dtype=np.float64):
        points = row.reshape(21, 3)
        if not np.isfinite(points).all() or float(np.linalg.norm(np.ptp(points, axis=0))) <= 1e-7:
            result.append(None)
        else:
            result.append(points.astype(np.float32).tolist())
    return result


def acquire_claim(path: Path, trajectory_id: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"trajectory_id": trajectory_id, "pid": os.getpid()}, handle, sort_keys=True)
        handle.write("\n")
    return True


def extract_zarr_calibration(
    raw: Path, video_width: int, video_height: int
) -> tuple[dict[str, Any], str, bool]:
    attrs: dict[str, Any] = {}
    zarr_json = raw / "zarr.json"
    if zarr_json.is_file():
        meta = json.loads(zarr_json.read_text(encoding="utf-8"))
        if isinstance(meta.get("attributes"), dict):
            attrs.update(meta["attributes"])
        else:
            attrs.update(meta)
    zattrs = raw / ".zattrs"
    if zattrs.is_file():
        extra = json.loads(zattrs.read_text(encoding="utf-8"))
        if isinstance(extra, dict):
            attrs.update(extra)

    intrinsics = attrs.get("intrinsics")
    if intrinsics is None:
        intrinsics = attrs.get("camera_intrinsics")
    if intrinsics is None:
        raise ValueError(
            f"missing camera intrinsics in {zarr_json} (and no context JSON found)"
        )

    entry: Any = intrinsics
    if isinstance(intrinsics, dict) and "fx" not in intrinsics:
        if "front_1" in intrinsics:
            entry = intrinsics["front_1"]
        elif "images.front_1" in intrinsics:
            entry = intrinsics["images.front_1"]
        elif len(intrinsics) == 1:
            entry = next(iter(intrinsics.values()))
        else:
            raise ValueError(f"ambiguous camera intrinsics keys in {zarr_json}: {sorted(intrinsics)}")

    src_w: int | None = None
    src_h: int | None = None
    if isinstance(entry, dict):
        fx, fy = float(entry["fx"]), float(entry["fy"])
        cx, cy = float(entry["cx"]), float(entry["cy"])
        if entry.get("image_width") and entry.get("image_height"):
            src_w, src_h = int(entry["image_width"]), int(entry["image_height"])
        elif entry.get("width") and entry.get("height"):
            src_w, src_h = int(entry["width"]), int(entry["height"])
    else:
        arr = np.asarray(entry, dtype=np.float64)
        if arr.shape in {(3, 3), (3, 4)}:
            fx, fy, cx, cy = float(arr[0, 0]), float(arr[1, 1]), float(arr[0, 2]), float(arr[1, 2])
        elif arr.shape == (4,):
            fx, fy, cx, cy = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        else:
            raise ValueError(f"unsupported intrinsics shape in {zarr_json}: {arr.shape}")

    if src_w is None or src_h is None:
        if attrs.get("image_width") and attrs.get("image_height"):
            src_w, src_h = int(attrs["image_width"]), int(attrs["image_height"])
        else:
            image_shape = _array_shape(raw / "images.front_1")
            if image_shape and len(image_shape) == 4:
                if image_shape[-1] == 3:
                    src_h, src_w = int(image_shape[1]), int(image_shape[2])
                elif image_shape[1] == 3:
                    src_h, src_w = int(image_shape[2]), int(image_shape[3])

    scaled = False
    if src_w is not None and src_h is not None and (src_w, src_h) != (video_width, video_height):
        fx *= video_width / float(src_w)
        cx *= video_width / float(src_w)
        fy *= video_height / float(src_h)
        cy *= video_height / float(src_h)
        scaled = True

    return (
        {
            "image_width": video_width,
            "image_height": video_height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        },
        "zarr_attrs",
        scaled,
    )


def convert_one(args: argparse.Namespace, row: dict[str, Any]) -> dict[str, Any]:
    trajectory_id = row["trajectory_id"]
    token = path_token(trajectory_id)
    final = args.output_root / "packages" / token
    done = args.output_root / "markers" / "complete" / f"{token}.json"
    quarantine = args.output_root / "markers" / "quarantine" / f"{token}.json"
    claim = args.output_root / "claims" / f"{token}.json"
    if done.is_file():
        return {"trajectory_id": trajectory_id, "status": "already_complete"}
    if quarantine.is_file() and not args.retry_quarantine:
        return {"trajectory_id": trajectory_id, "status": "already_quarantined"}
    if not acquire_claim(claim, trajectory_id):
        return {"trajectory_id": trajectory_id, "status": "claimed_elsewhere"}
    attempt = args.output_root / "staging" / f"{token}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    package = attempt / "package"
    attempt.mkdir(parents=True)
    try:
        if final.exists():
            raise FileExistsError(f"final package exists without completion marker: {final}")
        raw = Path(row["source_zarr"])
        context_video = Path(row["context_video"])
        if not context_video.is_file():
            context_video = resolve_episode_video(
                raw, trajectory_id, args.raw_root, getattr(args, "context_root", None)
            )
        context_json_str = row.get("context_json")
        context_json = Path(context_json_str) if context_json_str else None
        raw_ref = source_ref("egoverse", str(raw))

        if context_json is not None and context_json.is_file():
            payload = json.loads(context_json.read_text(encoding="utf-8"))
            if payload.get("scene_name") != trajectory_id or payload.get("pose_source") != "obs_head_pose":
                raise ValueError("accepted context identity/pose source mismatch")
            if payload.get("pose_convention") != "tx,ty,tz,qw,qx,qy,qz camera-to-world":
                raise ValueError("unexpected EgoVerse pose convention")
            video = probe_video(context_video, args.ffprobe)
            frame_count = int(payload["frame_count"])
            if int(video["frame_count"]) != frame_count:
                raise ValueError("context video/frame_count mismatch")
            head = open_numeric_array(raw / "obs_head_pose").read(frame_count)
            left = open_numeric_array(raw / "left.obs_keypoints").read(frame_count)
            right = open_numeric_array(raw / "right.obs_keypoints").read(frame_count)
            if len(head) != frame_count or len(left) != frame_count or len(right) != frame_count:
                raise ValueError("raw numeric streams are shorter than accepted context")
            poses = pose9_rows(pose7_to_c2ws(head))
            fps = Fraction(str(payload.get("fps") or 30))
            timestamps = derived_cfr_timestamps(frame_count, fps)
            hands: dict[str, tuple[list[int], list[Any]]] | None = {
                "left": (timestamps, hand_rows(left)),
                "right": (timestamps, hand_rows(right)),
            }
            k = payload.get("projection", {}).get("intrinsics_scaled_to_output") or {}
            calibration = {
                "image_width": video["width"], "image_height": video["height"],
                "fx": float(k["fx"]), "fy": float(k["fy"]), "cx": float(k["cx"]), "cy": float(k["cy"]),
            }
            intrinsics_source = str(payload.get("projection", {}).get("intrinsics_source") or "missing")
            context_ref = source_ref("egoverse-context-v2", str(context_video))
            config_digest = "sha256:" + hashlib.sha256(b"egoverse_context_v2_handproj;width=640").hexdigest()
            if intrinsics_source == "zarr_attrs":
                calibration_prov = provenance("exact_conversion", [raw_ref, source_ref("egoverse-context-v2", str(context_json))],
                                              method_id="egoverse/scale-native-pinhole-to-context@v1")
            else:
                calibration_prov = provenance("derived", [raw_ref, source_ref("egoverse-context-v2", str(context_json))],
                                              method_id="egoverse/same-user-unique-pinhole-fallback@v1",
                                              code_version="egoverse-handproj-20260520", config_digest=config_digest)
            rgb_prov = provenance("derived", [raw_ref, context_ref], method_id="egoverse/front1-to-context-video@v1",
                                  code_version="egoverse-handproj-20260520", config_digest=config_digest)
        else:
            if not context_video.is_file():
                raise FileNotFoundError(context_video)
            video = probe_video(context_video, args.ffprobe)
            frame_count = int(video["frame_count"])
            head = open_numeric_array(raw / "obs_head_pose").read(frame_count)
            if len(head) != frame_count:
                raise ValueError("raw obs_head_pose is shorter than video frame_count")
            poses = pose9_rows(pose7_to_c2ws(head))
            fps = Fraction(int(video["fps_num"]), int(video["fps_den"]))
            timestamps = derived_cfr_timestamps(frame_count, fps)
            raw_hands: dict[str, tuple[list[int], list[Any]]] = {}
            for side in ("left", "right"):
                keypoints_dir = raw / f"{side}.obs_keypoints"
                if (keypoints_dir / "zarr.json").is_file():
                    values = open_numeric_array(keypoints_dir).read(frame_count)
                    if len(values) != frame_count:
                        raise ValueError(f"raw {side}.obs_keypoints is shorter than video frame_count")
                    raw_hands[side] = (timestamps, hand_rows(values))
            hands = raw_hands or None
            calibration, intrinsics_source, scaled = extract_zarr_calibration(
                raw, int(video["width"]), int(video["height"])
            )
            video_ref = source_ref("egoverse", str(context_video))
            rgb_prov = provenance("native", [raw_ref, video_ref])
            calibration_prov = (
                provenance("exact_conversion", [raw_ref], method_id="egoverse/scale-native-pinhole-to-video@v1")
                if scaled
                else provenance("native", [raw_ref])
            )

        provenance_specs = {
            "rgb": rgb_prov,
            "pose": provenance("exact_conversion", [raw_ref], method_id="egoverse/raw-head-pose-wxyz-to-pose9@v1"),
            "calibration": calibration_prov,
        }
        for side in (hands or {}):
            provenance_specs[f"hand-{side}"] = provenance(
                "exact_conversion", [raw_ref], method_id="egoverse/mano-keypoints-to-landmarks21@v1"
            )

        result = write_package(
            package,
            base_dataset_id="egoverse",
            dataset_version=args.dataset_version,
            trajectory_id=trajectory_id,
            source_recording_id=trajectory_id,
            rgb_source=context_video,
            video=video,
            rgb_timestamps_ns=timestamps,
            pose_timestamps_ns=timestamps,
            pose_values=poses,
            calibration=calibration,
            hands=hands,
            provenance_specs=provenance_specs,
            deep_validate=args.deep_validate,
        )
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(package, final)
        marker = {**result, "status": "complete", "adapter_version": ADAPTER_VERSION, "package": str(final),
                  "source_zarr": str(raw), "intrinsics_source": intrinsics_source}
        atomic_json(done, marker)
        shutil.rmtree(attempt, ignore_errors=True)
        return marker
    except Exception as exc:
        marker = {"trajectory_id": trajectory_id, "trajectory_token": token, "status": "quarantine",
                  "adapter_version": ADAPTER_VERSION, "error_type": type(exc).__name__, "error": str(exc),
                  "attempt_path": str(attempt), "traceback": traceback.format_exc(limit=8)}
        atomic_json(quarantine, marker)
        return marker
    finally:
        try:
            claim.unlink()
        except FileNotFoundError:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=True)
    inventory_path = args.inventory_path or (args.output_root / "inventory.jsonl")
    if args.inventory_only or not inventory_path.is_file():
        count = atomic_jsonl(inventory_path, build_inventory(args))
        print(json.dumps({"status": "inventory_complete", "inventory": str(inventory_path), "trajectory_count": count}, sort_keys=True))
        if args.inventory_only:
            return 0
    rows = load_inventory(inventory_path)
    selected = read_ids(args.ids_file)
    if selected is not None:
        known = {row["trajectory_id"] for row in rows}
        missing = sorted(selected - known)
        if missing:
            raise ValueError(f"ids-file contains {len(missing)} ids absent from inventory; first={missing[0]}")
        rows = [row for row in rows if row["trajectory_id"] in selected]
    if args.limit:
        rows = rows[:args.limit]
    counts: dict[str, int] = {}
    for row in rows:
        result = convert_one(args, row)
        status = str(result["status"])
        counts[status] = counts.get(status, 0) + 1
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        if status == "quarantine" and args.fail_fast:
            return 2
    print(json.dumps({"status": "scale_finished", "selected": len(rows), "counts": counts}, sort_keys=True))
    return 0 if counts.get("quarantine", 0) == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
