"""Render sampled RGB clips with directly comparable hand skeleton overlays."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from .artifacts import atomic_write_json
from .fonts import draw_text
from .geometry import (
    PoseIndex,
    active_calibration,
    camera_pose_alignment_policy,
    parse_calibrations,
    project_camera_points,
    resolve_pose,
    transform_reference_to_camera,
)
from .io import (
    RGB_SCHEMA,
    PackageReader,
    ensure_output_outside_datasets,
    find_camera_bundle,
)
from .metrics import HAND_CONNECTIONS
from .presentation import KIND_LABELS, SIDE_LABELS, alignment_label, clip_label
from .render import load_style
from .sampling import load_sampling_manifest


def _bgr(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    return blue, green, red


def _dashed_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 8,
) -> None:
    vector = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length <= 1:
        return
    direction = vector / length
    for position in np.arange(0.0, length, dash * 2.0):
        p0 = np.asarray(start) + direction * position
        p1 = np.asarray(start) + direction * min(position + dash, length)
        cv2.line(image, tuple(np.rint(p0).astype(int)), tuple(np.rint(p1).astype(int)),
                 color, thickness, cv2.LINE_AA)


def _draw_skeleton(
    image: np.ndarray,
    pixels: np.ndarray,
    depth: np.ndarray,
    *,
    color: tuple[int, int, int],
    candidate: bool,
    alpha: float = 1.0,
) -> None:
    height, width = image.shape[:2]
    valid = (
        # The projector encodes its model's visible domain as finite pixels.
        # Wide-angle DS/fisheye views can legitimately contain z <= 0 rays.
        np.isfinite(pixels).all(axis=1)
        & (pixels[:, 0] >= -width * 0.1) & (pixels[:, 0] <= width * 1.1)
        & (pixels[:, 1] >= -height * 0.1) & (pixels[:, 1] <= height * 1.1)
    )
    layer = image.copy()
    rounded = np.zeros(pixels.shape, dtype=np.int32)
    finite_pixels = np.isfinite(pixels).all(axis=1)
    rounded[finite_pixels] = np.rint(pixels[finite_pixels]).astype(np.int32)
    for first, second in HAND_CONNECTIONS:
        if valid[first] and valid[second]:
            p0, p1 = tuple(rounded[first]), tuple(rounded[second])
            if candidate:
                cv2.line(layer, p0, p1, color, 4, cv2.LINE_AA)
            else:
                _dashed_line(layer, p0, p1, color, 2)
    for index, point in enumerate(rounded):
        if not valid[index]:
            continue
        if candidate:
            cv2.circle(layer, tuple(point), 5, color, -1, cv2.LINE_AA)
            cv2.circle(layer, tuple(point), 6, (245, 245, 245), 1, cv2.LINE_AA)
        else:
            cv2.circle(layer, tuple(point), 4, color, 2, cv2.LINE_AA)
    if alpha < 0.999:
        cv2.addWeighted(layer, alpha, image, 1.0 - alpha, 0, dst=image)
    else:
        image[:] = layer


def _text(
    image: np.ndarray,
    value: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.62,
    color: tuple[int, int, int] = (245, 245, 245),
    thickness: int = 1,
) -> None:
    size = max(8, round(scale * 30))
    shadow_offset = max(1, thickness)
    draw_text(
        image,
        value,
        (origin[0] + shadow_offset, origin[1] + shadow_offset),
        (20, 20, 20),
        size=size,
    )
    draw_text(image, value, origin, color, size=size)


def _fmt(value: Any, suffix: str, decimals: int = 1) -> str:
    return "—" if value is None else f"{float(value):.{decimals}f}{suffix}"


def _draw_status_strip(
    image: np.ndarray,
    *,
    sample: dict[str, Any],
    rows_by_side_time: dict[str, dict[int, dict[str, Any]]],
    rgb_timestamps: list[int],
    current_timestamp: int,
    style: dict[str, Any],
) -> None:
    height, width = image.shape[:2]
    x0, x1 = 18, width - 18
    strip_height = 7
    start = int(sample["start_timestamp_ns"])
    end = int(sample["end_timestamp_ns"])
    timestamps = [value for value in rgb_timestamps if start <= value <= end]
    if not timestamps:
        return
    for lane, side in enumerate(("left", "right")):
        y0 = height - 34 + lane * 11
        side_rows = rows_by_side_time.get(side, {})
        for timestamp in timestamps:
            row = side_rows.get(timestamp)
            if row is None or row.get("candidate_status") != "valid":
                key = "fail"
            elif row.get("candidate_kind") == "predicted":
                key = "predicted"
            else:
                key = "measured"
            left = x0 + int((timestamp - start) / max(end - start, 1) * (x1 - x0))
            cv2.rectangle(image, (left, y0), (left + 2, y0 + strip_height),
                          _bgr(style["status"][key]), -1)
        _text(image, "左" if side == "left" else "右", (2, y0 - 2), scale=0.38,
              color=_bgr(style["side"][side]))
    cursor = x0 + int((current_timestamp - start) / max(end - start, 1) * (x1 - x0))
    cv2.line(image, (cursor, height - 37), (cursor, height - 12), (255, 255, 255), 2)


@dataclass
class _ClipWriter:
    path: Path
    sample: dict[str, Any]
    display_label: str
    rate: Fraction
    codec: str
    container: Any = None
    stream: Any = None
    frame_count: int = 0

    def write(self, image: np.ndarray) -> None:
        if self.container is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.container = av.open(str(self.path), mode="w", options={"movflags": "+faststart"})
            self.stream = self.container.add_stream(self.codec, rate=self.rate)
            self.stream.width = image.shape[1]
            self.stream.height = image.shape[0]
            self.stream.pix_fmt = "yuv420p"
            if self.codec == "libx264":
                self.stream.options = {"crf": "20", "preset": "medium"}
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = self.frame_count
        frame.time_base = Fraction(self.rate.denominator, self.rate.numerator)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frame_count += 1

    def close(self) -> None:
        if self.container is None:
            return
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def _project_hand(
    row: dict[str, Any],
    field: str,
    pose_matrix: np.ndarray,
    calibration: Any,
    scale_x: float,
    scale_y: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    value = row.get(field)
    if value is None:
        return None
    camera = transform_reference_to_camera(np.asarray(value, dtype=np.float64), pose_matrix)
    pixels, depth = project_camera_points(camera, calibration)
    pixels[:, 0] *= scale_x
    pixels[:, 1] *= scale_y
    return pixels, depth


def _render_frame(
    image: np.ndarray,
    *,
    timestamp_ns: int,
    sample: dict[str, Any],
    display_label: str,
    pose_matrix: np.ndarray | None,
    calibration: Any,
    rows_by_side_time: dict[str, dict[int, dict[str, Any]]],
    rgb_timestamps: list[int],
    style: dict[str, Any],
) -> np.ndarray:
    if pose_matrix is None:
        _text(
            image,
            "当前 RGB 帧缺少有效的相机位姿",
            (20, 20),
            color=(80, 180, 255),
        )
        return image
    if calibration is None or calibration.status != "valid":
        _text(
            image,
            "当前 RGB 帧缺少有效的相机标定",
            (20, 20),
            color=(80, 180, 255),
        )
        return image
    scale_x = image.shape[1] / calibration.width
    scale_y = image.shape[0] / calibration.height
    for side in ("left", "right"):
        row = rows_by_side_time.get(side, {}).get(timestamp_ns)
        if row is None:
            continue
        color = _bgr(style["side"][side])
        baseline = _project_hand(
            row, "baseline_positions_ref", pose_matrix, calibration, scale_x, scale_y
        )
        candidate = _project_hand(
            row, "candidate_positions_ref", pose_matrix, calibration, scale_x, scale_y
        )
        if baseline is not None:
            _draw_skeleton(image, *baseline, color=color, candidate=False, alpha=0.78)
        if candidate is not None:
            alpha = 0.55 if row.get("candidate_kind") == "predicted" else 0.95
            _draw_skeleton(image, *candidate, color=color, candidate=True, alpha=alpha)
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (10, 8),
        (min(image.shape[1] - 10, 900), 126),
        (18, 18, 18),
        -1,
    )
    cv2.addWeighted(overlay, 0.64, image, 0.36, 0, dst=image)
    elapsed = (timestamp_ns - int(sample["start_timestamp_ns"])) / 1e9
    _text(image, f"{display_label} · {elapsed:5.2f} 秒", (20, 18), scale=0.7)
    _text(
        image,
        "原始数据：虚线 + 空心点    派生手部：实线 + 实心点",
        (20, 48),
        scale=0.54,
    )
    for line, side in enumerate(("left", "right")):
        row = rows_by_side_time.get(side, {}).get(timestamp_ns)
        if row is None:
            value = f"{SIDE_LABELS[side]}：没有比较数据"
        else:
            kind = row.get("candidate_kind") or row.get("candidate_status") or "unknown"
            kind_label = KIND_LABELS.get(str(kind), KIND_LABELS["unknown"])
            baseline_label = alignment_label(
                row.get("alignment_method"), row.get("alignment_failure_reason")
            )
            value = (
                f"{SIDE_LABELS[side]}［{kind_label}｜原始数据{baseline_label}］  "
                f"腕点 {_fmt(row.get('wrist_distance_mm'), ' mm')}  "
                f"手形 {_fmt(row.get('shape_difference_mm'), ' mm')}  "
                f"掌面 {_fmt(row.get('palm_angle_deg'), '°')}"
            )
        _text(image, value, (20, 73 + line * 24), scale=0.54,
              color=_bgr(style["side"][side]))
    _draw_status_strip(
        image, sample=sample, rows_by_side_time=rows_by_side_time,
        rgb_timestamps=rgb_timestamps, current_timestamp=timestamp_ns, style=style,
    )
    return image


def render_overlays(
    *,
    candidate_root: Path,
    comparison_path: Path,
    samples_path: Path,
    output_root: Path,
    camera_side: str = "left",
    camera_frame_id: str | None = None,
    overlay_width: int = 960,
    codec: str = "libx264",
    overlay_root: Path | None = None,
    rgb_stream_ids: list[str] | None = None,
) -> dict[str, Any]:
    if overlay_width <= 0 or overlay_width % 2:
        raise ValueError("overlay_width must be a positive even number")
    camera_root = candidate_root if overlay_root is None else overlay_root
    ensure_output_outside_datasets([candidate_root, camera_root], output_root)
    reader = PackageReader(camera_root)
    comparison = pq.read_table(comparison_path).to_pylist()
    samples = load_sampling_manifest(samples_path)
    style = load_style()
    comparison_by_trajectory: dict[int, dict[str, dict[int, dict[str, Any]]]] = {}
    for row in comparison:
        trajectory = int(row["trajectory_index"])
        comparison_by_trajectory.setdefault(trajectory, {}).setdefault(
            str(row["side"]), {}
        )[int(row["timestamp_ns"])] = row
    samples_by_trajectory: dict[int, list[dict[str, Any]]] = {}
    for sample in samples:
        samples_by_trajectory.setdefault(int(sample["trajectory_index"]), []).append(sample)
    selected_rgb: dict[int, str] = {}
    if rgb_stream_ids is not None:
        if not rgb_stream_ids or len(set(rgb_stream_ids)) != len(rgb_stream_ids):
            raise ValueError("overlay RGB selection must contain unique, non-empty Stream IDs")
        catalog = {str(stream["stream_id"]): stream for stream in reader.streams}
        for stream_id in rgb_stream_ids:
            stream = catalog.get(stream_id)
            if stream is None or stream.get("schema_id") != RGB_SCHEMA:
                raise ValueError(f"unknown or non-RGB overlay Stream: {stream_id}")
            trajectory = int(stream["trajectory_index"])
            if trajectory in selected_rgb:
                raise ValueError(f"multiple overlay RGB Streams selected for trajectory {trajectory}")
            selected_rgb[trajectory] = stream_id
        if set(selected_rgb) != set(samples_by_trajectory):
            raise ValueError("overlay RGB selection must cover exactly the sampled trajectories")
    trajectory_ids = {int(row["trajectory_index"]): row["trajectory_id"] for row in reader.trajectories}
    artifacts = []
    for trajectory_index, trajectory_samples in sorted(samples_by_trajectory.items()):
        if overlay_root is not None:
            expected_id = trajectory_ids.get(trajectory_index)
            comparison_ids = {
                row["trajectory_id"]
                for side_rows in comparison_by_trajectory.get(trajectory_index, {}).values()
                for row in side_rows.values()
            }
            if expected_id is None or comparison_ids != {expected_id}:
                raise ValueError(f"overlay trajectory identity differs from comparison: {trajectory_index}")
        rgb, pose_stream, calibration_stream = find_camera_bundle(
            reader, trajectory_index, camera_side=camera_side, camera_frame_id=camera_frame_id,
            rgb_stream_id=selected_rgb.get(trajectory_index),
        )
        rgb_metadata = reader.rgb_metadata(str(rgb["stream_id"]))
        timestamp_by_frame = {row["frame_index"]: row["timestamp_ns"] for row in rgb_metadata}
        rgb_timestamps = [row["timestamp_ns"] for row in rgb_metadata]
        expected_indices = set(timestamp_by_frame)
        for side, rows_by_time in comparison_by_trajectory.get(trajectory_index, {}).items():
            candidate_rows = [row for row in rows_by_time.values() if row.get("frame_index") is not None]
            actual_indices = {int(row["frame_index"]) for row in candidate_rows}
            if actual_indices != expected_indices:
                raise ValueError(
                    f"candidate {side} frame indices do not exactly match RGB Stream {rgb['stream_id']}"
                )
            for row in candidate_rows:
                if timestamp_by_frame[int(row["frame_index"])] != int(row["timestamp_ns"]):
                    raise ValueError(
                        f"candidate {side} timestamps do not exactly match RGB Stream {rgb['stream_id']}"
                    )
        deltas = np.diff(np.asarray(rgb_timestamps, dtype=np.int64))
        median_delta = int(np.median(deltas[deltas > 0]))
        rate = Fraction(1_000_000_000, median_delta).limit_denominator(1001)
        pose_rows = reader.component(str(pose_stream["stream_id"]), "camera_pose").to_pylist()
        pose_index = PoseIndex.from_rows(pose_rows)
        calibration_rows = reader.component(
            str(calibration_stream["stream_id"]), "camera_calibration"
        ).to_pylist()
        calibrations = parse_calibrations(str(calibration_stream["schema_id"]), calibration_rows)
        writers = [
            _ClipWriter(
                path=output_root / "overlays" / f"{sample['sample_id']}.mp4",
                sample=sample,
                display_label=clip_label(sample_index, len(trajectory_samples)),
                rate=rate,
                codec=codec,
            )
            for sample_index, sample in enumerate(trajectory_samples, start=1)
        ]
        wanted = {
            frame_index for frame_index, timestamp in timestamp_by_frame.items()
            if any(int(sample["start_timestamp_ns"]) <= timestamp <= int(sample["end_timestamp_ns"])
                   for sample in trajectory_samples)
        }
        try:
            for frame_index, frame in reader.iter_video_frames(str(rgb["stream_id"]), wanted):
                timestamp = timestamp_by_frame[frame_index]
                source = frame.to_ndarray(format="bgr24")
                output_height = int(round(source.shape[0] * overlay_width / source.shape[1] / 2) * 2)
                resized = cv2.resize(source, (overlay_width, output_height), interpolation=cv2.INTER_AREA)
                calibration = active_calibration(calibrations, timestamp)
                for writer in writers:
                    if (int(writer.sample["start_timestamp_ns"]) <= timestamp
                            <= int(writer.sample["end_timestamp_ns"])):
                        image = _render_frame(
                            resized.copy(), timestamp_ns=timestamp, sample=writer.sample,
                            display_label=writer.display_label,
                            pose_matrix=resolve_pose(pose_index, int(timestamp)),
                            calibration=calibration,
                            rows_by_side_time=comparison_by_trajectory.get(trajectory_index, {}),
                            rgb_timestamps=rgb_timestamps, style=style,
                        )
                        writer.write(image)
        finally:
            for writer in writers:
                writer.close()
        for writer in writers:
            if writer.frame_count == 0:
                raise ValueError(f"sample {writer.sample['sample_id']} selected no RGB frames")
            artifacts.append({
                **writer.sample,
                "camera_stream_id": str(rgb["stream_id"]),
                "camera_frame_id": str(rgb["camera_frame_id"]),
                "pixel_domain_id": str(rgb["pixel_domain_id"]),
                "calibration_stream_id": str(calibration_stream["stream_id"]),
                "calibration_schema_id": str(calibration_stream["schema_id"]),
                "relative_path": str(writer.path.relative_to(output_root)),
                "frame_count": writer.frame_count,
                "fps": float(rate),
            })
    manifest = {
        "format_version": 1,
        "camera_side": camera_side,
        "camera_frame_id": camera_frame_id,
        "camera_root": str(reader.root),
        "rgb_stream_ids": None if rgb_stream_ids is None else sorted(rgb_stream_ids),
        "camera_pose_alignment": camera_pose_alignment_policy(),
        "clips": artifacts,
    }
    atomic_write_json(output_root / "overlay_manifest.json", manifest)
    return manifest
