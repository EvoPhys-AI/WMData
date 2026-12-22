#!/usr/bin/env python3
"""Render a post-conversion WMData 3D + 2D human-review video.

Layout: fixed world 3D on the left, fixed behind-camera 3D at upper right,
and RGB plus registered-geometry overlay at lower right. Only published WMData
package objects are read. The renderer never consults raw/source/converter data.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wmdata_review_assets import FONT_PATH as DEFAULT_FONT_PATH

from wmdata_standard.validator import validate_dataset

try:
    from . import REPORT_SCHEMA
    from .common import (
        CALIBRATION_MODELS,
        CAMERA_POSE_SCHEMA,
        HAND_CONTENT_TYPES,
        JOINT_POSE_CONNECTIONS,
        JOINT_POSES_SCHEMA,
        LANDMARK_CONNECTIONS,
        LANDMARK_SCHEMA,
        MANO_FLAT_MEAN_SCHEMA,
        MANO_SCHEMA,
        MANO_SCHEMAS,
        MANO_WILOR_SCHEMA,
        RGB_SCHEMA,
        WRIST_SCHEMA,
        CalibrationSample,
        HandGeometrySample,
        PackageReader,
        calibration_samples,
        ensure_output_outside_dataset,
        hand_geometry_samples,
        nearest_indices,
        pose9_to_matrix,
        project_camera_points,
        transform_reference_to_camera,
        unproject_pixels,
    )
except ImportError:  # direct script execution
    from __init__ import REPORT_SCHEMA
    from common import (
        CALIBRATION_MODELS,
        CAMERA_POSE_SCHEMA,
        HAND_CONTENT_TYPES,
        JOINT_POSE_CONNECTIONS,
        JOINT_POSES_SCHEMA,
        LANDMARK_CONNECTIONS,
        LANDMARK_SCHEMA,
        MANO_FLAT_MEAN_SCHEMA,
        MANO_SCHEMA,
        MANO_SCHEMAS,
        MANO_WILOR_SCHEMA,
        RGB_SCHEMA,
        WRIST_SCHEMA,
        CalibrationSample,
        HandGeometrySample,
        PackageReader,
        calibration_samples,
        ensure_output_outside_dataset,
        hand_geometry_samples,
        nearest_indices,
        pose9_to_matrix,
        project_camera_points,
        transform_reference_to_camera,
        unproject_pixels,
    )


_FONT_PATH = DEFAULT_FONT_PATH

BGR = {
    "background": (18, 21, 27),
    "panel": (25, 29, 37),
    "grid": (55, 61, 72),
    "muted": (150, 157, 170),
    "text": (232, 235, 241),
    "cyan": (230, 190, 70),
    "orange": (55, 155, 245),
    "yellow": (70, 225, 245),
    "green": (95, 210, 105),
    "red": (70, 70, 245),
    "purple": (215, 90, 205),
    "blue": (230, 130, 55),
    "left": (245, 125, 65),
    "right": (65, 175, 255),
}


@dataclass(frozen=True)
class PoseSample:
    timestamp_ns: int
    status: str
    transform_r_from_c: np.ndarray | None


@dataclass(frozen=True)
class HandTrack:
    stream_id: str
    schema_id: str
    side: str
    timestamps_ns: np.ndarray
    samples: tuple[HandGeometrySample, ...]
    connections: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ActiveHand:
    track: HandTrack
    sample: HandGeometrySample
    delta_ns: int


@dataclass(frozen=True)
class Selection:
    reader: PackageReader
    dataset_id: str
    dataset_version: str
    trajectory_index: int
    trajectory_id: str
    rgb_stream: dict[str, Any]
    pose_stream: dict[str, Any]
    calibration_stream: dict[str, Any] | None
    rgb_rows: list[dict[str, Any]]
    poses: tuple[PoseSample, ...]
    calibrations: tuple[CalibrationSample, ...]
    hands: tuple[HandTrack, ...]


@dataclass(frozen=True)
class View:
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray


@dataclass(frozen=True)
class Alert:
    severity: str
    text: str


def configure_font(path: Path) -> None:
    global _FONT_PATH
    _FONT_PATH = path.expanduser().resolve(strict=True)
    font_for.cache_clear()
    text_mask.cache_clear()
    font_for(16)


@lru_cache(maxsize=32)
def font_for(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_FONT_PATH), size=max(8, size))


@lru_cache(maxsize=4096)
def text_mask(text: str, size: int) -> np.ndarray:
    font = font_for(size)
    left, top, right, bottom = font.getbbox(text)
    width, height = max(1, right - left), max(1, bottom - top)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
    return np.asarray(mask)


def put_text(image: np.ndarray, text: str, xy: tuple[int, int], color: tuple[int, int, int], size: int = 16) -> None:
    if not text:
        return
    mask = text_mask(text, size)
    x, y = xy
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image.shape[1], x + mask.shape[1]), min(image.shape[0], y + mask.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    mask_view = mask[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)[:, :, None] / 255.0
    region = image[y0:y1, x0:x1].astype(np.float32)
    foreground = np.asarray(color, dtype=np.float32)[None, None, :]
    image[y0:y1, x0:x1] = np.round(region * (1.0 - mask_view) + foreground * mask_view).astype(np.uint8)


def normalize(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return value / norm


def parse_up(value: str) -> np.ndarray:
    mapping = {
        "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
        "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0),
        "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
    }
    try:
        return np.asarray(mapping[value.lower()], dtype=np.float64)
    except KeyError as exc:
        raise ValueError("--display-up must be +x/-x/+y/-y/+z/-z") from exc


def choose_one(rows: Sequence[dict[str, Any]], requested: str | None, label: str) -> dict[str, Any]:
    if requested is not None:
        matches = [row for row in rows if str(row["stream_id"]) == requested]
        if len(matches) != 1:
            raise ValueError(f"unknown {label} stream_id {requested!r}")
        return matches[0]
    if len(rows) != 1:
        choices = ", ".join(str(row["stream_id"]) for row in rows) or "none"
        raise ValueError(f"select --{label}-stream-id; candidates: {choices}")
    return rows[0]


def choose_trajectory(rows: Sequence[dict[str, Any]], index: int | None, trajectory_id: str | None) -> dict[str, Any]:
    if index is not None:
        matches = [row for row in rows if int(row["trajectory_index"]) == index]
    elif trajectory_id is not None:
        matches = [row for row in rows if str(row["trajectory_id"]) == trajectory_id]
    elif len(rows) == 1:
        matches = list(rows)
    else:
        raise ValueError("select --trajectory-index or --trajectory-id")
    if len(matches) != 1:
        raise ValueError(f"expected one trajectory, found {len(matches)}")
    return matches[0]


def load_qc_report(path: Path | None, reader: PackageReader) -> dict[str, Any] | None:
    if path is None:
        return None
    report = json.loads(path.expanduser().resolve(strict=True).read_text(encoding="utf-8"))
    if report.get("report_schema") != REPORT_SCHEMA:
        raise ValueError(f"QC report must use {REPORT_SCHEMA}")
    report_dataset = report.get("dataset") or {}
    for key in ("wmdata_version", "dataset_id", "dataset_version"):
        if report_dataset.get(key) != reader.dataset.get(key):
            raise ValueError(f"QC report {key} does not match Dataset Root")
    return report


def find_event(report: dict[str, Any] | None, event_id: str | None) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if event_id is None:
        return None
    if report is None:
        raise ValueError("--event-id requires --qc-report")
    matches = [
        (trajectory, item)
        for trajectory in report.get("trajectories", [])
        for item in trajectory.get("events", [])
        if item.get("event_id") == event_id
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one event {event_id!r}, found {len(matches)}")
    return matches[0]


def load_selection(reader: PackageReader, args: argparse.Namespace, selected_event: tuple[dict[str, Any], dict[str, Any]] | None) -> Selection:
    event_trajectory, event = selected_event if selected_event is not None else (None, None)
    trajectory_index = int(event_trajectory["trajectory_index"]) if event_trajectory is not None else args.trajectory_index
    trajectory_id = None if event_trajectory is not None else args.trajectory_id
    trajectory = choose_trajectory(reader.trajectories, trajectory_index, trajectory_id)
    streams = reader.trajectory_streams(int(trajectory["trajectory_index"]))
    rgb_rows_meta = [row for row in streams if row.get("schema_id") == RGB_SCHEMA]
    event_rgb = event.get("rgb_stream_id") if event is not None else None
    rgb_stream = choose_one(rgb_rows_meta, args.rgb_stream_id or event_rgb, "rgb")
    pose_candidates = [
        row for row in streams
        if row.get("schema_id") == CAMERA_POSE_SCHEMA
        and row.get("camera_frame_id") == rgb_stream.get("camera_frame_id")
    ]
    pose_stream = choose_one(pose_candidates, args.pose_stream_id, "pose")
    calibration_candidates = [
        row for row in streams
        if row.get("schema_id") in CALIBRATION_MODELS
        and row.get("camera_frame_id") == rgb_stream.get("camera_frame_id")
        and row.get("pixel_domain_id") == rgb_stream.get("pixel_domain_id")
    ]
    if args.calibration_stream_id is not None:
        calibration_stream = choose_one(calibration_candidates, args.calibration_stream_id, "calibration")
    elif len(calibration_candidates) == 1:
        calibration_stream = calibration_candidates[0]
    elif len(calibration_candidates) == 0:
        calibration_stream = None
    else:
        choices = ", ".join(str(row["stream_id"]) for row in calibration_candidates)
        raise ValueError(f"select --calibration-stream-id; candidates: {choices}")

    rgb_rows = reader.rgb_metadata(str(rgb_stream["stream_id"]))
    rgb_rows.sort(key=lambda row: int(row["frame_index"]))
    pose_rows = reader.component(str(pose_stream["stream_id"]), "camera_pose").to_pylist()
    pose_rows.sort(key=lambda row: int(row["timestamp_ns"]))
    poses: list[PoseSample] = []
    for row in pose_rows:
        transform = None
        if row.get("status") == "valid" and row.get("pose9") is not None:
            transform = pose9_to_matrix(row["pose9"])
        poses.append(PoseSample(int(row["timestamp_ns"]), str(row["status"]), transform))

    calibrations: tuple[CalibrationSample, ...] = ()
    if calibration_stream is not None:
        calibration_rows = reader.component(str(calibration_stream["stream_id"]), "camera_calibration").to_pylist()
        calibrations = calibration_samples(str(calibration_stream["schema_id"]), calibration_rows)

    hands: list[HandTrack] = []
    for stream in sorted(
        (row for row in streams if row.get("schema_id") in HAND_CONTENT_TYPES),
        key=lambda row: (str(row.get("side")), str(row.get("schema_id")), str(row["stream_id"])),
    ):
        schema_id = str(stream["schema_id"])
        rows = reader.component(str(stream["stream_id"]), HAND_CONTENT_TYPES[schema_id]).to_pylist()
        samples = hand_geometry_samples(schema_id, rows)
        connections = LANDMARK_CONNECTIONS if schema_id == LANDMARK_SCHEMA else (
            JOINT_POSE_CONNECTIONS if schema_id == JOINT_POSES_SCHEMA else ()
        )
        hands.append(HandTrack(
            stream_id=str(stream["stream_id"]),
            schema_id=schema_id,
            side=str(stream["side"]),
            timestamps_ns=np.asarray([sample.timestamp_ns for sample in samples], dtype=np.int64),
            samples=samples,
            connections=connections,
        ))
    if not rgb_rows or not poses:
        raise ValueError("selected view has no RGB metadata or camera pose samples")
    return Selection(
        reader=reader,
        dataset_id=str(reader.dataset["dataset_id"]),
        dataset_version=str(reader.dataset["dataset_version"]),
        trajectory_index=int(trajectory["trajectory_index"]),
        trajectory_id=str(trajectory["trajectory_id"]),
        rgb_stream=rgb_stream,
        pose_stream=pose_stream,
        calibration_stream=calibration_stream,
        rgb_rows=rgb_rows,
        poses=tuple(poses),
        calibrations=calibrations,
        hands=tuple(hands),
    )


def valid_pose_indices(poses: Sequence[PoseSample]) -> np.ndarray:
    return np.asarray([index for index, sample in enumerate(poses) if sample.transform_r_from_c is not None], dtype=np.int64)


def nearest_valid_pose(poses: Sequence[PoseSample], timestamp_ns: int) -> tuple[PoseSample, int, int]:
    valid = valid_pose_indices(poses)
    if not len(valid):
        raise ValueError("selected camera_pose Stream has no valid samples")
    timestamps = np.asarray([poses[index].timestamp_ns for index in valid], dtype=np.int64)
    position = int(nearest_indices(timestamps, np.asarray([timestamp_ns], dtype=np.int64))[0])
    index = int(valid[position])
    return poses[index], index, poses[index].timestamp_ns - timestamp_ns


def active_calibration(calibrations: Sequence[CalibrationSample], timestamp_ns: int) -> CalibrationSample | None:
    if not calibrations:
        return None
    timestamps = np.asarray([sample.timestamp_ns for sample in calibrations], dtype=np.int64)
    index = int(np.searchsorted(timestamps, timestamp_ns, side="right")) - 1
    if index < 0 or calibrations[index].status != "valid":
        return None
    return calibrations[index]


def active_hands(tracks: Sequence[HandTrack], timestamp_ns: int, max_delta_ns: int) -> tuple[ActiveHand, ...]:
    result: list[ActiveHand] = []
    for track in tracks:
        if not len(track.timestamps_ns):
            continue
        index = int(nearest_indices(track.timestamps_ns, np.asarray([timestamp_ns], dtype=np.int64))[0])
        sample = track.samples[index]
        delta = sample.timestamp_ns - timestamp_ns
        if sample.status == "valid" and sample.points_ref is not None and abs(delta) <= max_delta_ns:
            result.append(ActiveHand(track, sample, delta))
    return tuple(result)


def active_report_events(report: dict[str, Any] | None, selection: Selection) -> tuple[dict[str, Any], ...]:
    if report is None:
        return ()
    matches = [row for row in report.get("trajectories", []) if int(row["trajectory_index"]) == selection.trajectory_index]
    return tuple(matches[0].get("events", [])) if len(matches) == 1 else ()


def event_alert(item: dict[str, Any]) -> Alert:
    metrics = item.get("metrics") or {}
    event_type = str(item.get("event_type"))
    text = str(item.get("message_zh") or event_type)
    if event_type == "rgb_capture_gap":
        text = f"RGB 真实时间中断 {int(metrics.get('delta_ns', 0)) / 1e6:.0f} 毫秒"
    elif event_type in {"hand_root_motion_outlier", "hand_non_root_motion_outlier"}:
        text = f"手部速度异常 {float(metrics.get('speed_mps', 0.0)):.1f} 米/秒"
    elif event_type == "camera_pose_sync":
        text = f"RGB–pose 相差 {int(metrics.get('absolute_delta_ns', 0)) / 1e6:.1f} 毫秒"
    elif event_type == "video_freeze":
        text = f"画面冻结候选 {int(metrics.get('duration_ns', 0)) / 1e9:.1f} 秒"
    return Alert(str(item.get("severity") or "warning"), text)


def alerts_at_frame(events: Sequence[dict[str, Any]], rgb_stream_id: str, frame_index: int, timestamp_ns: int, hold_frames: int) -> list[Alert]:
    result: list[Alert] = []
    for item in events:
        if item.get("rgb_stream_id") is not None and item.get("rgb_stream_id") != rgb_stream_id:
            continue
        if "frame_index" in item:
            start = int(item.get("review_frame_start", int(item["frame_index"]) - hold_frames))
            end = int(item.get("review_frame_end", int(item["frame_index"]) + hold_frames))
            active = start <= frame_index <= end
        else:
            active = abs(int(item["timestamp_ns"]) - timestamp_ns) <= 500_000_000
        if active:
            result.append(event_alert(item))
    return sorted(result, key=lambda item: {"error": 0, "warning": 1}.get(item.severity, 2))


def trajectory_basis(positions: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = positions - np.mean(positions, axis=0)
    horizontal = centered - np.outer(centered @ up, up)
    if len(horizontal) >= 2 and np.linalg.norm(horizontal) > 1e-9:
        _, _, vt = np.linalg.svd(horizontal, full_matrices=False)
        forward = vt[0] - float(np.dot(vt[0], up)) * up
    else:
        forward = np.array([0.0, 0.0, 1.0])
        forward -= float(np.dot(forward, up)) * up
    if np.linalg.norm(forward) <= 1e-9:
        forward = np.array([1.0, 0.0, 0.0])
        forward -= float(np.dot(forward, up)) * up
    forward = normalize(forward)
    side = normalize(np.cross(forward, up))
    return forward, side


def world_view(positions: np.ndarray, up: np.ndarray) -> View:
    center = np.median(positions, axis=0)
    forward, side = trajectory_basis(positions, up)
    span = max(1.2, float(np.percentile(np.linalg.norm(positions - center, axis=1), 90)) * 2.2)
    eye = center - 0.85 * span * forward + 0.85 * span * side + 0.65 * span * up
    return View(eye, center, up)


def behind_view(anchor: np.ndarray) -> View:
    position = anchor[:3, 3]
    forward = normalize(anchor[:3, 2])
    screen_up = normalize(-anchor[:3, 1])
    return View(position - 1.6 * forward + 0.45 * screen_up, position + 0.85 * forward, screen_up)


def project_view(points: np.ndarray, view: View, rect: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    forward = normalize(view.target - view.eye)
    right = normalize(np.cross(forward, view.up))
    up = normalize(np.cross(right, forward))
    relative = np.asarray(points, dtype=np.float64) - view.eye
    camera = np.column_stack((relative @ right, relative @ up, relative @ forward))
    depth = camera[:, 2]
    x0, y0, width, height = rect
    focal = 0.85 * min(width, height)
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    valid = depth > 1e-6
    pixels[valid, 0] = x0 + width / 2 + focal * camera[valid, 0] / depth[valid]
    pixels[valid, 1] = y0 + height / 2 - focal * camera[valid, 1] / depth[valid]
    return pixels, depth


def draw_polyline_3d(canvas: np.ndarray, points: np.ndarray, view: View, rect: tuple[int, int, int, int], color: tuple[int, int, int], thickness: int = 2) -> None:
    pixels, depth = project_view(points, view, rect)
    for index in range(len(points) - 1):
        if depth[index] > 0.02 and depth[index + 1] > 0.02 and np.isfinite(pixels[index:index + 2]).all():
            cv2.line(canvas, tuple(np.round(pixels[index]).astype(int)), tuple(np.round(pixels[index + 1]).astype(int)), color, thickness, cv2.LINE_AA)


def draw_axes_3d(canvas: np.ndarray, transform: np.ndarray, view: View, rect: tuple[int, int, int, int], scale: float, labels: bool = False) -> None:
    origin = transform[:3, 3]
    for axis, color, label in ((0, BGR["red"], "X"), (1, BGR["green"], "Y"), (2, BGR["blue"], "Z")):
        points = np.vstack((origin, origin + scale * transform[:3, axis]))
        pixels, depth = project_view(points, view, rect)
        if np.all(depth > 0.02):
            start, end = np.round(pixels).astype(int)
            cv2.arrowedLine(canvas, tuple(start), tuple(end), color, 2, cv2.LINE_AA, tipLength=0.2)
            if labels:
                put_text(canvas, label, tuple(end + np.array([3, -3])), color, 13)


def hand_color(hand: ActiveHand) -> tuple[int, int, int]:
    if hand.track.schema_id == WRIST_SCHEMA:
        return BGR["purple"]
    if hand.track.schema_id in MANO_SCHEMAS:
        return BGR["cyan"]
    return BGR[hand.track.side]


def hand_label(hand: ActiveHand) -> str:
    prefix = "左" if hand.track.side == "left" else "右"
    suffix = {
        LANDMARK_SCHEMA: "L21",
        JOINT_POSES_SCHEMA: "J25",
        WRIST_SCHEMA: "腕",
        MANO_SCHEMA: "MANO根",
        MANO_FLAT_MEAN_SCHEMA: "MANO-F根",
        MANO_WILOR_SCHEMA: "WiLoR腕",
    }[hand.track.schema_id]
    return prefix + suffix


def wrist_arrow(sample: ActiveHand, length: float = 0.07) -> np.ndarray | None:
    if sample.track.schema_id not in {WRIST_SCHEMA, JOINT_POSES_SCHEMA} or sample.sample.root_pose_ref is None:
        return None
    origin = sample.sample.root_pose_ref[:3, 3]
    return np.vstack((origin, origin - length * sample.sample.root_pose_ref[:3, 2]))


def draw_hand_3d(canvas: np.ndarray, hand: ActiveHand, view: View, rect: tuple[int, int, int, int]) -> None:
    points = hand.sample.points_ref
    if points is None:
        return
    pixels, depth = project_view(points, view, rect)
    valid = (depth > 0.02) & np.isfinite(pixels).all(axis=1)
    color = hand_color(hand)
    for first, second in hand.track.connections:
        if valid[first] and valid[second]:
            cv2.line(canvas, tuple(np.round(pixels[first]).astype(int)), tuple(np.round(pixels[second]).astype(int)), color, 2, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        if valid[index]:
            cv2.circle(canvas, tuple(np.round(pixel).astype(int)), 4 if index == 0 else 3, color, -1, cv2.LINE_AA)
    if len(valid) and valid[0]:
        put_text(canvas, hand_label(hand), tuple(np.round(pixels[0]).astype(int) + np.array([6, -6])), color, 13)
    arrow = wrist_arrow(hand)
    if arrow is not None:
        arrow_pixels, arrow_depth = project_view(arrow, view, rect)
        if np.all(arrow_depth > 0.02):
            start, end = np.round(arrow_pixels).astype(int)
            cv2.arrowedLine(canvas, tuple(start), tuple(end), BGR["purple"], 4, cv2.LINE_AA, tipLength=0.25)
            put_text(canvas, "腕向", tuple(end + np.array([4, -4])), BGR["purple"], 13)
    if hand.track.schema_id in MANO_SCHEMAS and hand.sample.root_pose_ref is not None:
        draw_axes_3d(canvas, hand.sample.root_pose_ref, view, rect, 0.05)


def camera_frustum_segments(
    pose_r_from_c: np.ndarray,
    calibration: CalibrationSample,
    depth: float = 0.28,
) -> tuple[np.ndarray, ...]:
    corners = np.asarray([
        [0.0, 0.0],
        [calibration.width - 1.0, 0.0],
        [calibration.width - 1.0, calibration.height - 1.0],
        [0.0, calibration.height - 1.0],
    ])
    rays, valid = unproject_pixels(corners, calibration)
    if not np.all(valid):
        return ()
    center = pose_r_from_c[:3, 3]
    rotation = pose_r_from_c[:3, :3]
    corners_ref = (rotation @ (rays * depth).T).T + center
    segments = [np.vstack((center, corner)) for corner in corners_ref]
    segments.extend(
        np.vstack((corners_ref[index], corners_ref[(index + 1) % 4]))
        for index in range(4)
    )
    return tuple(segments)


def draw_3d_panel(canvas: np.ndarray, rect: tuple[int, int, int, int], title: str, view: View, pose_positions: np.ndarray, current_pose: np.ndarray, calibration: CalibrationSample | None, hands: Sequence[ActiveHand], draw_hands: bool) -> None:
    x0, y0, width, height = rect
    cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), BGR["panel"], -1)
    step = max(1, len(pose_positions) // 1200)
    draw_polyline_3d(canvas, pose_positions[::step], view, rect, (75, 82, 96), 1)
    current = current_pose[:3, 3]
    up = view.up
    forward, side = trajectory_basis(pose_positions, up)
    center = current - up * float(np.dot(current, up))
    scale = max(1.0, float(np.percentile(np.linalg.norm(pose_positions - np.median(pose_positions, axis=0), axis=1), 90)))
    for offset in np.linspace(-scale, scale, 9):
        draw_polyline_3d(canvas, np.vstack((center + offset * side - scale * forward, center + offset * side + scale * forward)), view, rect, BGR["grid"], 1)
        draw_polyline_3d(canvas, np.vstack((center + offset * forward - scale * side, center + offset * forward + scale * side)), view, rect, BGR["grid"], 1)
    draw_axes_3d(canvas, current_pose, view, rect, 0.25, labels=True)
    if calibration is not None:
        for segment in camera_frustum_segments(current_pose, calibration):
            draw_polyline_3d(canvas, segment, view, rect, BGR["yellow"], 2)
    else:
        optical = np.vstack((current, current + 0.35 * current_pose[:3, 2]))
        pixels, depth = project_view(optical, view, rect)
        if np.all(depth > 0.02):
            start, end = np.round(pixels).astype(int)
            cv2.arrowedLine(canvas, tuple(start), tuple(end), BGR["yellow"], 3, cv2.LINE_AA, tipLength=0.22)
    if draw_hands:
        for hand in hands:
            draw_hand_3d(canvas, hand, view, rect)
    put_text(canvas, title, (x0 + 12, y0 + 10), BGR["text"], 16)


def fit_image(frame: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[np.ndarray, float, int, int]:
    x0, y0, width, height = rect
    source_h, source_w = frame.shape[:2]
    scale = min(width / source_w, height / source_h)
    target_w, target_h = max(1, int(round(source_w * scale))), max(1, int(round(source_h * scale)))
    resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return resized, scale, x0 + (width - target_w) // 2, y0 + (height - target_h) // 2


def _visible_camera_points(camera: np.ndarray, pixels: np.ndarray, calibration: CalibrationSample) -> np.ndarray:
    distance = np.linalg.norm(camera, axis=1) if calibration.model == "double_sphere" else camera[:, 2]
    return (distance > 0.02) & np.isfinite(pixels).all(axis=1)


def draw_hand_2d(image: np.ndarray, hand: ActiveHand, pose: np.ndarray, calibration: CalibrationSample, scale: float) -> tuple[int, int]:
    points_ref = hand.sample.points_ref
    if points_ref is None:
        return 0, 0
    camera = transform_reference_to_camera(points_ref, pose)
    pixels, _ = project_camera_points(camera, calibration)
    pixels *= scale
    valid = _visible_camera_points(camera, pixels, calibration)
    inside = valid & (pixels[:, 0] >= 0) & (pixels[:, 0] < image.shape[1]) & (pixels[:, 1] >= 0) & (pixels[:, 1] < image.shape[0])
    color = hand_color(hand)
    for first, second in hand.track.connections:
        if valid[first] and valid[second]:
            cv2.line(image, tuple(np.round(pixels[first]).astype(int)), tuple(np.round(pixels[second]).astype(int)), color, 3, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        if inside[index]:
            cv2.circle(image, tuple(np.round(pixel).astype(int)), 4 if index == 0 else 3, color, -1, cv2.LINE_AA)
    if len(inside) and inside[0]:
        put_text(image, hand_label(hand), tuple(np.round(pixels[0]).astype(int) + np.array([5, -5])), color, 13)
    arrow = wrist_arrow(hand)
    if arrow is not None:
        arrow_camera = transform_reference_to_camera(arrow, pose)
        arrow_pixels, _ = project_camera_points(arrow_camera, calibration)
        arrow_pixels *= scale
        if np.all(_visible_camera_points(arrow_camera, arrow_pixels, calibration)):
            start, end = np.round(arrow_pixels).astype(int)
            cv2.arrowedLine(image, tuple(start), tuple(end), BGR["purple"], 4, cv2.LINE_AA, tipLength=0.25)
            put_text(image, "腕向", tuple(end + np.array([4, -4])), BGR["purple"], 13)
    if hand.track.schema_id in MANO_SCHEMAS and hand.sample.root_pose_ref is not None:
        origin = hand.sample.root_pose_ref[:3, 3]
        axis_points = np.vstack((origin, *(origin + 0.05 * hand.sample.root_pose_ref[:3, i] for i in range(3))))
        axis_camera = transform_reference_to_camera(axis_points, pose)
        axis_pixels, _ = project_camera_points(axis_camera, calibration)
        axis_pixels *= scale
        axis_valid = _visible_camera_points(axis_camera, axis_pixels, calibration)
        if axis_valid[0]:
            for index, color_axis in enumerate((BGR["red"], BGR["green"], BGR["blue"]), start=1):
                if axis_valid[index]:
                    cv2.line(image, tuple(np.round(axis_pixels[0]).astype(int)), tuple(np.round(axis_pixels[index]).astype(int)), color_axis, 2, cv2.LINE_AA)
    return int(np.count_nonzero(inside)), len(inside)


def draw_image_panel(canvas: np.ndarray, rect: tuple[int, int, int, int], frame_bgr: np.ndarray, frame_index: int, timestamp_ns: int, pose: np.ndarray, pose_delta_ns: int, calibration: CalibrationSample | None, hands: Sequence[ActiveHand]) -> dict[str, tuple[int, int]]:
    x0, y0, width, height = rect
    cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), BGR["panel"], -1)
    image, scale, image_x, image_y = fit_image(frame_bgr, rect)
    counts: dict[str, tuple[int, int]] = {}
    if calibration is not None:
        for hand in hands:
            counts[hand.track.stream_id] = draw_hand_2d(image, hand, pose, calibration, scale)
        principal = np.asarray([calibration.parameters["cx"], calibration.parameters["cy"]]) * scale
        cv2.drawMarker(image, tuple(np.round(principal).astype(int)), BGR["yellow"], cv2.MARKER_CROSS, 16, 2)
    canvas[image_y:image_y + image.shape[0], image_x:image_x + image.shape[1]] = image
    cv2.rectangle(canvas, (image_x + 7, image_y + 7), (image_x + min(image.shape[1] - 7, 560), image_y + 74), (8, 10, 14), -1)
    put_text(canvas, "2D RGB + 标准几何投影", (image_x + 14, image_y + 12), BGR["text"], 15)
    put_text(canvas, f"帧 {frame_index}  真实时间 {timestamp_ns / 1e9:.3f} 秒  pose差 {pose_delta_ns / 1e6:+.1f} 毫秒", (image_x + 14, image_y + 38), BGR["muted"], 13)
    if calibration is None:
        put_text(canvas, "无有效 calibration：2D 投影不可用（这不等于 Core 不合格）", (image_x + 14, image_y + 58), BGR["yellow"], 13)
    return counts


def draw_status(canvas: np.ndarray, rect: tuple[int, int, int, int], alerts: Sequence[Alert]) -> None:
    x0, y0, width, height = rect
    cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (23, 27, 34), -1)
    if not alerts:
        color, text = BGR["green"], "当前帧：未发现质检异常"
    else:
        primary = alerts[0]
        color = BGR["red"] if primary.severity == "error" else BGR["yellow"]
        label = "错误" if primary.severity == "error" else "警告"
        text = f"{label}：{primary.text}"
    cv2.rectangle(canvas, (x0, y0), (x0 + 7, y0 + height), color, -1)
    put_text(canvas, text, (x0 + 17, y0 + 13), color, 17)


def draw_timeline(canvas: np.ndarray, rect: tuple[int, int, int, int], current_timestamp_ns: int, rgb_ts: np.ndarray, pose_ts: np.ndarray, calibrations: Sequence[CalibrationSample], hand_tracks: Sequence[HandTrack], events: Sequence[dict[str, Any]]) -> None:
    x0, y0, width, height = rect
    cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (20, 23, 30), -1)
    streams: list[tuple[str, np.ndarray, tuple[int, int, int]]] = [
        ("RGB", rgb_ts, BGR["cyan"]), ("POSE", pose_ts, BGR["orange"]),
    ]
    if calibrations:
        streams.append(("CAL", np.asarray([sample.timestamp_ns for sample in calibrations], dtype=np.int64), BGR["yellow"]))
    for hand in hand_tracks:
        short = {
            LANDMARK_SCHEMA: "L21",
            JOINT_POSES_SCHEMA: "J25",
            WRIST_SCHEMA: "WR",
            MANO_SCHEMA: "MANO",
            MANO_FLAT_MEAN_SCHEMA: "MANO-F",
            MANO_WILOR_SCHEMA: "WiLoR",
        }[hand.schema_id]
        color = BGR["purple"] if hand.schema_id == WRIST_SCHEMA else (
            BGR["cyan"] if hand.schema_id in MANO_SCHEMAS else BGR[hand.side]
        )
        streams.append((("L" if hand.side == "left" else "R") + "-" + short, hand.timestamps_ns, color))
    all_times = [times for _, times, _ in streams if len(times)]
    first, last = min(int(times[0]) for times in all_times), max(int(times[-1]) for times in all_times)
    duration = max(1, last - first)
    rail_x0, rail_x1 = x0 + 70, x0 + width - 16
    def x_for(timestamp: int) -> int:
        return int(round(rail_x0 + (timestamp - first) / duration * (rail_x1 - rail_x0)))
    row_height = max(10, min(18, (height - 16) // max(1, len(streams))))
    for index, (label, times, color) in enumerate(streams):
        y = y0 + 8 + index * row_height
        put_text(canvas, label, (x0 + 8, y - 4), color, 11)
        cv2.line(canvas, (rail_x0, y + 4), (rail_x1, y + 4), BGR["grid"], 1)
        step = max(1, len(times) // max(1, rail_x1 - rail_x0))
        for timestamp in times[::step]:
            cv2.circle(canvas, (x_for(int(timestamp)), y + 4), 1, color, -1)
    cursor = x_for(current_timestamp_ns)
    cv2.line(canvas, (cursor, y0 + 3), (cursor, y0 + height - 3), BGR["text"], 2)
    for item in events:
        timestamp = int(item["timestamp_ns"])
        if first <= timestamp <= last:
            color = BGR["red"] if item.get("severity") == "error" else BGR["yellow"]
            cv2.circle(canvas, (x_for(timestamp), y0 + 4), 4, color, -1)


def create_encoder(path: Path, width: int, height: int, fps: int, crf: int, preset: str) -> tuple[Any, Any]:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=Fraction(fps, 1))
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    stream.options = {"crf": str(crf), "preset": preset}
    return container, stream


def encode(container: Any, stream: Any, canvas: np.ndarray) -> None:
    for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")):
        container.mux(packet)


def close_encoder(container: Any, stream: Any) -> None:
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def render(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = args.dataset_root.expanduser().resolve(strict=True)
    ensure_output_outside_dataset(dataset_root, args.output)
    configure_font(args.font_path)
    conformance = validate_dataset(dataset_root, deep=False)
    if not conformance.ok and not args.allow_nonconformant:
        raise ValueError("WMData conformance failed; inspect wmdata-validate output or use --allow-nonconformant for diagnosis")
    reader = PackageReader(dataset_root)
    report = load_qc_report(args.qc_report, reader)
    selected_event = find_event(report, args.event_id)
    selection = load_selection(reader, args, selected_event)
    events = active_report_events(report, selection)

    rgb_ts = np.asarray([int(row["timestamp_ns"]) for row in selection.rgb_rows], dtype=np.int64)
    frame_indices = np.asarray([int(row["frame_index"]) for row in selection.rgb_rows], dtype=np.int64)
    if selected_event is not None:
        item = selected_event[1]
        if "frame_index" in item and item.get("rgb_stream_id") == selection.rgb_stream["stream_id"]:
            start_frame = int(item.get("review_frame_start", item["frame_index"]))
            end_frame = int(item.get("review_frame_end", item["frame_index"]))
        else:
            center = int(nearest_indices(rgb_ts, np.asarray([int(item["timestamp_ns"])], dtype=np.int64))[0])
            start_frame, end_frame = max(0, center - args.event_context_frames), center + args.event_context_frames
    else:
        start_frame = args.start_frame
        end_frame = start_frame + (args.num_frames - 1) * args.stride
    wanted = {int(index) for index in frame_indices if start_frame <= index <= end_frame and (index - start_frame) % args.stride == 0}
    if not wanted:
        raise ValueError("selected frame range is empty")

    valid_poses = [sample.transform_r_from_c for sample in selection.poses if sample.transform_r_from_c is not None]
    pose_positions = np.vstack([transform[:3, 3] for transform in valid_poses])
    display_up = parse_up(args.display_up)
    fixed_world = world_view(pose_positions, display_up)
    anchor_timestamp = int(rgb_ts[min(wanted)])
    anchor_pose, _, _ = nearest_valid_pose(selection.poses, anchor_timestamp)
    fixed_behind = behind_view(anchor_pose.transform_r_from_c)
    output_container, output_stream = create_encoder(args.output, args.width, args.height, args.output_fps, args.crf, args.preset)
    top_height, status_height, timeline_height = 40, 54, 150
    main_height = args.height - top_height - status_height - timeline_height
    left_width = int(round(args.width * 0.55))
    right_width = args.width - left_width
    right_top_height = int(round(main_height * 0.40))
    status_rect = (0, top_height, args.width, status_height)
    left_rect = (0, top_height + status_height, left_width, main_height)
    top_right_rect = (left_width, top_height + status_height, right_width, right_top_height)
    image_rect = (left_width, top_height + status_height + right_top_height, right_width, main_height - right_top_height)
    timeline_rect = (0, top_height + status_height + main_height, args.width, timeline_height)
    rgb_by_frame = {int(row["frame_index"]): row for row in selection.rgb_rows}
    max_hand_delta_ns = int(round(args.max_hand_dt_ms * 1e6))
    rendered = 0
    encoded_frames = 0
    selected_indices = sorted(wanted)
    selected_order = {frame_index: index for index, frame_index in enumerate(selected_indices)}
    selected_timestamps = {
        frame_index: int(rgb_by_frame[frame_index]["timestamp_ns"])
        for frame_index in selected_indices
    }
    inside_counts: dict[str, list[int]] = {track.stream_id: [0, 0] for track in selection.hands}
    try:
        for frame_index, video_frame in reader.iter_video_frames(str(selection.rgb_stream["stream_id"]), wanted):
            metadata = rgb_by_frame[frame_index]
            timestamp_ns = int(metadata["timestamp_ns"])
            pose_sample, _, pose_delta_ns = nearest_valid_pose(selection.poses, timestamp_ns)
            pose = pose_sample.transform_r_from_c
            calibration = active_calibration(selection.calibrations, timestamp_ns)
            hands = () if args.no_hands else active_hands(selection.hands, timestamp_ns, max_hand_delta_ns)
            frame_bgr = video_frame.to_ndarray(format="bgr24")
            alerts = alerts_at_frame(
                events,
                str(selection.rgb_stream["stream_id"]),
                frame_index,
                timestamp_ns,
                args.alert_hold_frames,
            )
            nominal = np.median(np.diff(rgb_ts)[np.diff(rgb_ts) > 0]) if np.any(np.diff(rgb_ts) > 0) else 33_333_333
            if abs(pose_delta_ns) > nominal:
                alerts.insert(0, Alert("error", f"RGB–pose 相差 {abs(pose_delta_ns) / 1e6:.1f} 毫秒"))
            canvas = np.full((args.height, args.width, 3), BGR["background"], dtype=np.uint8)
            put_text(canvas, f"WMData 数据质检  |  轨迹 {selection.trajectory_index}  |  RGB {selection.rgb_stream['stream_id']}", (14, 9), BGR["text"], 17)
            draw_status(canvas, status_rect, alerts)
            draw_3d_panel(canvas, left_rect, "3D 世界轨迹与手部 · 固定世界斜视", fixed_world, pose_positions, pose, calibration, hands, True)
            draw_3d_panel(canvas, top_right_rect, "3D 固定后方视角 · 不绘制手", fixed_behind, pose_positions, pose, calibration, (), False)
            counts = draw_image_panel(canvas, image_rect, frame_bgr, frame_index, timestamp_ns, pose, pose_delta_ns, calibration, hands)
            for stream_id, (inside, total) in counts.items():
                inside_counts[stream_id][0] += inside
                inside_counts[stream_id][1] += total
            draw_timeline(canvas, timeline_rect, timestamp_ns, rgb_ts, np.asarray([sample.timestamp_ns for sample in selection.poses], dtype=np.int64), selection.calibrations, selection.hands, events)
            repetitions = 1
            selected_position = selected_order[frame_index]
            if args.timing_mode == "capture" and selected_position + 1 < len(selected_indices):
                next_timestamp = selected_timestamps[selected_indices[selected_position + 1]]
                delta_seconds = max(0.0, (next_timestamp - timestamp_ns) / 1e9)
                repetitions = max(1, min(int(round(args.max_hold_seconds * args.output_fps)), int(round(delta_seconds * args.output_fps))))
            for _ in range(repetitions):
                encode(output_container, output_stream, canvas)
            encoded_frames += repetitions
            rendered += 1
    finally:
        close_encoder(output_container, output_stream)
    if rendered == 0:
        raise RuntimeError("no video frames were rendered")
    return {
        "output": str(args.output),
        "renderer_kind": "non_normative_post_conversion_quality_review",
        "conformance_ok": conformance.ok,
        "dataset_id": selection.dataset_id,
        "dataset_version": selection.dataset_version,
        "trajectory_index": selection.trajectory_index,
        "rgb_stream_id": selection.rgb_stream["stream_id"],
        "pose_stream_id": selection.pose_stream["stream_id"],
        "calibration_stream_id": selection.calibration_stream["stream_id"] if selection.calibration_stream else None,
        "calibration_schema_id": selection.calibration_stream["schema_id"] if selection.calibration_stream else None,
        "source_frames_rendered": rendered,
        "encoded_frames": encoded_frames,
        "hand_streams": [{"stream_id": track.stream_id, "schema_id": track.schema_id, "side": track.side} for track in selection.hands],
        "mano_contract": "root transform rendered; mesh not synthesized without an external MANO model",
        "display_up": args.display_up,
        "display_up_contract": "rendering choice only; Core reference frame R has no prescribed up axis",
        "inside_point_ratios": {stream_id: (inside / total if total else None) for stream_id, (inside, total) in inside_counts.items()},
        "package_files_read": sorted(reader.files_read),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    trajectory = parser.add_mutually_exclusive_group()
    trajectory.add_argument("--trajectory-index", type=int)
    trajectory.add_argument("--trajectory-id")
    parser.add_argument("--rgb-stream-id")
    parser.add_argument("--pose-stream-id")
    parser.add_argument("--calibration-stream-id")
    parser.add_argument("--qc-report", type=Path)
    parser.add_argument("--event-id")
    parser.add_argument("--event-context-frames", type=int, default=45)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=300)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-hand-dt-ms", type=float, default=50.0)
    parser.add_argument("--no-hands", action="store_true")
    parser.add_argument("--allow-nonconformant", action="store_true")
    parser.add_argument("--alert-hold-frames", type=int, default=6)
    parser.add_argument("--font-path", type=Path, default=DEFAULT_FONT_PATH)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--display-up", default="-y", help="rendering-only R-frame up choice")
    parser.add_argument("--timing-mode", choices=("capture", "frame"), default="capture")
    parser.add_argument("--output-fps", type=int, default=30)
    parser.add_argument("--max-hold-seconds", type=float, default=5.0)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--preset", default="veryfast")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.event_id is not None and args.qc_report is None:
        raise ValueError("--event-id requires --qc-report")
    if args.start_frame < 0 or args.num_frames <= 0 or args.stride <= 0:
        raise ValueError("start-frame must be >=0; num-frames and stride must be >0")
    if args.width < 960 or args.height < 540 or args.width % 2 or args.height % 2:
        raise ValueError("output dimensions must be even and at least 960x540")
    if args.output_fps <= 0 or args.max_hold_seconds <= 0 or args.max_hand_dt_ms <= 0:
        raise ValueError("output-fps, max-hold-seconds and max-hand-dt-ms must be >0")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        result = render(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
