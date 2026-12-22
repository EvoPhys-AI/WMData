"""Read-only access to published WMData catalogs used by hand review."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import av
import pyarrow as pa
import pyarrow.parquet as pq

LANDMARK_SCHEMA = "hand/landmarks21@v1"
RGB_SCHEMA = "rgb/frames@v1"
CAMERA_POSE_SCHEMA = "camera_pose/pose9@v1"
DEFAULT_CANDIDATE_METHOD = "hand/fast-garland@v1"


def safe_package_path(dataset_root: Path, relative_value: str) -> Path:
    root = dataset_root.expanduser().resolve(strict=True)
    relative = PurePosixPath(str(relative_value))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"unsafe package-relative path: {relative_value!r}")
    path = root.joinpath(*relative.parts).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"package path escapes Dataset Root: {relative_value!r}")
    return path


def ensure_output_outside_datasets(dataset_roots: list[Path], output_path: Path) -> None:
    destination = output_path.expanduser().resolve()
    for value in dataset_roots:
        root = value.expanduser().resolve(strict=True)
        if destination == root or destination.is_relative_to(root):
            raise ValueError("review outputs must be outside every immutable Dataset Root")


class PackageReader:
    """Resolve only files registered by a WMData package catalog."""

    def __init__(self, dataset_root: Path):
        self.root = dataset_root.expanduser().resolve(strict=True)
        self.files_read: set[str] = set()
        self.dataset = json.loads(self._read_text("dataset.json"))
        self.trajectories = self._table("meta/trajectories.parquet").to_pylist()
        self.streams = self._table("meta/streams.parquet").to_pylist()
        self.provenance = self._table("meta/provenance.parquet").to_pylist()
        self.files = self._table("meta/files.parquet").to_pylist()
        self.extents = self._table("meta/extents.parquet").to_pylist()
        self.files_by_id = {str(row["file_id"]): row for row in self.files}
        self.provenance_by_id = {
            str(row["provenance_id"]): row for row in self.provenance
        }

    def _read_text(self, relative: str) -> str:
        path = safe_package_path(self.root, relative)
        self.files_read.add(relative)
        return path.read_text(encoding="utf-8")

    def _table(self, relative: str) -> pa.Table:
        path = safe_package_path(self.root, relative)
        self.files_read.add(relative)
        return pq.read_table(path)

    def trajectory_streams(self, trajectory_index: int) -> list[dict[str, Any]]:
        return [
            row for row in self.streams
            if int(row["trajectory_index"]) == int(trajectory_index)
        ]

    def provenance_for_stream(self, stream: dict[str, Any]) -> dict[str, Any]:
        return self.provenance_by_id.get(str(stream.get("provenance_id")), {})

    def component(self, stream_id: str, content_type: str) -> pa.Table:
        pieces: list[tuple[int, pa.Table]] = []
        for extent in self.extents:
            if str(extent["stream_id"]) != stream_id:
                continue
            file_row = self.files_by_id[str(extent["file_id"])]
            if file_row.get("storage_type") != "parquet":
                continue
            if file_row.get("content_type") != content_type:
                continue
            relative = str(file_row["relative_path"])
            path = safe_package_path(self.root, relative)
            self.files_read.add(relative)
            row_group = extent.get("row_group_id")
            if row_group is None:
                raise ValueError(f"Parquet extent for {stream_id} has no row_group_id")
            pieces.append((
                int(extent["logical_sample_start"]),
                pq.ParquetFile(path).read_row_group(int(row_group)),
            ))
        if not pieces:
            raise ValueError(f"missing {content_type} Parquet extents for stream {stream_id}")
        pieces.sort(key=lambda item: item[0])
        return pa.concat_tables([table for _, table in pieces], promote_options="default")

    def video_extents(self, stream_id: str) -> list[dict[str, Any]]:
        result = []
        for extent in self.extents:
            if str(extent["stream_id"]) != stream_id:
                continue
            file_row = self.files_by_id[str(extent["file_id"])]
            if file_row.get("storage_type") == "video" and file_row.get("content_type") == "rgb_video":
                result.append({**extent, "file": file_row})
        return sorted(result, key=lambda row: int(row["logical_sample_start"]))

    def rgb_metadata(self, stream_id: str) -> list[dict[str, int]]:
        rows: list[dict[str, int]] = []
        for extent in self.video_extents(stream_id):
            logical_start = int(extent["logical_sample_start"])
            count = int(extent["logical_sample_count"])
            frame_pts = extent.get("video_frame_pts") or []
            timestamps = extent.get("video_timestamp_ns") or []
            if len(frame_pts) != count or len(timestamps) != count:
                raise ValueError(f"incomplete RGB frame mapping for {stream_id}")
            rows.extend({
                "frame_index": logical_start + offset,
                "timestamp_ns": int(timestamps[offset]),
                "video_pts": int(frame_pts[offset]),
            } for offset in range(count))
        if not rows:
            raise ValueError(f"missing rgb_video extents for stream {stream_id}")
        return rows

    def iter_video_frames(
        self,
        stream_id: str,
        wanted_indices: set[int] | None = None,
    ) -> Iterator[tuple[int, av.VideoFrame]]:
        extents_by_file: dict[str, list[dict[str, Any]]] = {}
        for extent in self.video_extents(stream_id):
            extents_by_file.setdefault(str(extent["file_id"]), []).append(extent)
        for file_id, extents in sorted(
            extents_by_file.items(),
            key=lambda item: min(int(row["logical_sample_start"]) for row in item[1]),
        ):
            file_row = self.files_by_id[file_id]
            relative = str(file_row["relative_path"])
            path = safe_package_path(self.root, relative)
            self.files_read.add(relative)
            logical_by_pts: dict[int, int] = {}
            for extent in extents:
                start = int(extent["logical_sample_start"])
                pts_values = extent.get("video_frame_pts") or []
                count = int(extent["logical_sample_count"])
                if len(pts_values) != count:
                    raise ValueError(f"incomplete video_frame_pts for {stream_id}")
                for offset, pts in enumerate(pts_values):
                    logical_by_pts[int(pts)] = start + offset
            container = av.open(str(path))
            try:
                video_streams = [stream for stream in container.streams if stream.type == "video"]
                if len(video_streams) != 1:
                    raise ValueError(f"expected one video stream in {relative}")
                if wanted_indices is not None:
                    pts_by_logical = {index: pts for pts, index in logical_by_pts.items()
                                      if index in wanted_indices}
                    runs: list[list[int]] = []
                    for index in sorted(pts_by_logical):
                        if not runs or index != runs[-1][-1] + 1:
                            runs.append([])
                        runs[-1].append(index)
                    stream = video_streams[0]
                    for run in runs:
                        pending = set(run)
                        end_pts = pts_by_logical[run[-1]]
                        container.seek(pts_by_logical[run[0]], stream=stream,
                                       backward=True, any_frame=False)
                        for frame in container.decode(stream):
                            if frame.pts is None:
                                continue
                            if frame.pts > end_pts:
                                break
                            index = logical_by_pts.get(int(frame.pts))
                            if index in pending:
                                pending.remove(index)
                                yield index, frame
                            if not pending:
                                break
                        if pending:
                            raise ValueError(f"cannot decode requested frames in {relative}: {sorted(pending)[:5]}")
                    continue
                for frame in container.decode(video_streams[0]):
                    if frame.pts is None:
                        continue
                    logical_index = logical_by_pts.get(int(frame.pts))
                    if logical_index is not None and (
                        wanted_indices is None or logical_index in wanted_indices
                    ):
                        yield logical_index, frame
            finally:
                container.close()


@dataclass(frozen=True)
class StreamPair:
    trajectory_index: int
    trajectory_id: str
    side: str
    baseline: dict[str, Any]
    candidate: dict[str, Any]


def _method(reader: PackageReader, stream: dict[str, Any]) -> str | None:
    value = reader.provenance_for_stream(stream).get("method_id")
    return None if value is None else str(value)


def _choose_stream(
    reader: PackageReader,
    trajectory_index: int,
    side: str,
    *,
    role: str,
    requested_method: str | None,
    candidate_method: str,
    requested_stream_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    choices = [
        row for row in reader.trajectory_streams(trajectory_index)
        if row.get("schema_id") == LANDMARK_SCHEMA and str(row.get("side")) == side
    ]
    if requested_stream_ids is not None:
        choices = [
            row for row in choices if str(row["stream_id"]) in requested_stream_ids
        ]
    if requested_method is not None:
        choices = [row for row in choices if _method(reader, row) == requested_method]
    elif role == "candidate":
        choices = [row for row in choices if _method(reader, row) == candidate_method]
    else:
        choices = [row for row in choices if _method(reader, row) != candidate_method]
        exact = [
            row for row in choices
            if reader.provenance_for_stream(row).get("origin") == "exact_conversion"
        ]
        if len(exact) == 1:
            choices = exact
    if len(choices) != 1:
        methods = sorted({_method(reader, row) or "<null>" for row in choices})
        raise ValueError(
            f"expected one {role} landmarks Stream for trajectory={trajectory_index}, "
            f"side={side}; found {len(choices)} with methods={methods}"
        )
    return choices[0]


def _baseline_selection(
    reader: PackageReader,
    stream_ids: list[str] | None,
) -> frozenset[str] | None:
    if stream_ids is None:
        return None
    if not stream_ids:
        raise ValueError("baseline_stream_ids must not be empty when explicitly provided")
    selected = frozenset(stream_ids)
    if len(selected) != len(stream_ids):
        raise ValueError("baseline_stream_ids contains duplicate Stream IDs")
    streams_by_id = {str(row["stream_id"]): row for row in reader.streams}
    unknown = sorted(selected - streams_by_id.keys())
    if unknown:
        raise ValueError(f"unknown baseline Stream IDs: {unknown}")
    invalid = sorted(
        stream_id for stream_id in selected
        if streams_by_id[stream_id].get("schema_id") != LANDMARK_SCHEMA
        or streams_by_id[stream_id].get("side") not in {"left", "right"}
    )
    if invalid:
        raise ValueError(f"baseline Stream IDs must select left/right landmarks: {invalid}")
    return selected


def discover_stream_pairs(
    baseline_reader: PackageReader,
    candidate_reader: PackageReader,
    *,
    baseline_method: str | None = None,
    baseline_stream_ids: list[str] | None = None,
    candidate_method: str = DEFAULT_CANDIDATE_METHOD,
) -> list[StreamPair]:
    selected_baseline_ids = _baseline_selection(baseline_reader, baseline_stream_ids)
    baseline_by_id = {str(row["trajectory_id"]): row for row in baseline_reader.trajectories}
    candidate_by_id = {str(row["trajectory_id"]): row for row in candidate_reader.trajectories}
    if set(baseline_by_id) != set(candidate_by_id):
        baseline_only = sorted(set(baseline_by_id) - set(candidate_by_id))
        candidate_only = sorted(set(candidate_by_id) - set(baseline_by_id))
        raise ValueError(
            "baseline and candidate trajectory_id sets differ; "
            f"baseline_only={baseline_only}, candidate_only={candidate_only}"
        )
    common_ids = sorted(set(baseline_by_id) & set(candidate_by_id))
    if not common_ids:
        raise ValueError("baseline and candidate Dataset Roots share no trajectory_id")
    result: list[StreamPair] = []
    for trajectory_id in common_ids:
        baseline_trajectory = baseline_by_id[trajectory_id]
        candidate_trajectory = candidate_by_id[trajectory_id]
        baseline_index = int(baseline_trajectory["trajectory_index"])
        candidate_index = int(candidate_trajectory["trajectory_index"])
        sides = sorted({
            str(row.get("side"))
            for reader, index in (
                (baseline_reader, baseline_index), (candidate_reader, candidate_index)
            )
            for row in reader.trajectory_streams(index)
            if row.get("schema_id") == LANDMARK_SCHEMA and row.get("side") in {"left", "right"}
        })
        for side in sides:
            baseline = _choose_stream(
                baseline_reader, baseline_index, side, role="baseline",
                requested_method=baseline_method, candidate_method=candidate_method,
                requested_stream_ids=selected_baseline_ids,
            )
            candidate = _choose_stream(
                candidate_reader, candidate_index, side, role="candidate",
                requested_method=candidate_method, candidate_method=candidate_method,
            )
            result.append(StreamPair(
                trajectory_index=candidate_index,
                trajectory_id=trajectory_id,
                side=side,
                baseline=baseline,
                candidate=candidate,
            ))
    if not result:
        raise ValueError("no left/right hand landmark Stream pairs were discovered")
    if selected_baseline_ids is not None:
        used = {str(pair.baseline["stream_id"]) for pair in result}
        unused = sorted(selected_baseline_ids - used)
        if unused:
            raise ValueError(f"unused baseline Stream IDs: {unused}")
    return result


def read_landmark_rows(reader: PackageReader, stream: dict[str, Any]) -> list[dict[str, Any]]:
    rows = reader.component(str(stream["stream_id"]), "hand_landmarks").to_pylist()
    previous: int | None = None
    for row in rows:
        timestamp = int(row["timestamp_ns"])
        if previous is not None and timestamp <= previous:
            raise ValueError(f"non-increasing timestamps in Stream {stream['stream_id']}")
        previous = timestamp
        status = str(row.get("status"))
        positions = row.get("positions_ref")
        if status == "valid":
            if positions is None or len(positions) != 21 or any(len(point) != 3 for point in positions):
                raise ValueError(f"invalid positions_ref shape in Stream {stream['stream_id']}")
        elif positions is not None:
            raise ValueError(f"non-valid sample carries positions_ref in Stream {stream['stream_id']}")
    return rows


def find_camera_bundle(
    reader: PackageReader,
    trajectory_index: int,
    *,
    camera_side: str = "left",
    camera_frame_id: str | None = None,
    rgb_stream_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not isinstance(camera_side, str) or not camera_side.strip():
        raise ValueError("camera_side must be a non-empty string")
    if camera_frame_id is not None and (
        not isinstance(camera_frame_id, str) or not camera_frame_id.strip()
    ):
        raise ValueError("camera_frame_id must be a non-empty string when provided")
    streams = reader.trajectory_streams(trajectory_index)
    rgb_choices = [row for row in streams if row.get("schema_id") == RGB_SCHEMA]
    if rgb_stream_id is not None:
        rgb_choices = [row for row in rgb_choices if row.get("stream_id") == rgb_stream_id]
    if camera_frame_id is not None:
        rgb_choices = [row for row in rgb_choices if row.get("camera_frame_id") == camera_frame_id]
    else:
        side = camera_side.strip()
        metadata_matches = [row for row in rgb_choices if str(row.get("side")) == side]
        if metadata_matches:
            rgb_choices = metadata_matches
        else:
            token = f"-{side}"
            rgb_choices = [
                row
                for row in rgb_choices
                if token in str(row.get("stream_id"))
                or token in str(row.get("camera_frame_id"))
            ]
    if camera_frame_id is None and rgb_stream_id is None and not rgb_choices and len(
        [row for row in streams if row.get("schema_id") == RGB_SCHEMA]
    ) == 1:
        # A single-camera Dataset need not encode a left/right name at all.
        rgb_choices = [row for row in streams if row.get("schema_id") == RGB_SCHEMA]
    if len(rgb_choices) != 1:
        selector = rgb_stream_id or camera_frame_id or camera_side
        raise ValueError(f"expected one RGB Stream for camera={selector!r}")
    rgb = rgb_choices[0]
    frame_id = rgb.get("camera_frame_id")
    pixel_domain_id = rgb.get("pixel_domain_id")
    if not frame_id:
        raise ValueError(f"RGB Stream {rgb['stream_id']} has no camera_frame_id")
    if not pixel_domain_id:
        raise ValueError(f"RGB Stream {rgb['stream_id']} has no pixel_domain_id")
    pose = [
        row for row in streams
        if row.get("schema_id") == CAMERA_POSE_SCHEMA and row.get("camera_frame_id") == frame_id
    ]
    calibration = [
        row for row in streams
        if str(row.get("schema_id", "")).startswith("camera_calibration/")
        and row.get("camera_frame_id") == frame_id
        and row.get("pixel_domain_id") == pixel_domain_id
    ]
    if len(pose) != 1 or len(calibration) != 1:
        raise ValueError(f"missing unique pose/calibration for RGB Stream {rgb['stream_id']}")
    return rgb, pose[0], calibration[0]
