from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def read_metadata_table(path: Path) -> pa.Table:
    """Read one registered metadata file without Dataset partition discovery."""
    return pq.ParquetFile(path).read()


def decoded_video_pts(path: str) -> list[int]:
    """Read presentation-order frame locators with the same FFmpeg decoder family."""
    try:
        probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-threads', '1', '-show_frames', '-show_entries', 'frame=pts', '-of', 'json', path],
            capture_output=True, text=True, timeout=600)
    except FileNotFoundError as error:
        raise RuntimeError('ffprobe is required during preparation to resolve video PTS') from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError('Video PTS probe timed out after 600 seconds: ' + path) from error
    if probe.returncode:
        raise ValueError('Cannot resolve video PTS: ' + path + ': ' + probe.stderr.strip())
    frames = json.loads(probe.stdout).get('frames', [])
    if not frames or any(type(frame.get('pts')) is not int for frame in frames):
        raise ValueError('Decoded video frames require integer PTS: ' + path)
    return [frame['pts'] for frame in frames]


def resolve_package_roots(inputs: list[Path], package_list: Path | None) -> list[Path]:
    roots = []
    for input_path in inputs:
        path = input_path.resolve()
        if (path / "dataset.json").is_file():
            roots.append(path)
            continue
        children = sorted(item.parent for item in path.glob("*/dataset.json"))
        if children:
            roots.extend(children)
            continue
        if (path / "releases").is_dir():
            raise ValueError(
                f"{path} contains multiple immutable releases. Pass one explicit release root."
            )
        raise ValueError(f"No WMData package roots found under {path}")
    if package_list is not None:
        for line in package_list.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            value = json.loads(line)
            if isinstance(value, str):
                roots.append(Path(value).resolve())
            else:
                roots.append(Path(value["package_root"]).resolve())
    unique = []
    seen = set()
    for root in roots:
        if root not in seen:
            unique.append(root)
            seen.add(root)
    return unique


class WMDataPackage:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.dataset = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        version = self.dataset["wmdata_version"]
        if version not in ("1.0", "1.1"):
            raise ValueError(f"Unsupported WMData version: {version}")
        relative = Path(self.dataset["metadata_path"]) if version == "1.1" else Path("meta")
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("metadata_path must remain within the Dataset")
        meta_root = self.root / relative
        self.meta_root = meta_root
        self.quality_registry_path = (meta_root / "registry.json" if version == "1.1"
                                      else self.root / "extensions/registry.json")
        self.trajectories = read_metadata_table(meta_root / "trajectories.parquet").to_pylist()
        self.streams = read_metadata_table(meta_root / "streams.parquet").to_pylist()
        self.files = read_metadata_table(meta_root / "files.parquet").to_pylist()
        self.extents = read_metadata_table(meta_root / "extents.parquet").to_pylist()
        self.provenance = read_metadata_table(meta_root / "provenance.parquet").to_pylist()
        self.streams_by_id = {row["stream_id"]: row for row in self.streams}
        self.provenance_by_id = {row["provenance_id"]: row for row in self.provenance}
        self.files_by_id = {row["file_id"]: row for row in self.files}
        self._parquet_files = {}
        self._row_groups = {}
        self._stream_tables = {}
        self._stream_timestamps = {}
        self._video_decode_positions = {}
        self.quality_contracts = None
        self.quality_lineage = {}
        sidecar = self.root / "quality_manifest.json"
        self.quality_sidecar = json.loads(sidecar.read_text()) if sidecar.is_file() else None
        self.extents_by_stream = {}
        for extent in self.extents:
            self.extents_by_stream.setdefault(extent["stream_id"], []).append(extent)

    def trajectory_streams(self, trajectory_index: int) -> list[dict]:
        return [
            stream
            for stream in self.streams
            if int(stream["trajectory_index"]) == int(trajectory_index)
        ]

    def stream_table(self, stream: dict) -> pa.Table:
        sid = stream["stream_id"]
        if sid in self._stream_tables:
            return self._stream_tables[sid]
        tables = []
        extents = sorted(
            self.extents_by_stream[stream["stream_id"]],
            key=lambda row: int(row["logical_sample_start"]),
        )
        logical_start = 0
        for extent in extents:
            file_row = self.files_by_id[extent["file_id"]]
            if file_row["storage_type"] != "parquet":
                raise ValueError(f"Stream {stream['stream_id']} is not Parquet-backed")
            path = self.root / file_row["relative_path"]
            if path not in self._parquet_files:
                self._parquet_files[path] = pq.ParquetFile(path)
            key = (path, int(extent["row_group_id"]))
            if key not in self._row_groups:
                self._row_groups[key] = self._parquet_files[path].read_row_group(key[1])
            table = self._row_groups[key]
            offset = (int(extent["row_offset_in_group"]) if "row_offset_in_group" in extent
                      and extent["row_offset_in_group"] is not None else 0)
            if int(extent["logical_sample_start"]) != logical_start:
                raise ValueError(f"Non-contiguous extents for {sid}")
            tables.append(table.slice(offset, int(extent["logical_sample_count"])))
            logical_start += int(extent["logical_sample_count"])
        if not tables:
            raise ValueError(f"Stream {sid} has no Parquet extents")
        table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        if len(table) != int(stream["sample_count"]):
            raise ValueError(f"Stream sample count differs for {sid}")
        self._stream_tables[sid] = table
        return table

    def stream_timestamps(self, stream: dict) -> np.ndarray:
        sid = stream["stream_id"]
        if sid not in self._stream_timestamps:
            if stream["schema_id"] == "rgb/frames@v1":
                extents = sorted(self.extents_by_stream[sid], key=lambda row: int(row["logical_sample_start"]))
                times = np.concatenate([np.asarray(row["video_timestamp_ns"], dtype=np.int64) for row in extents])
            elif sid in self._stream_tables:
                table = self._stream_tables[sid]
                if table.schema.field("timestamp_ns").type != pa.int64():
                    raise ValueError(f"timestamp_ns must be int64: {sid}")
                times = table["timestamp_ns"].to_numpy(zero_copy_only=False)
            else:
                values = []
                for extent in sorted(self.extents_by_stream[sid], key=lambda row: int(row["logical_sample_start"])):
                    file = self.files_by_id[extent["file_id"]]
                    path = self.root / file["relative_path"]
                    if file["storage_type"] != "parquet":
                        raise ValueError(f"Stream {sid} has no Parquet timestamp column")
                    if path not in self._parquet_files:
                        self._parquet_files[path] = pq.ParquetFile(path)
                    source = self._parquet_files[path]
                    if source.schema_arrow.field("timestamp_ns").type != pa.int64():
                        raise ValueError(f"timestamp_ns must be int64: {sid}")
                    table = source.read_row_group(int(extent["row_group_id"]), columns=["timestamp_ns"])
                    offset = (int(extent["row_offset_in_group"]) if "row_offset_in_group" in extent
                              and extent["row_offset_in_group"] is not None else 0)
                    values.append(table["timestamp_ns"].slice(offset, int(extent["logical_sample_count"])).to_numpy(zero_copy_only=False))
                times = np.concatenate(values)
            if len(times) != int(stream["sample_count"]) or np.any(times[1:] <= times[:-1]):
                raise ValueError(f"Invalid native timestamp count/order: {sid}")
            self._stream_timestamps[sid] = times
        return self._stream_timestamps[sid]

    def video_descriptor(self, stream: dict) -> dict:
        extents = self.extents_by_stream[stream["stream_id"]]
        if len(extents) != 1:
            raise ValueError(
                f"Training adapter requires one video extent for {stream['stream_id']}, got {len(extents)}"
            )
        extent = extents[0]
        file_row = self.files_by_id[extent["file_id"]]
        if file_row["storage_type"] != "video" or file_row["content_type"] != "rgb_video":
            raise ValueError(f"RGB stream {stream['stream_id']} is not backed by rgb_video")
        timestamps = np.asarray(extent["video_timestamp_ns"], dtype=np.int64)
        pts = np.asarray(extent["video_frame_pts"], dtype=np.int64)
        sample_count = int(extent["logical_sample_count"])
        if len(timestamps) != sample_count or len(pts) != sample_count:
            raise ValueError(f"Video locator length mismatch for {stream['stream_id']}")
        return {
            "path": str((self.root / file_row["relative_path"]).resolve()),
            "width": int(file_row["video_width"]),
            "height": int(file_row["video_height"]),
            "timestamps_ns": timestamps,
            "frame_pts": pts,
        }

    def video_frame_indices(self, stream: dict) -> np.ndarray:
        """Resolve an Extent's PTS to physical decode positions, once per File.

        Quality-only snapshots call video_descriptor without opening RGB payloads.
        Only preparation needs this physical lookup; no image data is retained.
        """
        video = self.video_descriptor(stream)
        path = video['path']
        if path not in self._video_decode_positions:
            positions = {}
            for position, pts in enumerate(decoded_video_pts(path)):
                positions[pts] = None if pts in positions else position
            self._video_decode_positions[path] = positions
        positions = self._video_decode_positions[path]
        indices = [positions.get(int(pts)) for pts in video['frame_pts']]
        if any(position is None for position in indices):
            raise ValueError('Each video_frame_pts PTS must locate exactly one decoded frame: ' + stream['stream_id'])
        indices = np.asarray(indices, dtype=np.int64)
        if np.any(indices[1:] < indices[:-1]):
            raise ValueError('Training requires nondecreasing physical frame order: ' + stream['stream_id'])
        return indices

    def sequence_descriptors(
        self,
        accepted_trajectory_status: set[str],
        rgb_stream_ids: set[str],
        hand_stream_ids: set[str] | None = None,
    ) -> list[dict]:
        if hand_stream_ids is not None:
            for sid in hand_stream_ids:
                stream = self.streams_by_id[sid]
                if stream["modality"] != "hand" or stream["schema_id"] != "hand/landmarks21@v1":
                    raise ValueError(f"Selected hand Stream is not landmarks21: {sid}")
        for sid in rgb_stream_ids:
            if self.streams_by_id[sid]["schema_id"] != "rgb/frames@v1":
                raise ValueError(f"Selected RGB Stream is not RGB frames: {sid}")
        sequences = []
        for trajectory in self.trajectories:
            if trajectory["status"] not in accepted_trajectory_status:
                continue
            trajectory_index = int(trajectory["trajectory_index"])
            streams = self.trajectory_streams(trajectory_index)
            rgb_streams = sorted(
                (
                    stream for stream in streams
                    if stream["modality"] == "rgb"
                    and stream["schema_id"] == "rgb/frames@v1"
                    and (not rgb_stream_ids or stream["stream_id"] in rgb_stream_ids)
                ),
                key=lambda stream: stream["stream_id"],
            )
            hand_streams = sorted(
                (
                    stream for stream in streams
                    if stream["modality"] == "hand"
                    and stream["schema_id"] == "hand/landmarks21@v1"
                    and (hand_stream_ids is None or stream["stream_id"] in hand_stream_ids)
                ),
                key=lambda stream: stream["side"],
            )
            sides = [stream["side"] for stream in hand_streams]
            if len(sides) != len(set(sides)):
                raise ValueError("Multiple hand Streams on one side require explicit hand_stream_ids")
            if any(side not in ("left", "right") for side in sides):
                raise ValueError("Selected hand Streams require explicit left/right side")
            for rgb_stream in rgb_streams:
                pose_streams = [
                    stream for stream in streams
                    if stream["modality"] == "camera_pose"
                    and stream["schema_id"] == "camera_pose/pose9@v1"
                    and stream["camera_frame_id"] == rgb_stream["camera_frame_id"]
                ]
                if len(pose_streams) != 1:
                    raise ValueError(
                        f"Expected one pose stream for {rgb_stream['stream_id']}, got {len(pose_streams)}"
                    )
                calibration_streams = [
                    stream for stream in streams
                    if stream["modality"] == "camera_calibration"
                    and stream["camera_frame_id"] == rgb_stream["camera_frame_id"]
                    and stream["pixel_domain_id"] == rgb_stream["pixel_domain_id"]
                ]
                if len(calibration_streams) > 1:
                    raise ValueError(
                        f"Expected at most one calibration stream for {rgb_stream['stream_id']}"
                    )
                raw_id = (f"{self.dataset['dataset_id']}-{self.dataset['dataset_version']}__"
                          f"{trajectory['trajectory_id']}__{rgb_stream['stream_id']}")
                base_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_id).strip("_")
                sequences.append({
                    "package": self,
                    "trajectory": trajectory,
                    "rgb_stream": rgb_stream,
                    "pose_stream": pose_streams[0],
                    "calibration_stream": calibration_streams[0] if calibration_streams else None,
                    "hand_streams": hand_streams,
                    "base_sequence_id": base_id,
                })
        return sequences
