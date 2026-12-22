from fractions import Fraction
import hashlib
import json
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

def frame_signature(index, frame):
    return index, int(frame.pts), hashlib.sha256(frame.to_ndarray(format="rgb24").tobytes()).hexdigest()


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc-reader")
    (root / "meta").mkdir()
    (root / "data").mkdir()
    files, extents, expected = [], [], []
    for number, count in enumerate((48, 32)):
        path = root / "data" / f"video{number}.mp4"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=10)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            stream.codec_context.gop_size = 8
            stream.codec_context.max_b_frames = 2
            stream.time_base = Fraction(1, 1000)
            stream.options = {"sc_threshold": "0", "keyint_min": "8"}
            pts = 1000
            for i in range(count):
                pixels = np.zeros((48, 64, 3), dtype=np.uint8)
                pixels[:, :, 0] = (i * 7 + number * 53) % 256
                pixels[:, :, 1] = np.arange(64)[None, :] * 3
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = pts, Fraction(1, 1000)
                pts += 100 if i % 3 else 200
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        with av.open(str(path)) as container:
            physical = [frame_signature(i, f) for i, f in enumerate(container.decode(video=0))]
        assert physical[0][1] > 0
        assert len(set(np.diff([f[1] for f in physical]))) > 1
        files.append({"file_id": str(number), "relative_path": f"data/video{number}.mp4",
                      "storage_type": "video", "content_type": "rgb_video", "format_version": "fixture_video_v1"})
        for part, begin in enumerate((0, 32) if number == 0 else (0, 16)):
            start = number * 32 + part * 16
            frames = physical[begin:begin + 16]
            extents.append({"stream_id": "rgb", "file_id": str(number), "logical_sample_start": start,
                            "logical_sample_count": 16, "row_group_id": None,
                            "video_frame_pts": [f[1] for f in frames],
                            "video_timestamp_ns": [9_000_000_000 + (start + i) * 130_000_007 for i in range(16)]})
            expected.extend((start + i, f[1], f[2]) for i, f in enumerate(frames))
    schema = pa.schema([("timestamp_ns", pa.int64()), ("pose9", pa.list_(pa.float32())),
                        ("status", pa.string())])
    rows = [{"timestamp_ns": i * 40_000_003,
             "pose9": None if i % 7 == 0 else [float(i)] * 9,
             "status": "fail" if i % 7 == 0 else "valid"} for i in range(128)]
    with pq.ParquetWriter(root / "data/pose.parquet", schema) as writer:
        writer.write_table(pa.Table.from_pylist(rows[64:], schema=schema))
        writer.write_table(pa.Table.from_pylist(rows[:64], schema=schema))
    files.append({"file_id": "pose", "relative_path": "data/pose.parquet",
                  "storage_type": "parquet", "content_type": "camera_pose", "format_version": "parquet_aligned_v1"})
    # Both physical row groups and catalog rows are out of logical order.
    for start, group in ((64, 0), (0, 1)):
        extents.append({"stream_id": "pose", "file_id": "pose", "logical_sample_start": start,
                        "logical_sample_count": 64, "row_group_id": group})
    tables = {"trajectories": [{"trajectory_index": 0}], "provenance": [{"provenance_id": "fixture"}],
              "streams": [{"stream_id": "rgb", "schema_id": "rgb/frames@v1", "sample_count": 64}, {"stream_id": "pose", "schema_id": "camera_pose/pose9@v1", "sample_count": 128}],
              "files": files, "extents": extents}
    for name, values in tables.items():
        pq.write_table(pa.Table.from_pylist(values), root / "meta" / f"{name}.parquet")
    (root / "dataset.json").write_text(json.dumps({"dataset_id": "reader-fixture"}))
    return root, rows, expected


