import json
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_holoassist import adapter
from wmdata_standard import cli as wmdata_cli
from wmdata_standard.validator import validate_dataset


def test_context_contract_units_time_and_payload_round_trip(tmp_path):
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[:, :3, 3] = [1, 2, 3]
    payload = {
        "_meta": {
            "position_unit_in_json": "centimeter",
            "segmentation_mode": "none_one_recording_one_scene",
            "pose_sync_interpretation": "pose_as_c2w",
        },
        "c2ws": (poses @ adapter.CONTEXT_C2W_BASIS).tolist(),
        "CineCameraActor": {
            str(i): {"timestamp_ns": 1000000 + i * 100000, "position": [100, 200, 300]}
            for i in range(2)
        },
    }
    path = tmp_path / "context.json"
    path.write_text(json.dumps(payload))
    result, stamps, first, last = adapter.prepare_camera(path)
    np.testing.assert_allclose(result, poses)
    assert stamps.tolist() == [0, 10000000]
    assert (first, last) == (1000000, 1100000)
    rows = adapter.pose9_rows(result)
    out = tmp_path / "pose.parquet"
    adapter.write_parquet(
        out, pa.table({"pose9": pa.array(rows, type=pa.list_(pa.float32(), 9))})
    )
    assert pq.read_table(out)["pose9"].to_pylist() == rows
    payload["_meta"]["position_unit_in_json"] = "meter"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="context contract changed"):
        adapter.prepare_camera(path)


def test_invalid_rotations_and_installed_standard_gate(tmp_path):
    matrix = np.eye(4)[None]
    matrix[0, 0, 0] = -1
    with pytest.raises(ValueError, match="proper SO"):
        adapter.validate_c2ws("reflected", matrix)
    for legacy_root in [None, tmp_path / "not-a-checkout"]:
        with pytest.raises(ValueError, match="WMData validator failed"):
            adapter.optional_validate(tmp_path, legacy_root)


def test_raw_export_py_discovery_and_deep_validation(tmp_path):
    raw_root = tmp_path / "raw_holoassist"
    export = raw_root / "R001-demo" / "Export_py"
    (export / "Video").mkdir(parents=True)
    (export / "Hands").mkdir(parents=True)

    rgb_path = export / "Video_pitchshift.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=32x18:r=30",
            "-frames:v",
            "3",
            "-c:v",
            "libx264",
            "-g",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(rgb_path),
        ],
        check=True,
    )

    ticks = [637928000000000000, 637928000000333333, 637928000000666667]
    (export / "Video" / "VideoMp4Timing.txt").write_text(
        "\n".join(f"{idx}\t{tick}" for idx, tick in enumerate(ticks)) + "\n",
        encoding="utf-8",
    )

    expected_optical = np.repeat(np.eye(4)[None], 3, axis=0)
    for idx in range(3):
        expected_optical[idx, :3, 3] = [0.1 * idx, 0.2, 1.5]
    optical_to_pose_sync = np.linalg.inv(adapter.POSE_SYNC_TO_OPTICAL)
    raw_poses = expected_optical @ optical_to_pose_sync
    pose_lines = []
    for idx, (tick, mat) in enumerate(zip(ticks, raw_poses)):
        flat = "\t".join(f"{v:.8f}" for v in mat.reshape(-1))
        pose_lines.append(f"{idx}\t{tick}\t{flat}")
    (export / "Video" / "Pose_sync.txt").write_text(
        "\n".join(pose_lines) + "\n", encoding="utf-8"
    )

    intrinsics_tokens = [
        600.0, 0.0, 448.0,
        0.0, 600.0, 252.0,
        0.0, 0.0, 1.0,
        *([0.0] * 8),
        *([0.0] * 6),
        896, 504,
    ]
    (export / "Video" / "Intrinsics.txt").write_text(
        " ".join(str(x) for x in intrinsics_tokens) + "\n", encoding="utf-8"
    )

    for side_offset, hand_name in enumerate(("Left_sync.txt", "Right_sync.txt")):
        hand_lines = []
        for idx, tick in enumerate(ticks):
            joints = np.repeat(np.eye(4)[None], 26, axis=0)
            for j in range(26):
                joints[j, :3, 3] = [0.01 * j + side_offset * 0.2, 0.02 * idx, 0.5]
            flat_joints = "\t".join(f"{v:.6f}" for v in joints.reshape(-1))
            flags = "\t".join(["1"] * 52)
            hand_lines.append(f"{idx}\t{tick}\t1\t{flat_joints}\t{flags}")
        (export / "Hands" / hand_name).write_text(
            "\n".join(hand_lines) + "\n", encoding="utf-8"
        )

    with pytest.raises(ValueError, match="expected 2 recordings"):
        adapter.inventory_rows(raw_root, None, expected_recordings=2)

    out_root = tmp_path / "output"
    assert (
        adapter.main(["--raw-root", str(raw_root), "--output-root", str(out_root)]) == 0
    )

    traj_dirs = list((out_root / "trajectories").iterdir())
    assert len(traj_dirs) == 1
    traj_dir = traj_dirs[0]
    report = validate_dataset(traj_dir, deep=True)
    assert report.ok, report.errors
    assert wmdata_cli.main(["--deep", str(traj_dir)]) == 0

    pose_table = pq.read_table(traj_dir / "data" / "camera_pose" / "camera.parquet")
    np.testing.assert_allclose(
        np.asarray(pose_table["pose9"].to_pylist(), dtype=np.float32),
        np.asarray(adapter.pose9_rows(expected_optical), dtype=np.float32),
        atol=1e-6,
    )
