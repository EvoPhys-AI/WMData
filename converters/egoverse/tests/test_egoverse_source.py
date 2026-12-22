import json
import subprocess

import numpy as np
import pytest
import zstandard

from wmdata_egoverse import adapter
from wmdata_standard.validator import validate_dataset


def _write_regular_zarr_array(array_dir, values):
    values = np.asarray(values, dtype="<f4")
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(values.shape),
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": list(values.shape)},
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"},
        },
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd"},
        ],
    }
    array_dir.mkdir(parents=True, exist_ok=True)
    (array_dir / "zarr.json").write_text(json.dumps(meta))
    chunk = array_dir / "c" / "0" / "0"
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(zstandard.ZstdCompressor().compress(values.tobytes()))


def test_regular_zarr_decode_and_truncated_chunk_rejection(tmp_path):
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [3, 7],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 7]}},
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"},
        },
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd"},
        ],
    }
    (tmp_path / "zarr.json").write_text(json.dumps(meta))
    values = np.arange(28, dtype="<f4").reshape(4, 7)
    for i in range(2):
        path = tmp_path / "c" / str(i) / "0"
        path.parent.mkdir(parents=True)
        path.write_bytes(
            zstandard.ZstdCompressor().compress(values[i * 2 : i * 2 + 2].tobytes())
        )
    array = adapter.open_numeric_array(tmp_path)
    np.testing.assert_array_equal(array.read(), values[:3])
    (tmp_path / "c/1/0").write_bytes(zstandard.ZstdCompressor().compress(b"truncated"))
    with pytest.raises(ValueError, match="chunk size mismatch"):
        array.read()


def test_wxyz_pose_and_invalid_observations():
    poses = adapter.pose7_to_c2ws(
        np.array([[1, 2, 3, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]])
    )
    np.testing.assert_allclose(poses[0, :3, 3], [1, 2, 3])
    np.testing.assert_allclose(poses[0, :3, :3], np.eye(3))
    assert np.isnan(poses[1]).all()
    assert adapter.hand_rows(np.zeros((1, 63))) == [None]


def test_direct_raw_zarr_discovery_and_conversion_without_accepted_index(tmp_path):
    raw_root = tmp_path / "raw_egoverse"
    episode_zarr = raw_root / "episode_001.zarr"
    episode_zarr.mkdir(parents=True)
    (episode_zarr / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {
                    "intrinsics": {
                        "front_1": [
                            [24.0, 0.0, 16.0, 0.0],
                            [0.0, 24.0, 9.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    head = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype="<f4",
    )
    _write_regular_zarr_array(episode_zarr / "obs_head_pose", head)

    keypoints = np.zeros((3, 21, 3), dtype="<f4")
    for j in range(21):
        keypoints[:, j, :] = [0.02 * j, 0.1, 0.5]
    _write_regular_zarr_array(
        episode_zarr / "left.obs_keypoints", keypoints.reshape(3, 63)
    )
    _write_regular_zarr_array(
        episode_zarr / "right.obs_keypoints", keypoints.reshape(3, 63)
    )

    video_path = raw_root / "episode_001.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=yellow:s=32x18:r=30",
            "-frames:v",
            "3",
            "-c:v",
            "libx264",
            "-g",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
    )

    out_root = tmp_path / "output"
    assert (
        adapter.main(
            [
                "--raw-root",
                str(raw_root),
                "--output-root",
                str(out_root),
                "--deep-validate",
            ]
        )
        == 0
    )

    inventory = adapter.load_inventory(out_root / "inventory.jsonl")
    assert [row["trajectory_id"] for row in inventory] == ["episode_001"]
    packages = list((out_root / "packages").iterdir())
    assert len(packages) == 1
    report = validate_dataset(packages[0], deep=True)
    assert report.ok, report.errors
