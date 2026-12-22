import subprocess

import numpy as np
import pyarrow.parquet as pq
import pytest

from wmdata_realcam_vid import adapter
from wmdata_standard.validator import validate_dataset


def test_forward_reverse_scope_collapses_to_source(tmp_path):
    for name in ["train__scene__video__forward", "train__scene__video__reverse"]:
        (tmp_path / "samples" / "batch" / name).mkdir(parents=True)
    assert adapter.accepted_ids(tmp_path) == {"train__scene__video"}
    assert (
        adapter.trajectory_id_from_relpath(
            adapter.SOURCE_FAMILY + "/train/scene/video.mp4"
        )
        == "train__scene__video"
    )
    with pytest.raises(ValueError, match="unexpected"):
        adapter.trajectory_id_from_relpath("too-short.mp4")


def test_env_var_and_raw_only_conversion_without_accepted_root(tmp_path, monkeypatch):
    source_root = tmp_path / "raw_realcam"
    video_path = source_root / "RealEstate10K" / "train" / "scene01" / "clip01.mp4"
    video_path.parent.mkdir(parents=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=32x18:r=30",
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

    w2cs = np.repeat(np.eye(4)[None], 3, axis=0)
    for idx in range(3):
        w2cs[idx, :3, 3] = [-1.0 * idx, 0.0, 0.0]
    entries = np.empty(2, dtype=object)
    entries[0] = {
        "dataset_source": "RealEstate10K",
        "video_path": "RealEstate10K/train/scene01/clip01.mp4",
        "camera_extrinsics": w2cs,
        "camera_intrinsics": np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64),
        "align_factor": 2.5,
    }
    entries[1] = {
        "dataset_source": "DL3DV",
        "video_path": "DL3DV/train/other/clip.mp4",
        "camera_extrinsics": w2cs,
        "camera_intrinsics": np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64),
        "align_factor": 1.0,
    }
    train_npz = source_root / "RealCam-Vid_train.npz"
    np.savez(train_npz, entries)

    monkeypatch.delenv("WMDATA_REALCAM_ACCEPTED_ROOT", raising=False)
    monkeypatch.delenv("WMDATA_REALCAM_VID_ACCEPTED_ROOT", raising=False)
    monkeypatch.setenv("WMDATA_REALCAM_SOURCE_ROOT", str(tmp_path / "fallback_unused"))
    monkeypatch.setenv("WMDATA_REALCAM_VID_RAW_ROOT", str(source_root))

    parsed = adapter.parse_args(["--output-root", str(tmp_path / "out_env")])
    assert parsed.source_root == source_root
    assert parsed.metadata_npz == [train_npz]
    assert parsed.accepted_root is None

    monkeypatch.delenv("WMDATA_REALCAM_VID_RAW_ROOT", raising=False)
    monkeypatch.setenv("WMDATA_REALCAM_SOURCE_ROOT", str(source_root))
    fallback_parsed = adapter.parse_args(["--output-root", str(tmp_path / "out_fb")])
    assert fallback_parsed.source_root == source_root

    out_root = tmp_path / "output"
    assert (
        adapter.main(
            [
                "--source-root",
                str(source_root),
                "--output-root",
                str(out_root),
                "--deep-validate",
            ]
        )
        == 0
    )

    packages = list((out_root / "packages").iterdir())
    assert len(packages) == 1
    report = validate_dataset(packages[0], deep=True)
    assert report.ok, report.errors
    poses = pq.read_table(packages[0] / "data" / "camera_pose" / "pose.parquet")[
        "pose9"
    ].to_pylist()
    assert poses[1][:3] == [2.5, 0.0, 0.0]
