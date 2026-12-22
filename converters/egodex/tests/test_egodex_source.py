import argparse
import json
import subprocess
import zipfile

import h5py
import numpy as np

from wmdata_egodex import adapter
from wmdata_standard.validator import validate_dataset


def test_inventory_preserves_missing_accepted_recordings(tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"video_name": x} for x in ["z", "a", "z"]]))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"scene": "z", "zip_rel": "source.zip", "stem": "z"}) + "\n"
    )
    rows = adapter.build_inventory(
        argparse.Namespace(accepted_index=index, scene_manifest=manifest, raw_root=tmp_path)
    )
    assert [x["trajectory_id"] for x in rows] == ["a", "z"]
    assert rows[0]["inventory_error"] == "accepted_id_missing_from_scene_manifest"
    assert not rows[1]["source_zip_exists"]


def test_low_confidence_hand_is_missing_not_zero_filled():
    source = {}
    names = ["leftHand", *["left" + x for x in adapter.FINGER_SUFFIXES]]
    for i, name in enumerate(names):
        matrices = np.repeat(np.eye(4)[None], 2, axis=0)
        matrices[:, :3, 3] = [i, 1, 2]
        source["transforms/" + name] = matrices
        source["confidences/" + name] = np.array([1.0, 0.1])
    rows = adapter.hand_rows(source, "left", 2, 0.2)
    assert len(rows[0]) == 21
    assert rows[0][0] == [0, 1, 2]
    assert rows[1] is None


def _write_egodex_fixture_pair(mp4_path, hdf5_path, frames=3):
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=32x18:r=30",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-g",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
    )
    with h5py.File(hdf5_path, "w") as root:
        cam = np.repeat(np.eye(4)[None], frames, axis=0)
        for idx in range(frames):
            cam[idx, :3, 3] = [0.1 * idx, 0.0, 1.0]
        root.create_dataset("transforms/camera", data=cam)
        root.create_dataset(
            "camera/intrinsic",
            data=np.array([[20.0, 0.0, 16.0], [0.0, 20.0, 9.0], [0.0, 0.0, 1.0]]),
        )
        for side in ("left", "right"):
            names = [f"{side}Hand", *[f"{side}{s}" for s in adapter.FINGER_SUFFIXES]]
            for j, name in enumerate(names):
                mats = np.repeat(np.eye(4)[None], frames, axis=0)
                mats[:, :3, 3] = [0.02 * j, 0.1, 0.4]
                root.create_dataset(f"transforms/{name}", data=mats)
                root.create_dataset(f"confidences/{name}", data=np.ones(frames))


def test_direct_raw_discovery_and_conversion_without_accepted_index(tmp_path):
    raw_root = tmp_path / "raw_egodex"
    raw_root.mkdir()

    staging = tmp_path / "build_zip"
    zip_mp4 = staging / "0.mp4"
    zip_h5 = staging / "0.hdf5"
    _write_egodex_fixture_pair(zip_mp4, zip_h5)
    with zipfile.ZipFile(raw_root / "fold_towel.zip", "w") as archive:
        archive.write(zip_mp4, "0.mp4")
        archive.write(zip_h5, "0.hdf5")

    extracted_mp4 = raw_root / "stack_cups" / "1.mp4"
    extracted_h5 = raw_root / "stack_cups" / "1.hdf5"
    _write_egodex_fixture_pair(extracted_mp4, extracted_h5)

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
    assert [row["trajectory_id"] for row in inventory] == [
        "fold_towel/0",
        "stack_cups/1",
    ]
    packages = sorted((out_root / "packages").iterdir())
    assert len(packages) == 2
    for pkg in packages:
        report = validate_dataset(pkg, deep=True)
        assert report.ok, report.errors
