from fractions import Fraction
import json
import subprocess

import numpy as np
import pyarrow.parquet as pq
import pytest

from wmdata_realcam_vid import _package as package


def test_pose_and_time_contract():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[0, :3, 3] = [1, 2, 3]
    poses[1, 0, 0] = -1
    poses[2, 0, 3] = np.nan
    assert package.pose9_rows(poses) == [[1, 2, 3, 1, 0, 0, 0, 1, 0], None, None]
    assert package.derived_cfr_timestamps(4, Fraction(30)) == [0, 33333333, 66666667, 100000000]


def test_fragment_round_trip_with_public_validator(tmp_path):
    source = tmp_path / 'source.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=red:s=16x16:r=30', '-frames:v', '3',
                    '-c:v', 'libx264', '-g', '1', '-pix_fmt', 'yuv420p', str(source)], check=True)
    video = package.probe_video(source)
    stamps = package.derived_cfr_timestamps(3, Fraction(30))
    pose = [1, 2, 3, 1, 0, 0, 0, 1, 0]
    refs = [package.source_ref('synthetic-fixture', 'three-frames')]
    root = tmp_path / 'fragment'
    receipt = package.write_package(
        root, base_dataset_id='fixture', dataset_version='v1', trajectory_id='recording/one',
        source_recording_id='recording/one', rgb_source=source, video=video,
        rgb_timestamps_ns=stamps, pose_timestamps_ns=stamps, pose_values=[pose] * 3,
        calibration={'image_width': 16, 'image_height': 16, 'fx': 10, 'fy': 10, 'cx': 8, 'cy': 8},
        hands=None, provenance_specs={key: package.provenance('native', refs)
                                    for key in ['rgb', 'pose', 'calibration']}, deep_validate=True)
    assert receipt['validation']['errors'] == []
    assert receipt['rgb_samples'] == receipt['pose_samples'] == 3
    assert pq.read_table(root / 'data/camera_pose/pose.parquet')['pose9'].to_pylist() == [pose] * 3
    assert json.loads((root / 'dataset.json').read_text())['wmdata_version'] == '1.0'
    assert (root / 'data/rgb/source.mp4').read_bytes() == source.read_bytes()
