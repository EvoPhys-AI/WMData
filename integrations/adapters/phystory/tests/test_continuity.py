from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from wmtrain.model.preprocess.prepare_wmdata import prepare_sequence


def test_declared_capture_gap_starts_new_segment_without_dropping_boundary_frame(tmp_path):
    times = np.rint(np.arange(129) * 1e9 / 30).astype(np.int64)
    pose = [0., 0., 0., 1., 0., 0., 0., 1., 0.]

    class Package:
        root = tmp_path
        dataset = {'dataset_id': 'test', 'dataset_version': 'v1'}

        def video_descriptor(self, stream):
            return {'timestamps_ns': times,
                    'path': '/explicit/source.mp4', 'width': 640, 'height': 480}

        def video_frame_indices(self, stream):
            return np.arange(129)

        def stream_table(self, stream):
            if stream['schema_id'] == 'camera_pose/pose9@v1':
                return pa.Table.from_pylist([{'timestamp_ns': int(t), 'status': 'valid', 'pose9': pose} for t in times])
            return pa.Table.from_pylist([{'timestamp_ns': 0, 'status': 'valid',
                'fx': 200., 'fy': 200., 'cx': 320., 'cy': 240.}])

    sequence = {'package': Package(), 'trajectory': {'trajectory_index': 0,
        'trajectory_id': 'recording', 'source_recording_id': 'recording'},
        'rgb_stream': {'stream_id': 'rgb', 'camera_frame_id': 'camera', 'pixel_domain_id': 'pixels'},
        'pose_stream': {'stream_id': 'pose', 'schema_id': 'camera_pose/pose9@v1'},
        'hand_streams': [], 'calibration_stream': {'stream_id': 'cal', 'schema_id': 'camera_calibration/pinhole@v1'},
        'base_sequence_id': 'sequence', 'continuity_breaks_ns': np.array([times[64]])}
    args = SimpleNamespace(missing_hand_policy='allow', max_model_frames=None,
                           max_pose_gap_ms=None, max_hand_distance_ms=100.)
    plans, rejected = prepare_sequence(sequence, tmp_path / 'plans', args)
    assert rejected is None and len(plans) == 2
    second = np.load(plans[1]['timeline_path'])
    assert int(second['source_frame_indices'][0]) == 64
    assert int(second['source_timestamps_ns'][0]) == int(times[64])
    assert plans[0]['segment_model_frame_offset'] == 0
    assert plans[1]['segment_model_frame_offset'] == 64
