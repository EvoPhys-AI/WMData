import json
import numpy as np
from wmdata_qc_review.common import LANDMARK_SCHEMA, WRIST_SCHEMA, JOINT_POSES_SCHEMA, HandGeometrySample
from wmdata_checks.hand._shared.parameters import DEFAULT_POLICY


def policy():
    return json.loads(DEFAULT_POLICY.read_text())


def profile(name='landmarks', schema=LANDMARK_SCHEMA, provenance='source', side='left',
            times=(0, 20_000_000, 40_000_000), trajectory=0):
    count = 21 if schema == LANDMARK_SCHEMA else 25 if schema == JOINT_POSES_SCHEMA else 1
    points = np.zeros((count, 3))
    points[:, 2] = -np.arange(count) * .02
    geometry, rows = [], []
    for t in times:
        root = None if schema == LANDMARK_SCHEMA else np.eye(4)
        geometry.append(HandGeometrySample(t, 'valid', points.copy(), None, root))
        row = {'timestamp_ns': t, 'status': 'valid', 'fail_reason': None}
        if schema == LANDMARK_SCHEMA:
            row['positions_ref'] = points.tolist()
        elif schema == WRIST_SCHEMA:
            row['wrist_pose9'] = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        rows.append(row)
    return {'stream': {'stream_id': name, 'schema_id': schema, 'side': side, 'provenance_id': provenance,
                       'trajectory_index': trajectory, 'timestamp_origin': 'sensor_capture'},
            'provenance': {'provenance_id': provenance, 'origin': 'native', 'method_id': None},
            'geometry': tuple(geometry), 'rows': rows}
