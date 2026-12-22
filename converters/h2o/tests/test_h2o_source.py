import io
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from wmdata_h2o import adapter


def test_split_archive_closure_and_path_validation(tmp_path):
    for suffix, data in [('aa', b'abc'), ('ab', b'def')]:
        (tmp_path/f'subject1_v1_1.tar.gz.part{suffix}').write_bytes(data)
    (tmp_path/'subject1_v1_1.tar.gz.partac.part').write_bytes(b'incomplete')
    parts = adapter.discover_parts(tmp_path, 'subject1')
    with io.BufferedReader(adapter.ConcatenatedParts(parts)) as source:
        assert source.read() == b'abcdef'
    for path in ['../escape', '/absolute', 'a\\b']:
        with pytest.raises(ValueError, match='unsafe'):
            adapter.normalized_member(path)


def test_camera_anchor_and_pose_payload_round_trip(tmp_path):
    source = {}
    for i, camera in enumerate(adapter.CAMERAS):
        matrices = np.repeat(np.eye(4)[None], 2, axis=0)
        matrices[:, :3, 3] = [10+i, 20, 30]
        source[camera] = matrices
    result, drift = adapter.camera_poses_in_reference(source, 1e-8)
    assert drift == 0
    np.testing.assert_allclose(result['cam0'][0], np.eye(4))
    rows = adapter.pose9_rows(result['cam1'])
    assert rows == [[1, 0, 0, 1, 0, 0, 0, 1, 0]] * 2
    path = tmp_path/'payload.parquet'
    adapter.write_parquet(path, pa.table({'pose9': pa.array(rows, type=pa.list_(pa.float32(), 9))}))
    assert pq.read_table(path)['pose9'].to_pylist() == rows
    source['cam0'][1, 0, 3] += 1
    with pytest.raises(ValueError, match='not trajectory-stable'):
        adapter.camera_poses_in_reference(source, 1e-8)


def test_invalid_rotations_and_installed_standard_gate(tmp_path):
    matrix = np.eye(4)[None]
    matrix[0, 0, 0] = -1
    with pytest.raises(ValueError, match='not proper'):
        adapter.validate_pose_matrices('reflected', matrix)
    for legacy_root in [None, tmp_path/'not-a-checkout']:
        with pytest.raises(ValueError, match='WMData validator failed'):
            adapter.optional_validate(tmp_path, legacy_root)
