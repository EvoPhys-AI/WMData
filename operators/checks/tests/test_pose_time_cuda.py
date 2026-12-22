"""Real CUDA parity for metadata-only operators, with no pixel dependency."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wmdata_checks.vision import capture_gap, pose_static, parameters
from wmdata_checks import execution, runtime


CUDA = pytest.mark.skipif(os.environ.get('WMDATA_RUN_CUDA') != '1',
    reason='set WMDATA_RUN_CUDA=1 on an idle NVIDIA GPU')


def rows(times, positions=None):
    positions = positions or [0.] * len(times)
    return [dict(timestamp_ns=t, status='valid', pose9=[x,0,0,1,0,0,0,1,0])
        for t, x in zip(times, positions)]


def compare(monkeypatch, samples, targets, config=None):
    monkeypatch.setattr(pose_static, 'rows_for', lambda *_: samples)
    stream = dict(trajectory_index=0, camera_frame_id='cam')
    reader = SimpleNamespace(streams=[dict(**stream,
        schema_id='camera_pose/pose9@v1', stream_id='pose')])
    settings = parameters(['pose_static'], config or {})
    cpu = pose_static.edges(reader, stream, targets, settings)
    gpu = pose_static.edges(reader, stream, targets, settings, backend='cuda')
    assert cpu[0] == gpu[0]
    assert cpu[2:] == gpu[2:]
    for a, b in zip(cpu[1], gpu[1]):
        if a is None:
            assert b is None
        else:
            assert a == pytest.approx(b, abs=2e-5, rel=2e-9)
    return cpu, gpu


@CUDA
@pytest.mark.parametrize('origin', ['sensor_capture', 'synchronized_capture', 'derived'])
def test_large_capture_timestamps_exact_ties(origin):
    times = [2**62, 2**62+100, 2**62+201, 2**62+301]
    for limit in [100., 100.5, 101., 2**63, float('inf'), float('-inf'), float('nan')]:
        assert capture_gap.check(times, origin, limit, backend='cuda') == capture_gap.check(times, origin, limit)
    times = [-2**63, 2**63-1]
    assert capture_gap.check(times, origin, 2**63, backend='cuda') == capture_gap.check(times, origin, 2**63)


@CUDA
def test_capture_gap_derived_infinite_threshold(monkeypatch):
    from test_vision_atomic import Reader, constant
    from wmdata_checks.vision import evaluate_vision
    reader = Reader([constant(0)]*3)
    monkeypatch.setattr(reader, 'iter_video_frames', lambda *_: pytest.fail('must not decode'))
    config = {'gap_factor': 1e308}
    cpu, _ = evaluate_vision(reader, ['capture_gap'], config)
    gpu, _ = evaluate_vision(reader, ['capture_gap'], config, backend='cuda')
    assert cpu[0].rows == gpu[0].rows
    assert [row['capture_gap_candidate'] for row in gpu[0].rows] == ['unknown','false','false']


@CUDA
@pytest.mark.parametrize('case', ['stationary', 'translation_tie', 'motion_burst', 'fail', 'outside', 'gap', 'rotation'])
def test_pose_interval_evidence(monkeypatch, case):
    times = [0, 50_000_000, 100_000_000, 150_000_000]
    samples = rows(times)
    targets = [0, 100_000_000, 150_000_000]
    settings = None
    if case == 'translation_tie':
        samples = rows(times, [0., .125, .25, .375])
        settings = {'pose_translation_m_s': 2.5}
    elif case == 'motion_burst':
        samples = rows(times, [0., .1, 0., 0.])
    elif case == 'fail':
        samples[1]['status'] = 'fail'
        samples[1]['pose9'] = None
    elif case == 'outside':
        targets = [-1, 0, 100_000_000, 150_000_001]
    elif case == 'gap':
        samples[-1]['timestamp_ns'] = 5_000_000_000
        targets = [0, 100_000_000, 5_000_000_000]
    elif case == 'rotation':
        angle = np.deg2rad(2.)
        samples[1]['pose9'][3:] = [np.cos(angle),np.sin(angle),0,-np.sin(angle),np.cos(angle),0]
    compare(monkeypatch, samples, targets, settings)


@CUDA
@pytest.mark.parametrize('value', [[float('nan')]*9, [0.]*9, [0,0,0,1,0,0,2,0,0]])
def test_pose_bad_numeric_value_rejected(monkeypatch, value):
    samples = rows([0, 100_000_000]); samples[1]['pose9'] = value
    stream = dict(trajectory_index=0, camera_frame_id='cam')
    reader = SimpleNamespace(streams=[dict(**stream, schema_id='camera_pose/pose9@v1', stream_id='pose')])
    monkeypatch.setattr(pose_static, 'rows_for', lambda *_: samples)
    for backend in ['cpu', 'cuda']:
        with pytest.raises(ValueError):
            pose_static.edges(reader, stream, [0,100_000_000], parameters(['pose_static'], {}), backend=backend)


def test_pose_time_cuda_preflight_requires_cuda_without_nvdec(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    for operator in ['capture_gap', 'pose_static']:
        with pytest.raises(ValueError, match='no CPU fallback'):
            execution.preflight(None, runtime.parameters({'operators': [operator], 'backend': 'cuda'}))


@CUDA
def test_pose_time_preflight_does_not_import_video_decoder(monkeypatch):
    monkeypatch.setitem(sys.modules, 'PyNvVideoCodec', None)
    record = execution.preflight(None,
        runtime.parameters({'operators': ['capture_gap', 'pose_static'], 'backend': 'cuda'}))
    assert record['pose_geometry'] == 'cuda_fp64_with_cpu_boundary'
    assert record['capture_timestamps'] == 'cuda_int64'
    assert record['pixels'] == 'not_requested'


@CUDA
def test_pose_time_full_evaluation_does_not_decode(monkeypatch):
    from test_vision_atomic import Reader, constant
    from wmdata_checks.vision import evaluate_vision
    reader = Reader([constant(0)]*7)
    reader.streams.append(dict(schema_id='camera_pose/pose9@v1', stream_id='pose',
        trajectory_index=0, camera_frame_id='cam'))
    monkeypatch.setattr(reader, 'iter_video_frames', lambda *_: pytest.fail('must not decode'))
    monkeypatch.setattr(pose_static, 'rows_for', lambda *_: rows(reader.times))
    monkeypatch.setitem(sys.modules, 'PyNvVideoCodec', None)
    cpu, _ = evaluate_vision(reader, ['pose_static','capture_gap'], {})
    gpu, _ = evaluate_vision(reader, ['pose_static','capture_gap'], {}, backend='cuda')
    assert [(r.rows,r.support_ids) for r in cpu] == [(r.rows,r.support_ids) for r in gpu]
    assert reader.decode_count == 0


@CUDA
def test_rotation_threshold_ties_match_cpu(monkeypatch):
    """A CPU-derived threshold exposes last-bit decision differences."""
    rng = np.random.default_rng(1701)
    stream = dict(trajectory_index=0, camera_frame_id='cam')
    reader = SimpleNamespace(streams=[dict(**stream, schema_id='camera_pose/pose9@v1', stream_id='pose')])
    for _ in range(12):
        samples = rows([0,100_000_000])
        samples[0]['pose9'][3:] = rng.normal(size=6).tolist()
        samples[1]['pose9'][3:] = rng.normal(size=6).tolist()
        monkeypatch.setattr(pose_static, 'rows_for', lambda *_: samples)
        config = parameters(['pose_static'], {})
        speed = pose_static.edges(reader, stream, [0,100_000_000], config)[1][1]['rotation_deg_s']
        for threshold in [np.nextafter(speed, -np.inf), speed, np.nextafter(speed, np.inf)]:
            config['pose_rotation_deg_s'] = float(threshold)
            cpu = pose_static.edges(reader, stream, [0,100_000_000], config)
            gpu = pose_static.edges(reader, stream, [0,100_000_000], config, backend='cuda')
            assert cpu[0] == gpu[0], (speed, threshold, gpu[1])


@CUDA
def test_nonboundary_gpu_edges_do_not_call_cpu_geometry(monkeypatch):
    from wmdata_qc_review import common
    angle = np.deg2rad(20.)
    samples = rows([0,100_000_000])
    samples[1]['pose9'][3:] = [np.cos(angle),np.sin(angle),0,-np.sin(angle),np.cos(angle),0]
    stream = dict(trajectory_index=0,camera_frame_id='cam')
    reader = SimpleNamespace(streams=[dict(**stream,schema_id='camera_pose/pose9@v1',stream_id='pose')])
    monkeypatch.setattr(pose_static, 'rows_for', lambda *_: samples)
    monkeypatch.setattr(common, 'pose9_to_matrix', lambda *_: pytest.fail('nonboundary CPU geometry'))
    assert pose_static.edges(reader,stream,[0,100_000_000],parameters(['pose_static'],{}),backend='cuda')[0] == [None,False]


@CUDA
def test_translation_nondiagonal_threshold_ties(monkeypatch):
    samples = rows([0,100_000_000])
    samples[1]['pose9'][:3] = [.013,.017,.019]
    threshold = float(np.linalg.norm(np.array(samples[1]['pose9'][:3])))/.1
    for gate in [np.nextafter(threshold,-np.inf),threshold,np.nextafter(threshold,np.inf)]:
        compare(monkeypatch,samples,[0,100_000_000],{'pose_translation_m_s':float(gate)})


@CUDA
@pytest.mark.parametrize('axis', ['first','parallel'])
@pytest.mark.parametrize('norm', [np.nextafter(1e-12,0.),1e-12,np.nextafter(1e-12,np.inf),1e-10])
def test_rotation_axis_degeneracy_boundary(monkeypatch,axis,norm):
    samples = rows([0,100_000_000])
    samples[1]['pose9'][3:] = [norm,0,0,0,1,0] if axis=='first' else [1,0,0,1,norm,0]
    stream = dict(trajectory_index=0,camera_frame_id='cam')
    reader = SimpleNamespace(streams=[dict(**stream,schema_id='camera_pose/pose9@v1',stream_id='pose')])
    monkeypatch.setattr(pose_static, 'rows_for', lambda *_: samples)
    config = parameters(['pose_static'],{})
    if norm<=1e-12:
        for backend in ['cpu','cuda']:
            with pytest.raises(ValueError,match='degenerate'):
                pose_static.edges(reader,stream,[0,100_000_000],config,backend=backend)
    else:
        compare(monkeypatch,samples,[0,100_000_000])


@CUDA
def test_duplicate_valid_pose_timestamp_rejects_without_result(monkeypatch):
    samples = rows([0,0,100_000_000])
    stream = dict(trajectory_index=0,camera_frame_id='cam')
    reader = SimpleNamespace(streams=[dict(**stream,schema_id='camera_pose/pose9@v1',stream_id='pose')])
    monkeypatch.setattr(pose_static, 'rows_for', lambda *_: samples)
    for backend in ['cpu','cuda']:
        with pytest.raises(ZeroDivisionError):
            pose_static.edges(reader,stream,[0,100_000_000],parameters(['pose_static'],{}),backend=backend)
