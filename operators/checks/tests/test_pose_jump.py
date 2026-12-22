"""Behavioral checks for pose_jump on hand-built pose series."""
import sys

import numpy as np
import pytest

from wmdata_checks import execution, pose as pose_checks, runtime
from wmdata_checks.pose import evaluate_pose, pose_jump

MS = 1_000_000
STEP = 33 * MS


def pose9(x=0., yaw=0.):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return [x, 0., 0., c, s, 0., -s, c, 0.]


def series(path, status=None, step=STEP):
    """Rows from (x_m, yaw_deg) pairs; a None entry is a failed sample."""
    rows = []
    for i, value in enumerate(path):
        failed = value is None or (status is not None and status[i] == 'fail')
        rows.append(dict(timestamp_ns=i*step, status='fail' if failed else 'valid',
                         pose9=None if failed else pose9(*value)))
    return rows


def drift(n, start=0., speed=0.001, yaw=0.):
    return [(start+i*speed, yaw+i*0.02) for i in range(n)]


def run(rows, **config):
    return pose_jump.assess(rows, pose_jump.parameters(config))


def hits(labels):
    return [i for i, label in enumerate(labels) if label == 'true']


def test_translation_jump_marks_only_the_frame_with_the_new_pose():
    path = drift(60)
    path += [(x+0.05, yaw) for x, yaw in drift(60, start=path[-1][0]+0.001, yaw=path[-1][1]+0.02)]
    labels, evidence = run(series(path))
    assert hits(labels) == [60]
    event = evidence['events'][0]
    assert event['trigger'] == 'translation'
    assert event['end_timestamp_ns'] == 60*STEP and event['start_timestamp_ns'] == 59*STEP
    assert event['d_cm'] == pytest.approx(5.1)
    assert event['baseline_ratio'] == pytest.approx(51, rel=.01)
    assert event['neighbor_ratio'] == pytest.approx(51, rel=.01)
    assert not event['after_gap'] and not event['returns']
    assert evidence['summary']['event_count'] == 1


def test_rotation_jump_uses_its_own_conditions():
    path = drift(60)
    x = path[-1][0]
    path += [(x+0.001*(i+1), 6.+path[-1][1]+0.02*i) for i in range(60)]
    labels, evidence = run(series(path))
    assert hits(labels) == [60]
    assert evidence['events'][0]['trigger'] == 'rotation'
    assert evidence['events'][0]['r_deg'] == pytest.approx(6.)


def test_both_channels_can_trigger_one_event():
    path = drift(60)
    path += [(x+0.05, yaw+6.) for x, yaw in drift(60, start=path[-1][0]+0.001, yaw=path[-1][1]+0.02)]
    assert run(series(path))[1]['events'][0]['trigger'] == 'both'


def test_held_samples_fold_into_the_catch_up_step():
    """A stall followed by a catch-up keeps the average speed, so it is not a jump."""
    path = [(0.01*i, 0.) for i in range(40)]
    path += [path[-1]]*5
    path += [(path[-1][0]+0.06+0.01*i, 0.) for i in range(40)]
    labels, evidence = run(series(path))
    assert not hits(labels) and not evidence['events']
    assert labels[40:45] == ['false']*5


def test_trailing_hold_has_no_step_to_judge():
    path = drift(40)
    labels, _ = run(series(path+[path[-1]]*4))
    assert labels[-4:] == ['unknown']*4
    assert labels[30] == 'false'


def test_held_sample_before_a_jump_is_never_true():
    path = drift(40)
    path += [path[-1]]*2
    path += [(x+0.08, yaw) for x, yaw in drift(40, start=path[-1][0]+0.001)]
    labels, _ = run(series(path))
    assert hits(labels) == [42]
    assert labels[40:42] == ['false']*2


def test_gap_and_failed_sample_are_unknown_steps():
    path = drift(120)
    rows = series(path)
    for row in rows[60:]:
        row['timestamp_ns'] += 500*MS
    labels, evidence = run(rows)
    assert labels[60] == 'unknown'
    assert evidence['summary']['unknown_gap_fraction'] > 0
    rows = series(path[:30]+[None]+path[31:])
    labels, _ = run(rows)
    assert labels[30] == 'unknown' and labels[31] == 'unknown'


def test_jump_right_after_a_gap_still_hits_and_is_flagged():
    path = drift(60)+[(x+0.05, yaw) for x, yaw in drift(60, start=0.0601)]
    rows = series(path)
    for row in rows[59:]:
        row['timestamp_ns'] += 500*MS
    labels, evidence = run(rows)
    assert hits(labels) == [60]
    assert evidence['events'][0]['after_gap']


def test_short_stream_has_no_baseline():
    labels, evidence = run(series([(0.1*i, 0.) for i in range(5)]))
    assert labels == ['unknown']*5
    assert evidence['events'] == []
    assert evidence['summary']['unknown_baseline_fraction'] == pytest.approx(1.)


@pytest.mark.parametrize('rows', [[], series([(0., 0.)]), series([(0., 0.)]*4), series([None, None])])
def test_streams_without_steps_are_unknown(rows):
    labels, evidence = run(rows)
    assert labels == ['unknown']*len(rows)
    assert evidence['status'] == 'insufficient_pose_samples'


def test_small_step_never_hits_however_large_the_ratio():
    path = [(1e-5*(i % 2), 0.) for i in range(60)]
    path += [(0.02+1e-5*(i % 2), 0.) for i in range(60)]
    assert not hits(run(series(path))[0])


def test_sustained_acceleration_is_not_isolated():
    speeds = list(np.linspace(0.001, 0.2, 60))
    assert not hits(run(series([(sum(speeds[:i]), 0.) for i in range(60)]))[0])


def burst(length, step=0.05):
    path = drift(60)
    for _ in range(length):
        path.append((path[-1][0]+step, path[-1][1]))
    x, yaw = path[-1]
    return path+[(x+0.001*(i+1), yaw+0.02*(i+1)) for i in range(60)]


def test_correction_1_drops_the_start_of_sustained_fast_motion():
    rows = series(burst(5))
    assert not hits(run(rows)[0])
    assert hits(run(rows, sustained_ratio=1e9)[0]) == [60, 64]


def turn(a, b):
    """Two consecutive rotation steps, a then b degrees."""
    path = drift(60)
    x, yaw = path[-1]
    path += [(x+0.001, yaw+a), (x+0.002, yaw+a+b)]
    x, yaw = path[-1]
    return path+[(x+0.001*(i+1), yaw+0.02*(i+1)) for i in range(60)]


def test_correction_2_requires_rotation_only_hits_to_clear_both_neighbours():
    rows = series(turn(9, 8))
    assert not hits(run(rows)[0])
    assert hits(run(rows, rotation_only_neighbor_ratio=1e-9)[0]) == [60, 61]
    assert hits(run(series(turn(20, 1)))[0]) == [60]


def test_correction_2_leaves_translation_alone():
    path = burst(2, 0.09)
    assert hits(run(series(path))[0]) == [60, 61]


def test_returning_spike_is_flagged_on_the_first_hit():
    path = drift(60)
    x = path[-1][0]
    path += [(x+0.1, 1.2), (x+0.102, 1.22), (x+0.104, 1.24)]
    path += [(x+0.006+0.001*i, 1.26+0.02*i) for i in range(60)]
    _, evidence = run(series(path))
    assert [e['returns'] for e in evidence['events']] == [True, False]


def test_first_six_seconds_flag_keeps_the_hit():
    path = drift(60)+[(x+0.05, yaw) for x, yaw in drift(240, start=0.0601)]
    labels, evidence = run(series(path))
    assert hits(labels) == [60] and evidence['events'][0]['in_first_6s']
    path = drift(240)+[(x+0.05, yaw) for x, yaw in drift(60, start=0.2401)]
    assert not run(series(path))[1]['events'][0]['in_first_6s']


def test_events_are_json_safe_when_the_baseline_is_exactly_zero():
    import json
    # Alternating poses at equal distance from a still baseline would divide by zero.
    path = [(float(i % 2)*0.04, 0.) for i in range(60)]
    labels, evidence = run(series(path))
    json.dumps(evidence, allow_nan=False)
    assert not hits(labels)
    still = [(x, 0.) for x in np.cumsum([1e-6]*40)]
    still[20] = (0.08, 0.)
    labels, evidence = run(series(still))
    json.dumps(evidence, allow_nan=False)


def test_baseline_window_converts_to_steps_from_the_sample_rate():
    path = drift(60)+[(x+0.05, yaw) for x, yaw in drift(60, start=0.0601)]
    assert hits(run(series(path))[0]) == [60]
    assert not hits(run(series(path, step=150*MS))[0])
    assert hits(run(series(path, step=150*MS), baseline_window_ms=500.)[0]) == [60]


def test_held_data_keeps_a_baseline_of_folded_steps():
    """Pose updating at 5 Hz inside a 30 Hz Stream has one step per ±200 ms."""
    path = []
    for x, yaw in drift(60)+[(x+0.2, yaw) for x, yaw in drift(60, start=0.0601)]:
        path += [(x, yaw)]*6
    labels, evidence = run(series(path))
    assert hits(labels) == [360]
    assert evidence['events'][0]['start_timestamp_ns'] == 354*STEP


def test_invalid_status_and_config_are_rejected():
    with pytest.raises(ValueError, match='Invalid pose status'):
        run([dict(timestamp_ns=0, status='held', pose9=pose9())])
    with pytest.raises(ValueError, match='Unknown pose_jump'):
        pose_jump.parameters({'min_translation': 1})
    for bad in ({'min_translation_m': 0}, {'baseline_ratio': float('nan')}, {'neighbor_ratio': True},
                {'min_baseline_steps': 2.5}):
        with pytest.raises(ValueError):
            pose_jump.parameters(bad)


class Reader:
    def __init__(self, *ids):
        self.streams = [dict(schema_id='camera_pose/pose9@v1', stream_id=x, trajectory_index=0) for x in ids]
        self.streams.append(dict(schema_id='rgb/frames@v1', stream_id='rgb', trajectory_index=0))


def test_evaluate_runs_per_pose_stream_on_its_own_timeline(monkeypatch):
    rows = series(drift(60)+[(x+0.05, yaw) for x, yaw in drift(60, start=0.0601)])
    monkeypatch.setattr(pose_checks, 'rows_for', lambda reader, stream: rows)
    reader = Reader('left', 'right')
    results, diagnostics = evaluate_pose(reader, ['pose_jump'], {})
    assert [r.target['stream_id'] for r in results] == ['left', 'right']
    assert results[0].support_ids == []
    assert [r['timestamp_ns'] for r in results[0].rows] == [r['timestamp_ns'] for r in rows]
    assert set(results[0].rows[0]) == {'timestamp_ns', 'pose_jump_candidate'}
    assert results[0].rows[60]['pose_jump_candidate'] == 'true'
    assert diagnostics[0]['stream_id'] == 'left' and diagnostics[0]['pose_series_execution'] == 'cpu'
    assert len(diagnostics[0]['events']) == 1
    only, _ = evaluate_pose(reader, ['pose_jump'], {'stream_ids': ['right']})
    assert [r.target['stream_id'] for r in only] == ['right']


@pytest.mark.parametrize('config', [{'stream_ids': ['rgb']}, {'stream_ids': []}, {'stream_ids': 'left'},
                                    {'stream_ids': ['left', 'left']}, {'pose_streams': {}}])
def test_evaluate_rejects_bad_binding(config):
    with pytest.raises(ValueError):
        evaluate_pose(Reader('left'), ['pose_jump'], config)


def test_plan_only_stores_the_pose_group_when_selected():
    assert 'pose' not in runtime.parameters({'operators': ['capture_gap']})
    assert runtime.parameters({'operators': ['pose_jump']})['pose'] == {}
    plan = runtime.parameters({'operators': ['pose_jump'], 'pose': {'min_translation_m': 0.05}})
    assert runtime.parameters(plan) == plan
    with pytest.raises(ValueError, match='without a selected operator'):
        runtime.parameters({'operators': ['capture_gap'], 'pose': {'min_translation_m': 0.05}})


@pytest.mark.parametrize('backend', ['cpu', 'cuda'])
def test_execution_record_states_the_cpu_series_path(monkeypatch, backend):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    plan = runtime.parameters({'operators': ['pose_jump'], 'backend': backend})
    record = execution.preflight(None, plan)
    assert record['pose_series'] == 'cpu'
    assert 'pose_geometry' not in record
    execution.validate_record(record, plan)


def test_cuda_run_mixed_with_a_gpu_check_keeps_the_record_valid():
    plan = runtime.parameters({'operators': ['pose_jump', 'overexposure'], 'backend': 'cuda'})
    record = {**execution.layout(plan), 'python': '3.12', 'cupy': '14.2', 'cuda_runtime': 13000,
              'cuda_driver': 13000, 'gpu': 'test', 'logical_device': 0, 'PyNvVideoCodec': '2.2.3'}
    assert record['pose_series'] == 'cpu'
    execution.validate_record(record, plan)


def test_publish_and_validate_on_the_pose_timeline(quality_source, tmp_path):
    from wmdata_checks.catalog import CHECKS
    from wmdata_checks.publication import produce, validate
    from wmdata_operator_support.package import rows_for
    from wmdata_qc_review.common import PackageReader
    source, _ = quality_source
    output = tmp_path/'out'
    receipt = produce(source, output, 'pose-jump-v1', tmp_path/'work', {'operators': ['pose_jump']})
    base, reader = PackageReader(source), PackageReader(output)
    target = [s for s in base.streams if s['schema_id'] == 'camera_pose/pose9@v1']
    assert len(receipt['results']) == len(target) > 0
    assert receipt['execution']['pose_series'] == 'cpu'
    field = CHECKS['pose_jump'].field
    published = reader.streams_by_id[receipt['results'][0]['stream_id']]
    assert published['schema_id'] == 'evophys/quality/pose_jump@v1'
    rows = rows_for(reader, published)
    assert [r['timestamp_ns'] for r in rows] == [r['timestamp_ns'] for r in rows_for(base, target[0])]
    assert all(r[field] in ('true', 'false', 'unknown') for r in rows)
    assert validate(source, output)['semantic_recomputed']
