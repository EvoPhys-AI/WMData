"""Atomic selection, native clocks and source bindings."""
from types import SimpleNamespace
import numpy as np
import pytest

import wmdata_checks.hand as hand
from wmdata_checks.hand import out_of_frame


def stream(sid, schema='hand/landmarks21@v1', side='left', provenance='native'):
    return dict(stream_id=sid, schema_id=schema, side=side, provenance_id=provenance,
                trajectory_index=0, timestamp_origin='sensor_capture')


def rows(times=(0, 20_000_000, 40_000_000), failed=False):
    points = np.zeros((21, 3))
    points[:, 2] = -np.arange(21) * .02
    return [dict(timestamp_ns=t, status='fail' if failed else 'valid', fail_reason=None,
                 positions_ref=None if failed else points.tolist()) for t in times]


def reader(monkeypatch, streams, data):
    monkeypatch.setattr(hand, 'rows_for', lambda r, s: data[s['stream_id']])
    return SimpleNamespace(streams=streams, provenance=[
        dict(provenance_id='native', origin='native', method_id=None),
        dict(provenance_id='fast', origin='derived', method_id='hand/fast-garland@v1')])


def test_requested_only_and_failed_observations(monkeypatch):
    r = reader(monkeypatch, [stream('a')], {'a': rows(failed=True)})
    def forbidden(*args):
        pytest.fail('unrequested computation')
    monkeypatch.setattr(hand.motion, 'motion_results', forbidden)
    monkeypatch.setattr(hand.bone, 'bone_results', forbidden)
    monkeypatch.setattr(hand.wrist, 'evaluate', forbidden)
    monkeypatch.setattr(hand, 'prepare_profile', forbidden)
    output, diagnostics = hand.evaluate_hand(r, ['hand_unavailable'], {})
    assert [o.operator_id for o in output] == ['hand_unavailable']
    assert [x['hand_unavailable'] for x in output[0].rows] == ['true'] * 3
    assert all(d['operator_id'] == 'hand_unavailable' for d in diagnostics)


def test_native_and_fastgarland_source_policy_and_times(monkeypatch):
    targets = [stream('native'), stream('fitted', provenance='fast')]
    r = reader(monkeypatch, targets, {'native': rows(), 'fitted': rows((5, 20_000_005, 40_000_005))})
    output, diagnostics = hand.evaluate_hand(r, ['hand_motion'], {})
    assert [x['timestamp_ns'] for x in output[1].rows] == [5, 20_000_005, 40_000_005]
    assert {d['source_resolution']['source_class'] for d in diagnostics} == {'native', 'fastgarland'}
    assert {d['thresholds']['motion_speed_warning_mps'] for d in diagnostics} == {1.5, 2.0}
    assert output[0].rows[0]['motion_outlier'] == 'unknown'


def test_failed_motion_and_bone_stay_unknown(monkeypatch):
    r = reader(monkeypatch, [stream('a')], {'a': rows(failed=True)})
    output, _ = hand.evaluate_hand(r, ['hand_motion', 'hand_bone'], {})
    assert all(v == 'unknown' for o in output for row in o.rows
               for k, v in row.items() if k != 'timestamp_ns')


def test_wrist_opt_in_pairs_exact_time_and_support(monkeypatch):
    a, b = stream('a'), stream('b', 'hand/wrist_pose@v1')
    data = {'a': rows((0, 20_000_000)), 'b': [dict(timestamp_ns=t, status='valid', fail_reason=None,
              wrist_pose9=[0, 0, 0, 1, 0, 0, 0, 1, 0]) for t in (0, 30_000_000)]}
    r = reader(monkeypatch, [a, b], data)
    output, _ = hand.evaluate_hand(r, ['wrist_consistency'], {'hand': {'wrist_landmark_pairs': [
        dict(landmark_stream_id='a', wrist_stream_id='b')]}})
    assert output[0].support_ids == ['b'] and output[1].support_ids == ['a']
    assert output[0].rows == [dict(timestamp_ns=0, wrist_landmark_inconsistent='false'),
                             dict(timestamp_ns=20_000_000, wrist_landmark_inconsistent='unknown')]
    assert output[1].rows[-1] == dict(timestamp_ns=30_000_000, wrist_landmark_inconsistent='unknown')


def test_visibility_split_keeps_only_own_support(monkeypatch):
    rgb = stream('rgb', 'rgb/frames@v1', None)
    bindings = dict(left='native-left', right='fitted-right', pose='pose', calibration='cal')
    def geometry(*args):
        return [SimpleNamespace(target=rgb, rows=[dict(timestamp_ns=7, left_hand_out_of_frame='false',
                              right_hand_out_of_frame='true')])], [
            dict(rgb_stream_id='rgb', side=s, bindings=bindings.copy()) for s in ('left', 'right')]
    monkeypatch.setattr(out_of_frame, 'geometry_evaluate', geometry)
    output, diagnostics = out_of_frame.evaluate(SimpleNamespace(), {})
    assert output[0].support_ids == ['native-left', 'pose', 'cal']
    assert output[1].support_ids == ['fitted-right', 'pose', 'cal']
    assert output[0].instance_id == 'left:native-left'
    assert output[1].rows == [dict(timestamp_ns=7, hand_out_of_frame='true')]
    assert 'right' not in diagnostics[0]['bindings']


def test_missing_or_ambiguous_hand_stays_unknown(monkeypatch):
    import wmdata_checks.hand.hand_out_of_frame.cpu as visibility
    rgb = dict(stream('rgb', 'rgb/frames@v1', None), camera_frame_id='camera', pixel_domain_id='pixels', modality='rgb')
    # Two left candidates cannot be selected by guessing; no right candidate.
    r = SimpleNamespace(streams=[rgb, stream('native-left'), stream('fitted-left', provenance='fast')],
        provenance=[], dataset={'dataset_id': 'd'}, video_extents=lambda sid: [])
    monkeypatch.setattr(visibility, 'rows_for', lambda reader, s: [{'timestamp_ns': 13}] if s is rgb else [])
    output, diagnostics = out_of_frame.evaluate(r, {})
    assert len(output) == 2
    assert [o.instance_id for o in output] == ['left:unresolved', 'right:unresolved']
    assert all(o.rows == [dict(timestamp_ns=13, hand_out_of_frame='unknown')] for o in output)
    assert all(d['reason'] == 'hand_binding_missing_or_ambiguous' for d in diagnostics)


def test_selection_rejects_unknown_config_and_streams(monkeypatch):
    r = reader(monkeypatch, [stream('a')], {'a': rows()})
    with pytest.raises(ValueError, match='configuration'):
        hand.evaluate_hand(r, ['hand_motion'], {'typo': 1})
    with pytest.raises(ValueError, match='hand_stream_ids'):
        hand.evaluate_hand(r, ['hand_motion'], {'hand_stream_ids': ['missing']})
    output, _ = hand.evaluate_hand(r, ['hand_unavailable'], {'hand_stream_ids': []})
    assert output == []


def test_real_projection_separate_sides_and_rgb_clock(monkeypatch):
    import wmdata_checks.hand.hand_out_of_frame.cpu as visibility
    from wmdata_qc_review.common import CalibrationSample
    rgb = dict(stream('rgb', 'rgb/frames@v1', None), modality='rgb', camera_frame_id='c', pixel_domain_id='p')
    left, right = dict(stream('left'), modality='hand'), dict(stream('right', side='right', provenance='fast'), modality='hand')
    pose = dict(stream('pose', 'camera_pose/pose9@v1', None), modality='camera_pose', camera_frame_id='c')
    cal = dict(stream('cal', 'camera_calibration/pinhole@v1', None), modality='camera_calibration',
               camera_frame_id='c', pixel_domain_id='p', sample_count=1)
    inside = np.column_stack((np.linspace(-.15, .15, 21), np.linspace(-.04, .04, 21), np.ones(21)))
    outside = inside.copy()
    outside[20, 0] = 4
    data = {'rgb': [dict(timestamp_ns=t) for t in (3, 20_000_003)],
            'pose': [dict(timestamp_ns=t, status='valid', pose9=[0, 0, 0, 1, 0, 0, 0, 1, 0]) for t in (0, 20_000_000)],
            'left': [dict(timestamp_ns=t, status='valid', positions_ref=inside.tolist()) for t in (0, 20_000_000)],
            'right': [dict(timestamp_ns=t, status='valid', positions_ref=outside.tolist()) for t in (0, 20_000_000)]}
    r = SimpleNamespace(streams=[rgb, left, right, pose, cal], dataset={'dataset_id': 'd'},
        provenance=[dict(provenance_id='native', origin='native', method_id=None),
                    dict(provenance_id='fast', origin='derived', method_id='hand/fast-garland@v1')],
        extents=[dict(stream_id='cal', file_id='f')], files_by_id={'f': {'content_type': 'cal'}},
        component=lambda *args: SimpleNamespace(to_pylist=lambda: [dict(timestamp_ns=0)]),
        video_extents=lambda sid: [dict(file=dict(video_width=640, video_height=480))])
    monkeypatch.setattr(visibility, 'rows_for', lambda reader, s: data[s['stream_id']])
    monkeypatch.setattr(visibility, 'calibration_samples', lambda *args: [CalibrationSample(
        0, 'valid', 640, 480, 'camera_calibration/pinhole@v1', 'pinhole',
        dict(fx=100., fy=100., cx=319.5, cy=239.5))])
    output, _ = hand.evaluate_hand(r, ['hand_out_of_frame'], {})
    assert output[0].rows == [dict(timestamp_ns=t, hand_out_of_frame='false') for t in (3, 20_000_003)]
    assert output[1].rows == [dict(timestamp_ns=t, hand_out_of_frame='true') for t in (3, 20_000_003)]
    assert output[0].support_ids == ['left', 'pose', 'cal']
    assert output[1].support_ids == ['right', 'pose', 'cal']
