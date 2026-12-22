import json

import numpy as np
import pytest

from hand_fixtures import profile, policy
from wmdata_qc_review.common import HandGeometrySample, WRIST_SCHEMA
from wmdata_checks.hand.hand_motion.cpu import motion_results, motion_events


def motion(values, times=None):
    p = profile(times=times if times is not None else tuple(i * 20_000_000 for i in range(len(values))))
    for sample, x in zip(p['geometry'], values):
        sample.points_ref[:, 0] = x
    return p


@pytest.mark.parametrize('values', [[i*.2 for i in range(25)], [(i*.02)**2*100 for i in range(25)]])
def test_fast_smooth_motion_is_not_a_jump(values):
    rr = motion_results(motion(values), policy())
    assert rr[0]['label'] == 'unknown'
    assert all(r['label'] == 'false' for r in rr[1:])


@pytest.mark.parametrize('kind', ['spike', 'step'])
def test_actual_jump_edges_are_localized_without_flagging_preceding_frame(kind):
    values = [0.]*25
    if kind == 'spike': values[12] = .3
    else: values[12:] = [.3]*13
    p = motion(values)
    rr = motion_results(p, policy())
    hits = [i for i, r in enumerate(rr) if r['label'] == 'true']
    assert hits == ([12, 13] if kind == 'spike' else [12])
    assert rr[12]['start_timestamp_ns'] == 220_000_000
    assert rr[12]['timestamp_ns'] == 240_000_000
    assert all(t not in rr[12]['metrics']['baseline_edge_end_timestamps_ns'] for t in [220_000_000, 240_000_000, 260_000_000])
    events = motion_events(p, rr)
    assert len(events) == 1 and events[0]['hit_edge_count'] == len(hits)
    assert events[0]['event_type'] == ('returning_jump_candidate' if kind == 'spike' else 'position_jump_candidate')
    json.dumps({'frames': rr, 'events': events}, allow_nan=False)


def test_reference_recipe_checks_hts_native_motion(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from wmdata_checks import checks_plan
    from wmdata_checks.hand._shared.parameters import parameters

    native = motion([0.] * 12 + [.1] * 13)
    native['provenance'].update(
        method_id='evophys/openxr-landmarks21@v1', origin='exact_conversion')
    wrist = profile(name='derived-wrist', schema=WRIST_SCHEMA, provenance='derived')
    wrist['provenance'].update(
        method_id='evophys/fastgarland_wilor_temporal_wrist_pose@v1', origin='derived')
    reader = SimpleNamespace(
        streams=[native['stream'], wrist['stream']],
        provenance=[native['provenance'], wrist['provenance']])
    monkeypatch.setattr(checks_plan, 'PackageReader', lambda source: reader)
    planned = checks_plan.prepare_checks(tmp_path, ['derived-wrist'], True)
    rows = motion_results(native, parameters(planned['config']['hand']))

    assert rows[0]['reason_code'] == 'no_valid_predecessor'
    assert [i for i, row in enumerate(rows) if row['label'] == 'true'] == [12]
    assert all(row['label'] == 'false' for i, row in enumerate(rows[1:], start=1) if i != 12)
    assert rows[12]['reason_code'] == 'wrist_position_jump_candidate'
    assert rows[12]['metrics']['motion_source']['source_class'] == 'native'
    assert rows[12]['metrics']['speed_gate_basis'] == 'native_speed'


def test_fast_finger_flick_does_not_trigger_wrist_motion():
    p = motion([0.]*25)
    p['geometry'][12].points_ref[4, 0] += .2
    rr = motion_results(p, policy())
    assert all(r['label'] != 'true' for r in rr)
    assert rr[12]['metrics']['fingertip_speeds_mps'][0] == pytest.approx(10.)


def test_wrist_jump_remains_visible_when_hand_shape_is_rigid():
    p = motion([0.]*12 + [.3]*13)
    hit = motion_results(p, policy())[12]
    delta = np.asarray(hit['metrics']['palm_displacements_m'])
    np.testing.assert_allclose(delta, np.tile([.3, 0., 0.], (5, 1)))
    assert hit['label'] == 'true'


def test_actual_irregular_timestamps_are_used_for_speed():
    times = np.cumsum([0] + [10_000_000, 35_000_000, 15_000_000, 20_000_000]*6).tolist()
    p = motion([t/1e9*5 for t in times], times)
    rr = motion_results(p, policy())
    assert all(r['label'] == 'false' for r in rr[1:])
    assert all(r['metrics']['wrist_speed_mps'] == pytest.approx(5.) for r in rr[1:])


def test_large_speed_from_tiny_displacement_is_below_noise_gate():
    p = motion([0., .001, 0.], [0, 1000, 2000])
    assert motion_results(p, policy())[1]['label'] == 'false'


def test_insufficient_neighborhood_is_unknown_for_a_large_step():
    rr = motion_results(motion([0., .3, .3]), policy())
    assert rr[1]['label'] == 'unknown'
    assert rr[1]['reason_code'] == 'insufficient_local_baseline'


@pytest.mark.parametrize('kind', ['missing', 'segment', 'gap', 'reset'])
def test_motion_does_not_bridge_boundaries_or_use_other_segment_baseline(kind):
    p = motion([0.]*12 + [.3]*13)
    config = policy()
    if kind == 'missing':
        samples = list(p['geometry'])
        samples[11] = HandGeometrySample(samples[11].timestamp_ns, 'fail', None, None, None)
        p['geometry'] = tuple(samples)
    elif kind == 'segment':
        for row in p['rows'][12:]: row['segment_id'] = 'new'
    elif kind == 'reset':
        config['hand']['stream_overrides'] = {'landmarks': {'segment_start_timestamps_ns': [240_000_000]}}
    else:
        p = motion([0.]*12 + [.3]*13, [i*20_000_000+(500_000_000 if i >= 12 else 0) for i in range(25)])
    assert motion_results(p, config)[12]['label'] == 'unknown'


def test_no_borrowed_neighborhood_across_missing_run():
    p = motion([0.]*12 + [.3, .3])
    samples = list(p['geometry'])
    samples[10] = HandGeometrySample(samples[10].timestamp_ns, 'fail', None, None, None)
    p['geometry'] = tuple(samples)
    assert motion_results(p, policy())[12]['reason_code'] == 'insufficient_local_baseline'


def test_wrist_only_stream_is_not_reinterpreted_as_landmarks21():
    rr = motion_results(profile(schema=WRIST_SCHEMA), policy())
    assert all(r['label'] == 'unknown' and r['reason_code'] == 'requires_landmarks21' for r in rr)
