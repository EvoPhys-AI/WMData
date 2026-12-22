"""Independent geometric controls and real H.264 WMData publication checks.

These tests establish the candidate contract, not visual annotation accuracy or
occlusion detection. Integration tests use the ordinary Core fixture and retain
its video rather than bypassing input/output conformance validation.
"""
import copy
import json
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_checks.hand.hand_out_of_frame.geometry import classify_points, nearest_row
from wmdata_operator_support.package import rows_for
from wmdata_qc_review.common import CALIBRATION_MODELS, CalibrationSample, PackageReader


TIMES = [0, 250_000_000, 500_000_000, 750_000_000]
LEFT = 'left_hand_out_of_frame'
RIGHT = 'right_hand_out_of_frame'


def calibration(model='pinhole'):
    schema = f'camera_calibration/{model}@v1'
    parameters = dict.fromkeys(CALIBRATION_MODELS[schema][1], 0.0)
    parameters.update(fx=100.0, fy=100.0, cx=319.5, cy=239.5)
    if model == 'double_sphere':
        parameters.update(xi=0.5, alpha=0.6)
    return CalibrationSample(0, 'valid', 640, 480, schema, model, parameters)


def hand(count=21):
    return np.column_stack((np.linspace(-0.15, 0.15, count),
                            np.linspace(-0.04, 0.04, count), np.ones(count)))


@pytest.mark.parametrize('count', [21, 25])
def test_inside_means_encoded_joints_inside_not_occlusion_truth(count):
    result = classify_points(hand(count), calibration())
    assert result['label'] == 'false'
    assert result['metrics']['joint_count'] == count
    assert len(result['pixels']) == count
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('axis,value', [(0, -4.0), (0, 4.0), (1, -3.0), (1, 3.0)])
def test_one_joint_well_outside_any_edge_is_candidate(axis, value):
    points = hand()
    points[20, axis] = value
    result = classify_points(points, calibration())
    assert result['label'] == 'true'
    assert result['metrics']['far_outside_count'] == 1


@pytest.mark.parametrize('pixel_x', [-3.0, -0.5, 2.0, 637.0, 639.5, 642.0])
def test_border_uncertainty_band_is_unknown(pixel_x):
    points = hand()
    points[20, 0] = (pixel_x - 319.5) / 100.0
    assert classify_points(points, calibration())['label'] == 'unknown'


def test_translation_entirely_outside_and_pinhole_behind_are_candidates():
    points = hand()
    points[:, 0] += 4
    assert classify_points(points, calibration())['label'] == 'true'
    points = hand()
    points[:, 2] = -1
    result = classify_points(points, calibration())
    assert result['label'] == 'true'
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('kind', ['nan', 'inf', 'wrong_shape', 'degenerate', 'singular'])
def test_invalid_or_singular_geometry_remains_unknown(kind):
    points = hand()
    if kind == 'nan':
        points[1, 0] = np.nan
    elif kind == 'inf':
        points[1, 0] = np.inf
    elif kind == 'wrong_shape':
        points = points[:1]
    elif kind == 'degenerate':
        points[:] = points[0]
    else:
        points[1] = [0, 0, 0]
    result = classify_points(points, calibration())
    assert result['label'] == 'unknown'
    json.dumps(result, allow_nan=False)


def test_failed_or_missing_calibration_does_not_become_inside():
    assert classify_points(hand(), replace(calibration(), status='fail'))['label'] == 'unknown'
    assert classify_points(hand(), replace(calibration(), parameters={}))['label'] == 'unknown'


@pytest.mark.parametrize('key,value', [('fx', 0), ('fy', -1), ('fx', float('nan'))])
def test_invalid_focal_length_is_unknown_without_requiring_core_preflight(key, value):
    cal = calibration()
    assert classify_points(hand(), replace(cal, parameters={**cal.parameters, key: value}))['label'] == 'unknown'


@pytest.mark.parametrize('outside', [False, True])
def test_fisheye624_without_verified_domain_is_unknown(outside):
    points = hand()
    if outside:
        points[:, 0] += 30
    assert classify_points(points, calibration('fisheye624'))['label'] == 'unknown'


@pytest.mark.parametrize('model', ['fisheye624', 'double_sphere'])
def test_legal_negative_z_wide_angle_rays_are_not_pinhole_rejected(model):
    points = hand()
    points[:, 0] += 1
    points[:, 2] = -0.1
    domain = {'valid_radius_px': 300, 'max_solid_angle_rad': 2.4,
              'source': 'synthetic-calibration-domain-control'}
    result = classify_points(points, calibration(model), domain=domain)
    assert result['label'] == 'false'
    assert result['metrics']['outside_model_count'] == 0


def test_verified_fisheye_angular_and_circular_domains_are_enforced():
    domain = {'valid_radius_px': 300, 'max_solid_angle_rad': 1.0,
              'source': 'synthetic-calibration-domain-control'}
    points = hand()
    points[:, 0] += 2
    result = classify_points(points, calibration('fisheye624'), domain=domain)
    assert result['label'] == 'unknown'
    assert result['reason'] == 'projection_outside_calibrated_domain'
    assert result['metrics']['outside_model_count'] == 21
    assert len(result['pixels']) == 21 and np.isfinite(result['pixels']).all()
    domain.update(valid_radius_px=100, max_solid_angle_rad=2.4)
    assert classify_points(points, calibration('fisheye624'), domain=domain)['label'] == 'true'


@pytest.mark.parametrize('radius', [50, 300])
def test_one_fisheye_ray_outside_calibrated_domain_cannot_prove_physical_cropping(radius):
    points = hand()
    points[20, 0] = 2
    domain = {'valid_radius_px': radius, 'max_solid_angle_rad': 1.0,
              'source': 'synthetic-calibration-domain-control'}
    result = classify_points(points, calibration('fisheye624'), domain=domain)
    # Even a finite extrapolated pixel outside the valid circle is not verified projection evidence.
    assert result['label'] == 'unknown'
    assert result['reason'] == 'projection_outside_calibrated_domain'
    assert result['metrics']['outside_model_count'] == 1
    assert len(result['pixels']) == 21 and np.isfinite(result['pixels']).all()
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('domain', [
    {'valid_radius_px': 100},
    {'valid_radius_px': -1, 'source': 'invalid-control'},
    {'max_solid_angle_rad': 4, 'source': 'invalid-control'},
])
def test_invalid_or_unsourced_camera_domain_rejected(domain):
    with pytest.raises(ValueError):
        classify_points(hand(), calibration('fisheye624'), domain=domain)


@pytest.mark.parametrize('domain', [
    {'valid_radius_px': 300, 'max_solid_angle_rad': 2.4, 'source': '   '},
    {'valid_radius_px': True, 'source': 'control'},
    {'valid_radius_px': '300', 'source': 'control'},
    {'valid_radius_px': float('nan'), 'source': 'control'},
    {'max_solid_angle_rad': float('inf'), 'source': 'control'},
    {'valid_radius_typo': 300, 'source': 'control'},
    {'valid_center_px': [1], 'source': 'control'},
    {'valid_center_px': [1, float('nan')], 'source': 'control'},
    {'valid_center_px': ['1', 2], 'source': 'control'},
    {'source': 123},
    'not-an-object',
])
def test_invalid_domain_configuration_fails_even_before_any_hand_is_evaluated(domain):
    from wmdata_checks.hand.hand_out_of_frame.cpu import parameters
    with pytest.raises(ValueError):
        parameters({'visibility': {'camera_domains': {'rgb-0': domain}}})


@pytest.mark.parametrize('timeout', [False, 0, -1, float('nan'), '600'])
def test_invalid_video_validation_timeout_rejected(timeout):
    from wmdata_checks.hand.hand_out_of_frame.cpu import parameters
    with pytest.raises(ValueError):
        parameters({'ffprobe_timeout_seconds': timeout})


def test_nearest_is_bounded_tie_earlier_and_does_not_skip_invalid():
    rows = [{'timestamp_ns': 0, 'status': 'valid'},
            {'timestamp_ns': 10, 'status': 'fail'},
            {'timestamp_ns': 20, 'status': 'valid'}]
    assert nearest_row([], 0, 20) is None
    assert nearest_row(rows, 40, 19) is None
    assert nearest_row(rows, 40, 20) is rows[-1]
    assert nearest_row(rows, 5, 20) is rows[0]
    assert nearest_row(rows, 11, 20) is rows[1]


def rewrite_columns(source, fixture, relative_path, file_id, **columns):
    path = source / relative_path
    table = pq.read_table(path)
    for name, values in columns.items():
        dtype = table.schema.field(name).type
        # Variable lists permit legal null fail observations with older Arrow.
        if name == 'positions_ref':
            dtype = pa.list_(pa.list_(pa.float32()))
        elif name == 'pose9':
            dtype = pa.list_(pa.float32())
        table = table.set_column(table.schema.get_field_index(name), name,
                                 pa.array(values, type=dtype))
    pq.write_table(table, path)
    fixture._refresh_file_metadata(source, file_id, path)


def stream_update(source, stream_id, **values):
    path = source / 'meta/streams.parquet'
    table = pq.read_table(path)
    rows = table.to_pylist()
    next(row for row in rows if row['stream_id'] == stream_id).update(values)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)


def prepare_inside(source, fixture):
    rewrite_columns(source, fixture, 'data/hand/landmarks.parquet', 3,
                    positions_ref=[hand().tolist()] * 4)


def evaluate(source, config=None):
    from wmdata_checks.hand.hand_out_of_frame.cpu import evaluate as implementation_evaluate
    return implementation_evaluate(PackageReader(source), config or {})


def labels(source, config=None, field=LEFT):
    results, _ = evaluate(source, config)
    return [row[field] for row in results[0].rows]


def test_real_rgb_target_native_timeline_side_separation_and_support(quality_source):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    results, diagnostics = evaluate(source)
    assert len(results) == 1
    result = results[0]
    assert result.target['stream_id'] == 'rgb-0'
    assert [row['timestamp_ns'] for row in result.rows] == TIMES
    assert [row[LEFT] for row in result.rows] == ['false'] * 4
    assert [row[RIGHT] for row in result.rows] == ['unknown'] * 4
    assert set(result.support_ids) == {'hand-0', 'pose-0', 'calibration-0'}
    json.dumps(diagnostics, allow_nan=False)


def test_real_inside_outside_boundary_and_legal_hand_fail(quality_source):
    source, fixture = quality_source
    points = [hand() for _ in TIMES]
    points[1][20, 0] = -1.0
    points[2][20, 0] = -0.8  # Pixel -0.5 in the 32x24 fixture.
    rewrite_columns(source, fixture, 'data/hand/landmarks.parquet', 3,
                    positions_ref=[points[0].tolist(), points[1].tolist(), points[2].tolist(), None],
                    status=['valid', 'valid', 'valid', 'fail'],
                    fail_reason=[None, None, None, 'not-observed'])
    assert labels(source) == ['false', 'true', 'unknown', 'unknown']


@pytest.mark.parametrize('delta,expected', [(20_000_000, 'false'), (20_000_001, 'unknown')])
def test_hand_matching_default_twenty_ms_is_bounded_and_rgb_times_unchanged(quality_source, delta, expected):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    rewrite_columns(source, fixture, 'data/hand/landmarks.parquet', 3,
                    timestamp_ns=[t + delta for t in TIMES])
    results, _ = evaluate(source)
    assert [row[LEFT] for row in results[0].rows] == [expected] * 4
    assert [row['timestamp_ns'] for row in results[0].rows] == TIMES
    assert labels(source, {'visibility': {'max_time_delta_ns': 0}}) == ['unknown'] * 4


@pytest.mark.parametrize('which', ['hand', 'pose'])
def test_closest_invalid_is_not_replaced_by_a_more_distant_valid_sample(quality_source, which):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    if which == 'hand':
        rewrite_columns(source, fixture, 'data/hand/landmarks.parquet', 3,
                        timestamp_ns=[0, 240_000_000, 250_000_000, 750_000_000],
                        positions_ref=[hand().tolist(), hand().tolist(), None, hand().tolist()],
                        status=['valid', 'valid', 'fail', 'valid'],
                        fail_reason=[None, None, 'not-observed', None])
    else:
        identity = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        rewrite_columns(source, fixture, 'data/camera_pose/pose.parquet', 2,
                        timestamp_ns=[0, 240_000_000, 250_000_000, 750_000_000],
                        pose9=[identity, identity, None, identity],
                        status=['valid', 'valid', 'fail', 'valid'],
                        fail_reason=[None, None, 'tracking-lost', None])
    assert labels(source)[1] == 'unknown'


def test_reference_to_camera_translation_is_used(quality_source):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    rewrite_columns(source, fixture, 'data/camera_pose/pose.parquet', 2,
                    pose9=[[2, 0, 0, 1, 0, 0, 0, 1, 0]] * 4)
    assert labels(source) == ['true'] * 4


@pytest.mark.parametrize('stream_id,changes', [
    ('pose-0', {'camera_frame_id': 'another-camera'}),
    ('calibration-0', {'camera_frame_id': 'another-camera'}),
    ('calibration-0', {'pixel_domain_id': 'another-pixel-domain'}),
    ('hand-0', {'trajectory_index': 1}),
])
def test_ineligible_camera_pixel_or_trajectory_support_gives_unknown(quality_source, stream_id, changes):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    stream_update(source, stream_id, **changes)
    assert labels(source) == ['unknown'] * 4


@pytest.mark.parametrize('binding', [
    {'left': 'missing-hand'}, {'right': 'hand-0'}, {'pose': 'hand-0'},
    {'calibration': 'pose-0'},
])
def test_wrong_explicit_binding_is_rejected(quality_source, binding):
    source, _ = quality_source
    with pytest.raises(ValueError):
        evaluate(source, {'visibility': {'bindings': {'rgb-0': binding}}})


def test_explicit_other_camera_pose_rejected(quality_source):
    source, _ = quality_source
    stream_update(source, 'pose-0', camera_frame_id='another-camera')
    with pytest.raises(ValueError):
        evaluate(source, {'visibility': {'bindings': {'rgb-0': {'pose': 'pose-0'}}}})


def test_ambiguous_hand_requires_binding_and_then_only_selected_source_is_referenced(quality_source):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    outside = hand()
    outside[:, 0] += 2
    fixture._add_registered_hand_stream(source, 'hand/landmarks21@v1', 'hand_landmarks',
                                       {'positions_ref': ([outside.tolist()] * 4, (21, 3))})
    stream_update(source, 'hand-extra', side='left')
    rewrite_columns(source, fixture, 'data/hand/extra.parquet', 4, timestamp_ns=TIMES)
    assert labels(source) == ['unknown'] * 4
    config = {'visibility': {'bindings': {'rgb-0': {'left': 'hand-extra'}}}}
    results, _ = evaluate(source, config)
    assert [row[LEFT] for row in results[0].rows] == ['true'] * 4
    assert 'hand-extra' in results[0].support_ids and 'hand-0' not in results[0].support_ids


def test_joint25_is_supported_without_treating_single_wrist_as_full_hand(quality_source):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    joints = [list(point) + [1, 0, 0, 0, 1, 0] for point in hand(25)]
    fixture._add_registered_hand_stream(source, 'hand/joint_poses25@v1', 'hand_joint_poses',
                                       {'joint_pose_ref': ([joints] * 4, (25, 9))})
    rewrite_columns(source, fixture, 'data/hand/extra.parquet', 4, timestamp_ns=TIMES)
    assert labels(source, field=RIGHT) == ['false'] * 4
    stream_update(source, 'hand-extra', schema_id='hand/wrist_pose@v1')
    assert labels(source, field=RIGHT) == ['unknown'] * 4


def test_each_rgb_camera_has_its_own_target_and_support_resolution(quality_source):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    path = source / 'meta/streams.parquet'
    table = pq.read_table(path)
    streams = table.to_pylist()
    rgb = copy.deepcopy(next(s for s in streams if s['stream_id'] == 'rgb-0'))
    rgb.update(stream_id='rgb-1', camera_frame_id='camera-1', pixel_domain_id='pixels-1')
    pq.write_table(pa.Table.from_pylist([*streams, rgb], schema=table.schema), path)
    path = source / 'meta/extents.parquet'
    table = pq.read_table(path)
    extents = table.to_pylist()
    extra = copy.deepcopy(next(e for e in extents if e['stream_id'] == 'rgb-0'))
    extra['stream_id'] = 'rgb-1'
    pq.write_table(pa.Table.from_pylist([*extents, extra], schema=table.schema), path)
    results, _ = evaluate(source)
    by_target = {result.target['stream_id']: result for result in results}
    assert set(by_target) == {'rgb-0', 'rgb-1'}
    assert [row[LEFT] for row in by_target['rgb-0'].rows] == ['false'] * 4
    assert [row[LEFT] for row in by_target['rgb-1'].rows] == ['unknown'] * 4
    assert 'pose-0' not in by_target['rgb-1'].support_ids
    assert 'calibration-0' not in by_target['rgb-1'].support_ids












@pytest.mark.parametrize('conflicting', [False, True])
def test_duplicate_calibration_event_is_accepted_only_when_identical(quality_source, conflicting):
    source, fixture = quality_source
    prepare_inside(source, fixture)
    path = source / 'data/camera_calibration/pinhole.parquet'
    table = pq.read_table(path)
    first = table.to_pylist()[0]
    second = copy.deepcopy(first)
    if conflicting:
        second['fx'] += 1
    pq.write_table(pa.Table.from_pylist([first, second], schema=table.schema), path)
    fixture._refresh_file_metadata(source, 5, path)
    stream_update(source, 'calibration-0', sample_count=2)
    path = source / 'meta/extents.parquet'
    table = pq.read_table(path)
    extents = table.to_pylist()
    next(e for e in extents if e['stream_id'] == 'calibration-0')['logical_sample_count'] = 2
    pq.write_table(pa.Table.from_pylist(extents, schema=table.schema), path)
    before = fixture._tree_digest(source)
    if conflicting:
        with pytest.raises(ValueError):
            evaluate(source)
    else:
        assert labels(source) == ['false'] * 4
    assert fixture._tree_digest(source) == before




