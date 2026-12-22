"""Real-CUDA projection, matching and complete visibility-oracle comparisons."""
import copy
import os
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wmdata_checks.hand.hand_out_of_frame.geometry import classify_points, nearest_row
from wmdata_checks.hand.hand_out_of_frame.cpu import evaluate as cpu_evaluate
from wmdata_checks.hand.hand_out_of_frame.cuda import classify_batch, evaluate, match_timestamps
from wmdata_qc_review.common import (CALIBRATION_MODELS, CalibrationSample, PackageReader,
                                   pose9_to_matrix, transform_reference_to_camera)


pytestmark = pytest.mark.skipif(os.environ.get('WMDATA_RUN_CUDA') != '1',
    reason='set WMDATA_RUN_CUDA=1 on an idle NVIDIA GPU with the gpu extra')


ERRORS = {name: {'compared': 0, 'max_absolute': 0.0, 'max_relative_nonzero': 0.0}
          for name in ('pixels', 'diagnostics')}


@pytest.fixture(scope='module', autouse=True)
def record_cuda_errors(record_testsuite_property):
    yield
    import cupy as cp
    record_testsuite_property('visibility_cupy_version', cp.__version__)
    record_testsuite_property('visibility_cuda_runtime', cp.cuda.runtime.runtimeGetVersion())
    record_testsuite_property('visibility_cuda_driver', cp.cuda.runtime.driverGetVersion())
    for group, values in ERRORS.items():
        for key, value in values.items():
            record_testsuite_property(f'visibility_{group}_{key}', value)


def calibration(model='pinhole'):
    schema = f'camera_calibration/{model}@v1'
    values = dict.fromkeys(CALIBRATION_MODELS[schema][1], 0.0)
    values.update(fx=100.0, fy=100.0, cx=319.5, cy=239.5)
    if model == 'double_sphere':
        values.update(xi=.5, alpha=.6)
    return CalibrationSample(0, 'valid', 640, 480, schema, model, values)


def hand(count=21):
    return np.column_stack((np.linspace(-.15, .15, count),
                            np.linspace(-.04, .04, count), np.ones(count)))


def compare(actual, expected, path=''):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key in expected:
            compare(actual[key], expected[key], path + '/' + key)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, value in enumerate(expected):
            compare(actual[i], value, f'{path}/{i}')
    elif isinstance(expected, float):
        values = ERRORS['pixels' if '/pixels/' in path else 'diagnostics']
        error = abs(float(actual) - expected)
        values['compared'] += 1
        values['max_absolute'] = max(values['max_absolute'], error)
        if expected != 0:
            values['max_relative_nonzero'] = max(values['max_relative_nonzero'], error / abs(expected))
        assert actual == pytest.approx(expected, abs=1e-3 if '/pixels/' in path else 1e-6,
                                       rel=1e-5), path
    else:
        assert actual == expected, path


def oracle(points, calibrations, domains=None, poses=None, margin=.01):
    domains = [None] * len(points) if domains is None else domains
    actual = classify_batch(points, calibrations, margin, domains, poses=poses)
    for i, (value, cal, domain) in enumerate(zip(points, calibrations, domains)):
        camera = transform_reference_to_camera(value, pose9_to_matrix(poses[i])) if poses is not None else value
        compare(actual[i], classify_points(camera, cal, margin, domain))
    json.dumps(actual, allow_nan=False)
    return actual


def test_nearest_matching_ties_fail_samples_and_effective_calibration():
    rows = [{'timestamp_ns': 0, 'status': 'valid'},
            {'timestamp_ns': 10, 'status': 'fail'},
            {'timestamp_ns': 20, 'status': 'valid'}]
    targets = [0, 5, 11, 20, 39, 40, 41]
    expected = [next(i for i, value in enumerate(rows) if value is row) if row is not None else -1
                for row in [nearest_row(rows, t, 20) for t in targets]]
    np.testing.assert_array_equal(match_timestamps([0, 10, 20], targets, 20), expected)
    np.testing.assert_array_equal(match_timestamps([], targets, 20), [-1] * len(targets))
    np.testing.assert_array_equal(match_timestamps([0, 10, 20], targets, 0, active=True),
                                  np.searchsorted([0, 10, 20], targets, side='right') - 1)
    np.testing.assert_array_equal(match_timestamps([10], [9, 10], 0, active=True), [-1, 0])
    np.testing.assert_array_equal(match_timestamps([2**62], [2**62 - 1, 2**62 + 1], 1), [0, 0])


@pytest.mark.parametrize('model', list(('pinhole', 'opencv_radtan5', 'opencv_fisheye4',
                                        'fisheye624', 'double_sphere')))
def test_all_registered_models_random_finite_domain_and_negative_z(model):
    rng = np.random.default_rng(316)
    cal = calibration(model)
    values = dict(cal.parameters)
    for name in values:
        if name not in ('fx', 'fy', 'cx', 'cy', 'xi', 'alpha'):
            values[name] = float(rng.uniform(-.001, .001))
    cal = replace(cal, parameters=values)
    points = []
    for n in (21, 25):
        for _ in range(12):
            value = rng.uniform(-2, 2, (n, 3))
            value[:, 2] += .25
            points.append(value)
    domain = {'valid_radius_px': 300, 'max_solid_angle_rad': 2.4,
              'source': 'synthetic-calibration-domain-control'}
    oracle(points, [cal] * len(points), [domain] * len(points))


def test_pinhole_boundary_band_and_far_outside_exact_labels():
    points = [hand() for _ in range(12)]
    pixel_x = [-8, -5.3, -3, -.5, 2, 4.3, 5, 634.7, 637, 639.5, 642, 646]
    for value, x in zip(points, pixel_x):
        value[20, 0] = (x - 319.5) / 100
    oracle(points, [calibration()] * len(points))


@pytest.mark.parametrize('kind', ['nan', 'inf', 'wrong_shape', 'degenerate', 'singular', 'camera_plane'])
def test_unknown_geometry_and_singular_precedence(kind):
    value = hand()
    if kind == 'nan':
        value[1, 0] = np.nan
    elif kind == 'inf':
        value[1, 0] = np.inf
    elif kind == 'wrong_shape':
        value = value[:1]
    elif kind == 'degenerate':
        value[:] = value[0]
    elif kind == 'singular':
        value[1] = 0
    else:
        value[1, 2] = 0
    oracle([value], [calibration()])


def test_calibration_failure_missing_parameters_and_focal_lengths():
    cal = calibration()
    calibrations = [replace(cal, status='fail'), replace(cal, parameters={}),
                    replace(cal, parameters={**cal.parameters, 'fx': 0}),
                    replace(cal, parameters={**cal.parameters, 'fy': -1}),
                    replace(cal, parameters={**cal.parameters, 'cx': float('nan')})]
    oracle([hand()] * len(calibrations), calibrations)


def test_fisheye_verified_domain_unknown_and_circle_semantics():
    cal = calibration('fisheye624')
    outside = hand()
    outside[:, 0] += 2
    domains = [None, {'source': 'domain-without-radius'},
               {'valid_radius_px': 300, 'max_solid_angle_rad': 1,
                'source': 'synthetic-control'},
               {'valid_radius_px': 100, 'max_solid_angle_rad': 2.4,
                'source': 'synthetic-control'}]
    result = oracle([outside] * len(domains), [cal] * len(domains), domains)
    assert [row['label'] for row in result] == ['unknown', 'unknown', 'unknown', 'true']
    behind = hand()
    behind[:, 0] += 1
    behind[:, 2] = -.1
    oracle([behind], [cal], [{'valid_radius_px': 300, 'max_solid_angle_rad': 2.4,
                              'source': 'synthetic-control'}])


def test_pose9_orthogonalization_and_reference_to_camera():
    rng = np.random.default_rng(99)
    points, poses = [], []
    for count in (21, 25):
        for _ in range(15):
            points.append(hand(count) + rng.normal(0, .1, (count, 3)))
            poses.append(rng.normal(0, .3, 9))
    oracle(points, [calibration()] * len(points), poses=poses)


class Reader:
    """In-memory registered metadata fixture for evaluator control-flow parity."""
    def __init__(self):
        self.dataset = {'dataset_id': 'cuda-visibility-control'}
        self.data = {'rgb': [{'timestamp_ns': t} for t in (0, 10, 20, 30)],
                     'left': [{'timestamp_ns': t, 'status': 'valid', 'positions_ref': hand().tolist()}
                              for t in (0, 10, 20, 30)],
                     'right': [{'timestamp_ns': t, 'status': 'valid',
                                'joint_pose_ref': [list(point) + [1, 0, 0, 0, 1, 0] for point in hand(25)]}
                               for t in (0, 10, 20, 30)],
                     'pose': [{'timestamp_ns': t, 'status': 'valid', 'pose9': [0, 0, 0, 1, 0, 0, 0, 1, 0]}
                              for t in (0, 10, 20, 30)],
                     'cal': [{'timestamp_ns': 0, 'status': 'valid', 'image_width': 640,
                              'image_height': 480, **calibration().parameters}]}
        roles = [('rgb', 'rgb', 'rgb/frames@v1', None),
                 ('left', 'hand_landmarks', 'hand/landmarks21@v1', 'left'),
                 ('right', 'hand_joint_poses', 'hand/joint_poses25@v1', 'right'),
                 ('pose', 'camera_pose', 'camera_pose/pose9@v1', None),
                 ('cal', 'camera_calibration', 'camera_calibration/pinhole@v1', None)]
        self.streams = [dict(stream_id=sid, modality=modality, schema_id=schema, side=side,
                             trajectory_index=0, camera_frame_id='camera', pixel_domain_id='pixels',
                             sample_count=len(self.data[sid]), provenance_id='prov')
                        for sid, modality, schema, side in roles]
        self.extents = [{'stream_id': s['stream_id'], 'file_id': s['stream_id']} for s in self.streams]
        self.files_by_id = {s['stream_id']: {'content_type': s['modality']} for s in self.streams}
        self.provenance = [{'provenance_id': 'prov', 'origin': 'exact_conversion', 'method_id': 'control@v1'}]

    def component(self, key, content_type):
        return SimpleNamespace(to_pylist=lambda: self.data[key])

    def rgb_metadata(self, key):
        return self.data[key]

    def video_extents(self, key):
        return [{'file': {'video_width': 640, 'video_height': 480}}]


def compare_evaluate(reader, config):
    expected, expected_diagnostics = cpu_evaluate(reader, config)
    actual, diagnostics = evaluate(reader, config)
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.target == b.target
        assert a.rows == b.rows
        assert a.support_ids == b.support_ids
        assert a.external_refs == b.external_refs
    compare(diagnostics, expected_diagnostics)
    json.dumps(diagnostics, allow_nan=False)
    return actual, diagnostics


@pytest.mark.parametrize('kind', ['normal', 'closest_failed', 'pose_fail', 'pose_nan', 'pose_missing',
                                  'pose_degenerate', 'hand_nan', 'joint_rotation_nan', 'unsynchronized',
                                  'calibration_later', 'calibration_failed', 'size_mismatch',
                                  'ambiguous', 'explicit_binding', 'wrong_camera', 'duplicate_calibration'])
def test_complete_evaluate_control_flow_and_binding_parity(kind):
    reader, config = Reader(), {}
    if kind == 'closest_failed':
        reader.data['left'][1].update(status='fail', positions_ref=None)
    elif kind == 'pose_fail':
        reader.data['pose'][1].update(status='fail', pose9=None)
    elif kind == 'pose_nan':
        reader.data['pose'][1]['pose9'][0] = np.nan
    elif kind == 'pose_missing':
        del reader.data['pose'][1]['pose9']
    elif kind == 'pose_degenerate':
        reader.data['pose'][1]['pose9'][3:6] = [0, 0, 0]
    elif kind == 'hand_nan':
        reader.data['left'][1]['positions_ref'][1][0] = np.nan
    elif kind == 'joint_rotation_nan':
        reader.data['right'][1]['joint_pose_ref'][2][8] = np.nan
    elif kind == 'unsynchronized':
        config = {'visibility': {'max_time_delta_ns': 0}}
        for row in reader.data['left']:
            row['timestamp_ns'] += 1
    elif kind == 'calibration_later':
        reader.data['cal'][0]['timestamp_ns'] = 20
    elif kind == 'calibration_failed':
        reader.data['cal'][0]['status'] = 'fail'
    elif kind == 'size_mismatch':
        reader.data['cal'][0]['image_width'] = 639
    elif kind in ('ambiguous', 'explicit_binding'):
        extra = copy.deepcopy(reader.streams[1])
        extra['stream_id'] = 'left-extra'
        reader.streams.append(extra)
        reader.data['left-extra'] = copy.deepcopy(reader.data['left'])
        reader.extents.append({'stream_id': 'left-extra', 'file_id': 'left'})
        if kind == 'explicit_binding':
            config = {'visibility': {'bindings': {'rgb': {'left': 'left-extra'}}}}
    elif kind == 'wrong_camera':
        reader.streams[3]['camera_frame_id'] = 'other-camera'
    elif kind == 'duplicate_calibration':
        reader.data['cal'].append(copy.deepcopy(reader.data['cal'][0]))
        reader.streams[4]['sample_count'] = 2
    compare_evaluate(reader, config)


def test_conflicting_calibration_events_are_rejected():
    reader = Reader()
    reader.data['cal'].append({**reader.data['cal'][0], 'fx': 101})
    reader.streams[4]['sample_count'] = 2
    with pytest.raises(ValueError, match='conflicting calibration'):
        evaluate(reader, {})


def test_real_canonical_fixture_evaluate_parity(quality_source):
    source, _ = quality_source
    compare_evaluate(PackageReader(source), {})
