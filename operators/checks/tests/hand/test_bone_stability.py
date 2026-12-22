import copy
import numpy as np
import pytest

from hand_fixtures import profile, policy
from wmdata_qc_review.common import WRIST_SCHEMA, JOINT_POSES_SCHEMA, HandGeometrySample
from wmdata_checks.hand.hand_bone.cpu import bone_results


def bones(p, config=None):
    return bone_results(p, config or policy())


def test_complete_bone_jump_localizes_changed_pair():
    p = profile()
    p['geometry'][2].points_ref[4, 0] += .08
    out = bones(p)
    assert [r['label'] for r in out] == ['unknown', 'false', 'true']
    assert any(b['joint_indices'] == [3, 4] and b['label'] == 'true' for b in out[-1]['metrics']['bones'])
    assert out[-1]['start_timestamp_ns'] == 20_000_000
    assert out[-1]['end_timestamp_ns'] == 40_000_000
    assert 'context_median_lengths_m' not in out[-1]['metrics']
    assert 'context_timestamp_ns' not in out[-1]['metrics']


def test_fast_rigid_translation_and_rotation_preserve_lengths_and_inputs():
    p = profile()
    p['geometry'][1].points_ref[:] = p['geometry'][1].points_ref @ np.diag([-1., 1., -1.]) + [1, 0, 0]
    before = copy.deepcopy(p)
    assert all(r['label'] == 'false' for r in bones(p)[1:])
    np.testing.assert_array_equal(before['geometry'][1].points_ref, p['geometry'][1].points_ref)


@pytest.mark.parametrize('boundary', ['gap', 'invalid', 'segment', 'explicit_segment'])
def test_bones_never_bridge_boundaries(boundary):
    p = profile(times=(0, 20_000_000, 500_000_000) if boundary == 'gap' else (0, 20_000_000, 40_000_000))
    config = policy()
    if boundary == 'invalid':
        p['geometry'] = (p['geometry'][0], HandGeometrySample(20_000_000, 'fail', None, None, None), p['geometry'][2])
    if boundary == 'segment':
        p['rows'][2]['segment_id'] = 'new'
    if boundary == 'explicit_segment':
        config['hand']['stream_overrides'] = {'landmarks': {'segment_start_timestamps_ns': [40_000_000]}}
    p['geometry'][2].points_ref[4, 0] += 1
    assert bones(p, config)[2]['label'] == 'unknown'


@pytest.mark.parametrize('problem', ['nan', 'incomplete', 'collapsed'])
def test_incomplete_or_degenerate_skeleton_is_not_a_bone_hit(problem):
    p = profile()
    p['geometry'][1].points_ref[4, 0] += 1
    if problem == 'nan':
        p['geometry'][1].points_ref[8] = np.nan
    elif problem == 'incomplete':
        p['geometry'] = (p['geometry'][0], HandGeometrySample(20_000_000, 'valid', np.zeros((20, 3)), None, None), p['geometry'][2])
    else:
        p['geometry'][1].points_ref[1] = p['geometry'][1].points_ref[0]
    assert bones(p)[1]['label'] == 'unknown'


def test_bone_requires_both_absolute_and_relative_change():
    p = profile()
    p['geometry'][1].points_ref[4, 2] -= .008  # 40%, but only 8 mm.
    assert bones(p)[1]['label'] == 'false'
    for sample in p['geometry']:
        sample.points_ref[:] *= 10
    assert bones(p)[1]['label'] == 'true'
    config = policy()
    config['hand']['bone_length_jump_relative'] = .5
    assert bones(p, config)[1]['label'] == 'false'


@pytest.mark.parametrize('schema', [JOINT_POSES_SCHEMA, WRIST_SCHEMA])
def test_bone_does_not_assume_other_schema_topology(schema):
    assert all(r['reason_code'] == 'requires_landmarks21' for r in bones(profile(schema=schema)))


def test_duplicate_timestamps_rejected():
    with pytest.raises(ValueError, match='timestamps'):
        bones(profile(times=(0, 0)))
