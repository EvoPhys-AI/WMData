import copy
from types import SimpleNamespace

import pytest

from hand_fixtures import policy, profile
from wmdata_qc_review.common import WRIST_SCHEMA
from wmdata_checks.hand._shared import parameters as implementation
from wmdata_checks.hand.hand_motion.cpu import motion_results
from wmdata_checks.hand.wrist_consistency.pairing import select_pairs
from wmdata_checks.hand._shared.sources import motion_source
from wmdata_checks.hand.wrist_consistency.cpu import wrist_consistency_results


FG_METHOD = 'hand/fast-garland@v1'
NATIVE_METHOD = 'evophys/spatial-openxr-landmarks21@v1'


def step(distance=.035, *, source='fastgarland', name='never-seen-stream-id', times=None, index=12):
    times = times if times is not None else [i * 20_000_000 for i in range(25)]
    result = profile(name=name, times=times)
    result['provenance'] = {
        'provenance_id': result['stream']['provenance_id'],
        'origin': 'derived' if source == 'fastgarland' else 'exact_conversion',
        'method_id': FG_METHOD if source == 'fastgarland' else NATIVE_METHOD,
    }
    for sample, row in zip(result['geometry'][index:], result['rows'][index:]):
        sample.points_ref[:, 0] += distance
        row['positions_ref'] = sample.points_ref.tolist()
    return result


@pytest.mark.parametrize('method', [FG_METHOD, 'evophys/fastgarland_wilor_temporal_landmarks21@v1'])
def test_new_stream_id_uses_actual_provenance_and_same_id_can_have_another_source(method):
    derived = step()
    derived['provenance']['method_id'] = method
    native = step(source='native', name=derived['stream']['stream_id'])
    foreground = motion_results(derived, policy())[12]
    baseline = motion_results(native, policy())[12]
    assert foreground['label'] == 'true'
    assert baseline['label'] == 'false'
    assert foreground['thresholds']['motion_speed_warning_mps'] == 1.5
    assert baseline['thresholds']['motion_speed_warning_mps'] == 2.0
    assert foreground['metrics']['motion_source']['basis'] == 'audited_method_and_origin'
    assert foreground['metrics']['motion_source']['method_id'] == method


@pytest.mark.parametrize('method', [
    'evophys/openxr-landmarks21@v1',
    NATIVE_METHOD,
])
@pytest.mark.parametrize('distance,expected', [(.035, 'false'), (.1, 'true')])
def test_openxr_native_methods_run_motion_check_with_native_threshold(method, distance, expected):
    hand = step(distance, source='native')
    hand['provenance']['method_id'] = method
    result = motion_results(hand, policy())[12]
    assert result['label'] == expected
    assert result['thresholds']['motion_speed_warning_mps'] == 2.0
    assert result['metrics']['motion_source']['source_class'] == 'native'
    assert result['metrics']['motion_source']['basis'] == 'audited_method_and_origin'


@pytest.mark.parametrize('metadata,basis', [
    (None, 'missing_provenance'),
    ({'origin': 'exact_conversion', 'method_id': 'new/unknown@v1'}, 'unrecognized_provenance_method'),
    ({'origin': 'native', 'method_id': FG_METHOD}, 'conflicting_method_origin'),
    ({'origin': 'derived', 'method_id': 'not/actually-fastgarland@v1'}, 'unrecognized_provenance_method'),
    ({'origin': 'fitted', 'method_id': 'evophys/openxr-landmarks21@v1'}, 'conflicting_method_origin'),
    ({'origin': 'exact_conversion', 'method_id': 'evophys/openxr-landmarks21@v2'}, 'unrecognized_provenance_method'),
])
def test_missing_unknown_and_conflicting_sources_never_fall_back_to_native(metadata, basis):
    hand = step()
    hand['provenance'] = metadata
    results = motion_results(hand, policy())
    assert all(row['label'] == 'unknown' for row in results)
    assert results[12]['reason_code'] == 'unknown_motion_source'
    assert results[12]['metrics']['motion_source']['basis'] == basis
    assert results[12]['thresholds']['motion_speed_warning_mps'] is None


def test_explicit_method_mapping_and_missing_provenance_override_are_auditable():
    hand = step()
    hand['provenance']['method_id'] = 'reviewed/new-producer@v3'
    config = implementation.parameters({'hand': {'motion_source_methods': {'reviewed/new-producer@v3': 'fastgarland'}}})
    assert motion_results(hand, config)[12]['metrics']['motion_source']['basis'] == 'explicit_provenance_method'
    hand['provenance'] = None
    config = implementation.parameters({'hand': {'stream_overrides': {
        hand['stream']['stream_id']: {'motion_source_class': 'native', 'motion_speed_warning_mps': 1.6}}}})
    row = motion_results(hand, config)[12]
    assert row['label'] == 'true'
    assert row['metrics']['motion_source']['basis'] == 'explicit_stream_source_class'
    assert row['metrics']['speed_gate_basis'] == 'explicit_stream_speed'
    assert row['thresholds']['motion_speed_warning_mps'] == 1.6


@pytest.mark.parametrize('source,edge_distance', [('native', .04), ('fastgarland', .03)])
def test_source_speed_threshold_is_strict(source, edge_distance):
    at = motion_results(step(edge_distance, source=source), policy())[12]
    above = motion_results(step(edge_distance + .00001, source=source), policy())[12]
    assert at['label'] == 'false'
    assert above['label'] == 'true'


def test_displacement_threshold_is_strict_and_reported_mad_limit_is_exact():
    times = [i * 5_000_000 for i in range(25)]
    assert motion_results(step(.02, times=times), policy())[12]['label'] == 'false'
    hit = motion_results(step(.02001, times=times), policy())[12]
    assert hit['label'] == 'true'
    metrics = hit['metrics']
    assert metrics['baseline_upper_speed_mps'] == pytest.approx(
        metrics['baseline_median_speed_mps'] + 6 * 1.4826 * metrics['baseline_mad_speed_mps'])


def test_four_reference_edges_are_required_and_gap_boundary_is_inclusive():
    for count, expected in ((7, 'unknown'), (8, 'true')):
        hand = step(.1, times=[i * 20_000_000 for i in range(count)], index=3)
        hit = motion_results(hand, policy())[3]
        assert hit['label'] == expected
        assert hit['metrics']['baseline_edge_count'] == count - 4
    for extra_ns, expected in ((0, 'true'), (1, 'unknown')):
        times = [i * 20_000_000 + (80_000_000 + extra_ns if i >= 12 else 0) for i in range(25)]
        hit = motion_results(step(.3, times=times), policy())[12]
        assert hit['label'] == expected
        if extra_ns:
            assert hit['reason_code'] == 'continuity_boundary'


def test_check_four_default_is_disabled_and_one_explicit_pair_does_not_enable_another():
    profiles = [profile(), profile('wrist', WRIST_SCHEMA),
                profile('other', provenance='other'), profile('other-wrist', WRIST_SCHEMA, provenance='other')]
    before = copy.deepcopy(profiles)
    rows = wrist_consistency_results(profiles, policy())
    assert all(row['label'] == 'unknown' and row['reason_code'] == 'operator_disabled' for row in rows)
    assert select_pairs(profiles, policy()) == ([], profiles)
    config = implementation.parameters({'hand': {'wrist_landmark_pairs': [
        {'landmark_stream_id': 'landmarks', 'wrist_stream_id': 'wrist'}]}})
    pairs, unpaired = select_pairs(profiles, config)
    assert len(pairs) == 1 and len(unpaired) == 2
    assert [p['stream'] for p in profiles] == [p['stream'] for p in before]
    results = wrist_consistency_results(profiles, config)
    assert sum(row['label'] == 'false' for row in results) == 3
    config['hand']['enable_wrist_consistency'] = True
    assert len(select_pairs(profiles, config)[0]) == 2




@pytest.mark.parametrize('hand', [
    {'enable_wrist_consistency': 1},
    {'motion_fastgarland_speed_warning_mps': 0},
    {'motion_fastgarland_speed_warning_mps': float('nan')},
    {'motion_source_methods': []},
    {'motion_source_methods': {'new/method@v1': 'invalid_class'}},
    {'motion_source_methods': {' new/method@v1': 'native'}},
    {'stream_overrides': {'x': {'motion_source_class': True}}},
    {'stream_overrides': {'x': {'enable_wrist_consistency': True}}},
])
def test_invalid_source_configuration_is_rejected(hand):
    with pytest.raises(ValueError):
        implementation.parameters({'hand': hand})
