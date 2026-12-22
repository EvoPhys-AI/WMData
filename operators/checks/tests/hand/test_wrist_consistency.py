import pytest

from hand_fixtures import profile, policy
from wmdata_qc_review.common import WRIST_SCHEMA
from wmdata_checks.hand.wrist_consistency.cpu import wrist_pair_results, wrist_consistency_results


def test_exact_time_position_only_and_unmatched_times_unknown():
    a = profile(times=(0, 20_000_000))
    b = profile('wrist', WRIST_SCHEMA, times=(0, 30_000_000))
    assert [r['label'] for r in wrist_pair_results(a, b, policy())] == ['false', 'unknown', 'unknown']
    b['rows'][0]['wrist_pose9'][0] = .2
    out = wrist_pair_results(a, b, policy())
    assert out[0]['label'] == 'true'
    assert out[0]['metrics']['distance_m'] == pytest.approx(.2)


def test_rotation_and_nonwrist_finger_values_do_not_change_position_comparison():
    a, b = profile(), profile('wrist', WRIST_SCHEMA)
    b['rows'][0]['wrist_pose9'][3:] = [0] * 6  # Invalid orientation, finite translation.
    b['rows'][1]['wrist_pose9'][3:] = [float('nan')] * 6
    a['rows'][1]['positions_ref'][8] = [float('nan')] * 3
    assert [r['label'] for r in wrist_pair_results(a, b, policy())] == ['false'] * 3


def test_position_tolerance_boundary_and_invalid_position():
    a, b = profile(), profile('wrist', WRIST_SCHEMA)
    b['rows'][0]['wrist_pose9'][0] = .02
    b['rows'][1]['wrist_pose9'][0] = .02001
    b['rows'][2]['wrist_pose9'][0] = float('nan')
    assert [r['label'] for r in wrist_pair_results(a, b, policy())] == ['false', 'true', 'unknown']


def test_same_canonical_time_can_have_different_timestamp_provenance():
    a, b = profile(), profile('wrist', WRIST_SCHEMA)
    b['stream']['timestamp_origin'] = 'container_pts'
    assert all(r['label'] == 'false' for r in wrist_pair_results(a, b, policy()))


def test_two_landmark_sources_stay_unpaired_and_retired_configuration_rejected():
    a, b = profile('a', provenance='one'), profile('b', provenance='two')
    assert all(r['label'] == 'unknown' for r in wrist_consistency_results([a, b], policy()))
    config = policy()
    config['hand']['cross_source_landmark_pairs'] = [{'first_stream_id': 'a', 'second_stream_id': 'b'}]
    with pytest.raises(ValueError, match='no longer supported'):
        wrist_consistency_results([a, b], config)


def test_fourth_check_is_only_exact_time_position_comparison():
    a, b = profile(), profile('wrist', WRIST_SCHEMA)
    b['rows'][1]['wrist_pose9'][0] = .1
    b['rows'][2]['wrist_pose9'][3:] = [1, 0, 0, 0, -1, 0]
    config = policy()
    config['hand']['enable_wrist_consistency'] = True
    rr = wrist_consistency_results([a, b], config)
    assert [r['label'] for r in rr] == ['false', 'true', 'false']
    assert all(r['metrics']['comparison_kind'] == 'wrist_position_landmark0' for r in rr)
    assert all('checks' not in r['metrics'] and 'cosine' not in r['metrics'] for r in rr)


@pytest.mark.parametrize('missing', ['one_side', 'both_sides', 'time_mismatch'])
def test_missing_or_unsynchronized_pairs_are_unknown_not_inconsistent(missing):
    a, b = profile(), profile('wrist', WRIST_SCHEMA)
    if missing == 'time_mismatch':
        for row in b['rows']: row['timestamp_ns'] += 1
    else:
        for row in b['rows']: row.update(status='fail', wrist_pose9=None)
        if missing == 'both_sides':
            for row in a['rows']: row.update(status='fail', positions_ref=None)
    config = policy()
    config['hand']['enable_wrist_consistency'] = True
    rr = wrist_consistency_results([a, b], config)
    assert all(r['label'] == 'unknown' for r in rr)
    assert all(r['reason_code'] == ('no_exact_timestamp_match' if missing == 'time_mismatch'
                                   else 'position_unavailable') for r in rr)
