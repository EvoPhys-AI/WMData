import copy
import json
import numpy as np
import pytest

from hand_fixtures import profile, policy
from wmdata_qc_review.common import WRIST_SCHEMA
from wmdata_checks.hand.hand_unavailable.cpu import validity_results
from wmdata_checks.hand._shared.profile import prepare_profile
from quality_test_support import evaluate_checks, CATEGORIES

SCHEMA = {"fields": [{"name": "positions_ref", "logical_type": "float32[21,3]", "null_when_status": "fail"}]}
WRIST_FIELDS = {"fields": [{"name": "wrist_pose9", "logical_type": "float32[9]", "null_when_status": "fail"}]}


def raw(status='valid', value=None, time=0):
    return {'timestamp_ns': time, 'status': status, 'fail_reason': None if status == 'valid' else 'source_invalid',
            'positions_ref': np.zeros((21, 3)).tolist() if value is None and status == 'valid' else value}


@pytest.mark.parametrize('value', [[[0, 0, 0]], [[float('nan')]*3]*21, [[float('inf')]*3]*21, [['0']*3]*21])
def test_malformed_payload_is_unavailable_and_geometry_unknown(value):
    p, checks = prepare_profile(profile()['stream'], [raw(value=value)], SCHEMA)
    assert checks[0]['label'] == 'true'
    assert checks[0]['metrics']['checks']['invalid_numeric_payload'] is True
    rr = evaluate_checks([p], checks, policy())
    assert {r['category'] for r in rr} == set(CATEGORIES)
    assert all(r['label'] == 'unknown' for r in rr if r['category'] != 'data_validity')
    json.dumps(rr, allow_nan=False)


def test_legal_missing_and_status_conflicts_are_separate():
    stream = profile()['stream']
    missing = validity_results(stream, [raw('fail')], SCHEMA)[0]
    assert missing['label'] == 'true' and missing['reason_code'] == 'observation_unavailable'
    assert missing['metrics']['format_valid'] and not missing['metrics']['available']
    assert missing['metrics']['source_fail_reason'] == 'source_invalid'
    assert missing['metrics']['checks']['source_unavailable']
    assert not missing['metrics']['checks']['status_payload_conflict']
    for row in [raw('fail', [[0]*3]*21), raw('other'), {'timestamp_ns': 0, 'status': 'valid', 'positions_ref': None}]:
        check = validity_results(stream, [row], SCHEMA)[0]
        assert check['label'] == 'true' and check['metrics']['checks']['status_payload_conflict']
    assert missing['thresholds'] == {}


def test_zero_coordinates_do_not_mean_missing_and_rotation_is_not_a_new_predicate():
    assert validity_results(profile()['stream'], [raw()], SCHEMA)[0]['label'] == 'false'
    row = {'timestamp_ns': 0, 'status': 'valid', 'wrist_pose9': [0]*9}
    p, checks = prepare_profile(profile(schema=WRIST_SCHEMA)['stream'], [row], WRIST_FIELDS)
    assert checks[0]['label'] == 'false'  # Shape/finite checks only; Core handles rotation validity.
    assert p['geometry'][0].points_ref is None


def test_bounded_missing_run_is_one_event_and_no_duplicate_frame_hits():
    rows = [raw(time=0), raw('fail', time=20_000_000), raw('fail', time=40_000_000), raw(time=60_000_000)]
    before = copy.deepcopy(rows)
    p, checks = prepare_profile(profile()['stream'], rows, SCHEMA)
    assert rows == before
    assert [r['label'] for r in checks] == ['false', 'true', 'true', 'false']
    assert [r['metrics']['checks']['bounded_missing_run'] for r in checks] == [False, True, True, False]
    event, = p['missing_events']
    assert event['missing_observation_count'] == 2
    assert event['start_timestamp_ns'] == 20_000_000 and event['end_timestamp_ns'] == 40_000_000
    assert event['previous_valid_timestamp_ns'] == 0 and event['next_valid_timestamp_ns'] == 60_000_000
    assert event['first_missing_to_recovery_ns'] == 40_000_000 and event['cause'] == 'undetermined'
    out = evaluate_checks([p], checks, policy())
    assert len([r for r in out if r['category'] == 'data_validity']) == 4
    assert sum(r['label'] == 'true' for r in out if r['category'] == 'data_validity') == 2


def test_missing_run_has_no_duration_threshold_and_no_invented_rows():
    rows = [raw(time=0), raw('fail', time=1_000_000_000), raw(time=600_000_000_000)]
    p, checks = prepare_profile(profile()['stream'], rows, SCHEMA)
    assert len(p['missing_events']) == 1 and len(checks) == 3
    p, checks = prepare_profile(profile()['stream'], [rows[0], rows[-1]], SCHEMA)
    assert not p['missing_events'] and len(checks) == 2  # No synthetic fail between valid rows.


@pytest.mark.parametrize('case', ['leading', 'trailing', 'segment', 'explicit_reset', 'invalid_endpoint'])
def test_only_bracketed_missing_runs_with_available_endpoints(case):
    rows = [raw(time=0), raw('fail', time=20_000_000), raw(time=40_000_000)]
    starts = []
    if case == 'leading': rows = rows[1:]
    if case == 'trailing': rows = rows[:-1]
    if case == 'segment': rows[-1]['segment_id'] = 'new'
    if case == 'explicit_reset': starts = [40_000_000]
    if case == 'invalid_endpoint': rows[-1]['positions_ref'][0][0] = float('nan')
    p, _ = prepare_profile(profile()['stream'], rows, SCHEMA, segment_starts=starts)
    assert p['missing_events'] == []


def test_unsorted_and_duplicate_times_are_rejected_without_reordering():
    for rows in [[raw(), raw()], [raw(time=1), raw(time=0)]]:
        with pytest.raises(ValueError, match='timestamps'):
            prepare_profile(profile()['stream'], rows, SCHEMA)
