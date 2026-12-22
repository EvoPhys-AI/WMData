from copy import deepcopy
import itertools
import json

import numpy as np
import pytest

from wmtrain.policy import align_binding, classify_windows


SCOPE = {'dataset_id': 'fixture', 'dataset_version': 'v1', 'trajectory_index': 0,
         'rgb_stream_id': 'rgb-left', 'segment_id': 'segment-0', 'start_ns': 0, 'end_ns': 1000}


def binding(labels, times=None, alignment=None):
    return {'timestamps_ns': np.arange(len(labels), dtype=np.int64) if times is None else np.asarray(times, dtype=np.int64),
            'labels': np.asarray(labels),
            'alignment': {'method': 'exact'} if alignment is None else alignment}


def rule(name, expr=None, aggregation=None):
    return {'id': name, 'expression': {'equals': {'binding': name, 'value': 'true'}} if expr is None else expr,
            'aggregation': {'method': 'any'} if aggregation is None else aggregation}


def policy():
    names = ['black', 'blur', 'readable', 'pose']
    return {'version': 'fixture-policy-v1', 'bindings': {name: {} for name in names},
            'rules': [rule(name) for name in names], 'hard': ['black'], 'soft': ['blur'],
            'context_required': ['readable'], 'target_required': ['pose'], 'unknown_target': 'withhold'}


def classify(columns, supplied=None):
    p = policy() if supplied is None else supplied
    n = len(next(iter(columns.values())))
    windows = [{'id': str(index), 'start_ns': index, 'end_ns': index + 1} for index in range(n)]
    return classify_windows(np.arange(n, dtype=np.int64),
        {name: binding(labels) for name, labels in columns.items()}, windows, p, scope=SCOPE)


def test_classes_are_mutually_exclusive_hard_a_wins_and_unknown_is_not_c():
    columns = {'black': [1, 0, 0, 0, -1, 0, 0, 0],
               'blur': [1, 1, 0, 0, 1, 0, 0, -1],
               'readable': [1, 1, 1, 0, 1, -1, 1, 1],
               'pose': [1, 1, 1, 1, 1, 1, -1, 1]}
    report = classify(columns)
    assert [row['class'] for row in report['windows']] == ['A', 'B', 'C', 'A', None, None, None, None]
    assert report['indices'] == {'A': ['0', '3'], 'B': ['1'], 'C': ['2']}
    assert report['withheld_ids'] == ['4', '5', '6', '7']
    assert report['counts'] == {'A': 2, 'B': 1, 'C': 1, 'withheld': 4, 'total': 8}
    assert report['windows'][0]['reason_codes'] == ['hard:black']
    assert report['windows'][1]['context_eligible'] is True
    assert report['windows'][1]['target_eligible'] is False
    assert report['windows'][4]['evidence_status'] == 'review'
    json.dumps(report, allow_nan=False)


def test_unknown_can_only_enter_b_with_explicit_rule_and_proven_context():
    columns = {'black': [0, 0, -1, 0], 'blur': [0, -1, 1, 0],
               'readable': [1, 1, 1, -1], 'pose': [-1, 1, -1, -1]}
    p = policy()
    p['unknown_target'] = 'context_only'
    report = classify(columns, p)
    assert [row['class'] for row in report['windows']] == ['B', 'B', None, None]
    assert report['windows'][0]['reason_codes'] == ['target_unknown:pose']
    assert report['windows'][1]['reason_codes'] == ['soft_unknown:blur']


def test_known_required_target_failure_is_b_not_review_or_a():
    report = classify({'black': [0], 'blur': [-1], 'readable': [1], 'pose': [0]})
    assert report['windows'][0]['class'] == 'B'
    assert report['windows'][0]['reason_codes'] == ['target_failed:pose']


@pytest.mark.parametrize('left,right', list(itertools.product([-1, 0, 1], repeat=2)))
def test_ternary_all_any_not_equals_match_independent_truth_tables(left, right):
    a = {'equals': {'binding': 'a', 'value': 'true'}}
    b = {'equals': {'binding': 'b', 'value': 'true'}}
    p = {'version': 'truth-table', 'bindings': {'a': {}, 'b': {}},
         'rules': [rule('all', {'all': [a, b]}), rule('any', {'any': [a, b]}),
                   rule('not', {'not': a}), rule('unknown', {'equals': {'binding': 'a', 'value': 'unknown'}})],
         'hard': [], 'soft': [], 'context_required': [], 'target_required': [], 'unknown_target': 'withhold'}
    result = classify({'a': [left], 'b': [right]}, p)['windows'][0]['rules']
    names = {-1: 'unknown', 0: 'false', 1: 'true'}
    expected_all = 0 if 0 in (left, right) else -1 if -1 in (left, right) else 1
    expected_any = 1 if 1 in (left, right) else -1 if -1 in (left, right) else 0
    assert result == {'all': names[expected_all], 'any': names[expected_any],
                      'not': names[-1 if left == -1 else 1 - left],
                      'unknown': 'true' if left == -1 else 'false'}


def test_native_nearest_ties_unknown_rows_and_tolerance_remain_explicit():
    supplied = binding(['true', 'unknown', 'false'], [0, 10, 20],
                       {'method': 'nearest', 'tolerance_ns': 5})
    rgb = np.array([0, 5, 10, 15, 20, 26], dtype=np.int64)
    result = align_binding(supplied, rgb, start_ns=0, end_ns=30)
    np.testing.assert_array_equal(result, [1, 1, -1, -1, 0, -1])
    supplied['alignment'] = {'method': 'exact'}
    np.testing.assert_array_equal(align_binding(supplied, rgb, start_ns=0, end_ns=30), [1, -1, -1, -1, 0, -1])


def test_nearest_does_not_cross_continuous_segment_boundary():
    supplied = binding([1, 0, 1], [9, 15, 21], {'method': 'nearest', 'tolerance_ns': 100})
    np.testing.assert_array_equal(align_binding(supplied, np.array([10, 20]), start_ns=10, end_ns=21), [0, 0])
    empty = binding([1], [9], {'method': 'nearest', 'tolerance_ns': 100})
    np.testing.assert_array_equal(align_binding(empty, np.array([10]), start_ns=10, end_ns=21), [-1])


@pytest.mark.parametrize('method,threshold,expected', [
    ('any', None, ['true', 'unknown', 'false', 'unknown']),
    ('all', None, ['false', 'unknown', 'false', 'unknown']),
    ('fraction', .5, ['true', 'unknown', 'false', 'unknown']),
    ('fraction', .75, ['false', 'unknown', 'false', 'unknown']),
])
def test_window_aggregation_uses_rgb_frames_and_inclusive_fraction(method, threshold, expected):
    aggregation = {'method': method}
    if threshold is not None:
        aggregation['threshold'] = threshold
    p = {'version': 'aggregation', 'bindings': {'bad': {}},
         'rules': [rule('bad', aggregation=aggregation)], 'hard': ['bad'], 'soft': [],
         'context_required': [], 'target_required': [], 'unknown_target': 'withhold'}
    windows = [{'id': 'known-half', 'start_ns': 0, 'end_ns': 4},
               {'id': 'uncertain', 'start_ns': 4, 'end_ns': 6},
               {'id': 'false', 'start_ns': 6, 'end_ns': 8},
               {'id': 'empty', 'start_ns': 8, 'end_ns': 9}]
    supplied = binding([1, 1, 0, 0, -1, -1, 0, 0])
    report = classify_windows(np.arange(8), {'bad': supplied}, windows, p, scope=SCOPE)
    assert [r['rules']['bad'] for r in report['windows']] == expected
    assert report['windows'][3]['class'] is None
    assert report['windows'][3]['reason_codes'] == ['no_rgb_frames']


@pytest.mark.parametrize('threshold', [0, -.1, 1.01, float('nan'), True])
def test_fraction_zero_and_invalid_thresholds_rejected(threshold):
    p = policy()
    p['rules'][0]['aggregation'] = {'method': 'fraction', 'threshold': threshold}
    with pytest.raises(ValueError, match='fraction threshold'):
        classify({'black': [0], 'blur': [0], 'readable': [1], 'pose': [1]}, p)


@pytest.mark.parametrize('field,value', [('dataset_id', 'other'), ('dataset_version', 'other'),
    ('trajectory_index', 1), ('rgb_stream_id', 'rgb-right'), ('segment_id', 'segment-1')])
def test_window_cannot_bridge_scope(field, value):
    p = policy()
    windows = [{'id': 'bad', 'start_ns': 0, 'end_ns': 1, field: value}]
    columns = {name: binding([0]) for name in p['bindings']}
    with pytest.raises(ValueError, match='scope'):
        classify_windows(np.array([0]), columns, windows, p, scope=SCOPE)


def test_policy_changes_reuse_original_columns_and_preserve_unknowns_and_reasons():
    columns = {name: binding(values) for name, values in {
        'black': [0, 0, 0], 'blur': [1, 0, -1], 'readable': [1, 1, 1], 'pose': [1, 1, 1]}.items()}
    original = deepcopy(columns)
    windows = [{'id': str(i), 'start_ns': i, 'end_ns': i + 1} for i in range(3)]
    p = policy()
    e2 = classify_windows(np.arange(3), columns, windows, p, scope=SCOPE)
    p['version'] = 'E1-fixture'
    p['hard'] = ['black', 'blur']
    p['soft'] = []
    e1 = classify_windows(np.arange(3), columns, windows, p, scope=SCOPE)
    assert [r['class'] for r in e2['windows']] == ['B', 'C', None]
    assert [r['class'] for r in e1['windows']] == ['A', 'C', None]
    for name in columns:
        np.testing.assert_array_equal(columns[name]['timestamps_ns'], original[name]['timestamps_ns'])
        np.testing.assert_array_equal(columns[name]['labels'], original[name]['labels'])


def test_rule_counts_and_overlap_report_do_not_sum_into_removed_window_count():
    report = classify({'black': [1, 1, 0], 'blur': [1, 0, 1], 'readable': [1, 1, 1], 'pose': [1, 1, 1]})
    assert report['rule_counts']['black'] == {'true': 2, 'false': 1, 'unknown': 0}
    shared = [r for r in report['rule_overlap'] if r['rules'] == ['black', 'blur']]
    assert shared == [{'rules': ['black', 'blur'], 'windows': 1}]
    assert report['counts']['A'] == 2 and report['counts']['B'] == 1


def test_empty_native_column_and_empty_rgb_window_are_unknown_not_false():
    p = policy()
    columns = {name: binding([0]) for name in p['bindings']}
    columns['black'] = binding([], [])
    report = classify_windows(np.array([0]), columns, [{'id': 'empty', 'start_ns': 2, 'end_ns': 3}], p, scope=SCOPE)
    assert report['counts']['withheld'] == 1
    assert report['windows'][0]['frame_count'] == 0


def test_inclusive_fraction_preserves_division_semantics_at_binary64_boundary():
    labels = [1] * 7 + [0] * 43
    p = {'version': 'fraction-boundary', 'bindings': {'bad': {}},
         'rules': [rule('bad', aggregation={'method': 'fraction', 'threshold': .14})],
         'hard': ['bad'], 'soft': [], 'context_required': [], 'target_required': [], 'unknown_target': 'withhold'}
    assert .14 * 50 > 7
    report = classify_windows(np.arange(50), {'bad': binding(labels)},
        [{'id': 'boundary', 'start_ns': 0, 'end_ns': 50}], p, scope=SCOPE)
    assert report['windows'][0]['rules']['bad'] == 'true'


def test_missing_alias_invalid_values_duplicate_ids_and_unordered_times_fail():
    columns = {'black': [0], 'blur': [0], 'readable': [1], 'pose': [1]}
    p = policy()
    p['rules'][0]['expression']['equals']['binding'] = 'missing'
    with pytest.raises(KeyError, match='missing'):
        classify(columns, p)
    with pytest.raises(ValueError, match='labels'):
        align_binding(binding([2]), np.array([0]), start_ns=0, end_ns=1)
    with pytest.raises(ValueError, match='strictly increasing'):
        align_binding(binding([0, 1], [0, 0]), np.array([0]), start_ns=0, end_ns=1)
    with pytest.raises(ValueError, match='unique'):
        classify_windows(np.array([0]), {name: binding(value) for name, value in columns.items()},
            [{'id': 'dup', 'start_ns': 0, 'end_ns': 1}] * 2, policy(), scope=SCOPE)


def test_vectorized_many_overlapping_windows_match_scalar_fraction_bounds():
    rng = np.random.default_rng(20261023)
    labels = rng.choice([-1, 0, 1], size=10000)
    windows = [{'id': str(i), 'start_ns': i, 'end_ns': i + 33} for i in range(0, 9900, 7)]
    p = {'version': 'large-fixture', 'bindings': {'bad': {}},
         'rules': [rule('bad', aggregation={'method': 'fraction', 'threshold': .4})],
         'hard': ['bad'], 'soft': [], 'context_required': [], 'target_required': [], 'unknown_target': 'withhold'}
    scope = {**SCOPE, 'end_ns': 10000}
    report = classify_windows(np.arange(10000), {'bad': binding(labels)}, windows, p, scope=scope)
    for w, r in zip(windows, report['windows']):
        values = labels[w['start_ns']:w['end_ns']]
        lower = sum(int(x) == 1 for x in values) / len(values)
        upper = sum(int(x) != 0 for x in values) / len(values)
        expected = 'true' if lower >= .4 else 'false' if upper < .4 else 'unknown'
        assert r['rules']['bad'] == expected
