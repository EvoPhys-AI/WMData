"""Columnar three-valued quality policies and A/B/C training-window views."""
from __future__ import annotations

import numpy as np


UNKNOWN = np.int8(-1)
FALSE = np.int8(0)
TRUE = np.int8(1)
LABEL_NAMES = {-1: 'unknown', 0: 'false', 1: 'true'}


def _labels(values):
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError('labels must be a one-dimensional column')
    if values.dtype.kind in 'iu':
        if not np.isin(values, [-1, 0, 1]).all():
            raise ValueError('labels must be unknown/-1, false/0 or true/1')
        return values.astype(np.int8, copy=False)
    encoded = np.full(len(values), UNKNOWN, dtype=np.int8)
    known = np.zeros(len(values), dtype=np.bool_)
    for name, code in [('unknown', UNKNOWN), ('false', FALSE), ('true', TRUE)]:
        selected = values == name
        encoded[selected] = code
        known |= selected
    if not known.all():
        raise ValueError('labels must be unknown, false or true')
    return encoded


def _timestamps(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or (len(values) and values.dtype.kind not in 'iu'):
        raise ValueError(name + ' must be an integer timestamp column')
    if len(values) and (values[0] < 0 or np.any(values[1:] <= values[:-1])):
        raise ValueError(name + ' must be nonnegative and strictly increasing')
    return values.astype(np.int64, copy=False)


def _integer(value, name):
    if type(value) is not int:
        raise ValueError(name + ' must be an integer')
    return value


def _all(values, count):
    result = np.full(count, TRUE, dtype=np.int8)
    for value in values:
        result = np.where((result == FALSE) | (value == FALSE), FALSE,
                          np.where((result == UNKNOWN) | (value == UNKNOWN), UNKNOWN, TRUE))
    return result.astype(np.int8, copy=False)


def _any(values, count):
    result = np.full(count, FALSE, dtype=np.int8)
    for value in values:
        result = np.where((result == TRUE) | (value == TRUE), TRUE,
                          np.where((result == UNKNOWN) | (value == UNKNOWN), UNKNOWN, FALSE))
    return result.astype(np.int8, copy=False)


def _expression(expr, aligned, count):
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError('expression requires one of equals, all, any or not')
    operator, value = next(iter(expr.items()))
    if operator == 'equals':
        if set(value) != {'binding', 'value'}:
            raise ValueError('equals requires binding and value')
        if value['value'] not in ('true', 'false', 'unknown'):
            raise ValueError('equals value must be true, false or unknown')
        column = aligned[value['binding']]
        expected = {'true': TRUE, 'false': FALSE, 'unknown': UNKNOWN}[value['value']]
        result = (column == expected).astype(np.int8)
        if expected != UNKNOWN:
            result[column == UNKNOWN] = UNKNOWN
        return result
    if operator == 'not':
        result = _expression(value, aligned, count)
        return np.where(result == UNKNOWN, UNKNOWN, TRUE - result).astype(np.int8)
    if operator not in ('all', 'any') or not isinstance(value, list) or not value:
        raise ValueError('all/any requires a nonempty expression list')
    children = (_expression(child, aligned, count) for child in value)
    return _all(children, count) if operator == 'all' else _any(children, count)


def align_binding(binding, rgb_timestamps_ns, *, start_ns, end_ns):
    """Align within one continuous segment; nearest ties choose the earlier row."""
    times = _timestamps(binding['timestamps_ns'], 'binding timestamps')
    labels = _labels(binding['labels'])
    if len(times) != len(labels):
        raise ValueError('binding labels and timestamps have different lengths')
    spec = binding['alignment']
    method = spec['method']
    if method not in ('exact', 'nearest'):
        raise ValueError('alignment must be exact or nearest')
    if method == 'exact' and set(spec) != {'method'}:
        raise ValueError('exact alignment accepts no tolerance')
    if method == 'nearest':
        tolerance = _integer(spec['tolerance_ns'], 'nearest tolerance_ns')
        if set(spec) != {'method', 'tolerance_ns'} or tolerance < 0:
            raise ValueError('nearest requires a nonnegative tolerance_ns')
    low, high = np.searchsorted(times, [start_ns, end_ns], side='left')
    times, labels = times[low:high], labels[low:high]
    result = np.full(len(rgb_timestamps_ns), UNKNOWN, dtype=np.int8)
    if not len(times):
        return result
    right = np.searchsorted(times, rgb_timestamps_ns, side='left')
    if method == 'exact':
        positions = np.minimum(right, len(times) - 1)
        valid = (right < len(times)) & (times[positions] == rgb_timestamps_ns)
    else:
        before = np.maximum(right - 1, 0)
        after = np.minimum(right, len(times) - 1)
        before_distance = np.abs(rgb_timestamps_ns - times[before])
        after_distance = np.abs(times[after] - rgb_timestamps_ns)
        positions = np.where(before_distance <= after_distance, before, after)
        valid = np.abs(times[positions] - rgb_timestamps_ns) <= tolerance
    result[valid] = labels[positions[valid]]
    return result


def _aggregate(values, starts, ends, spec):
    method = spec['method']
    if method == 'fraction':
        threshold = spec['threshold']
        if (set(spec) != {'method', 'threshold'} or type(threshold) not in (int, float)
                or not np.isfinite(threshold) or not 0 < threshold <= 1):
            raise ValueError('fraction threshold must be in (0, 1]; use any for zero tolerance')
    elif method not in ('all', 'any') or set(spec) != {'method'}:
        raise ValueError('aggregation must be any, all or fraction')
    true_prefix = np.concatenate(([0], np.cumsum(values == TRUE, dtype=np.int64)))
    unknown_prefix = np.concatenate(([0], np.cumsum(values == UNKNOWN, dtype=np.int64)))
    true = true_prefix[ends] - true_prefix[starts]
    unknown = unknown_prefix[ends] - unknown_prefix[starts]
    count = ends - starts
    result = np.full(len(starts), UNKNOWN, dtype=np.int8)
    if method == 'any':
        result[(true == 0) & (unknown == 0)] = FALSE
        result[true > 0] = TRUE
    elif method == 'all':
        result[true + unknown < count] = FALSE
        result[true == count] = TRUE
    else:
        # Match the selector's binary64 fraction comparison at inclusive edges.
        denominator = np.maximum(count, 1)
        lower = true / denominator
        upper = (true + unknown) / denominator
        result[upper < threshold] = FALSE
        result[lower >= threshold] = TRUE
    result[count == 0] = UNKNOWN
    return result


def classify_windows(rgb_timestamps_ns, bindings, windows, policy, *, scope):
    """Evaluate a Policy without decoding video, running VAE or changing labels.

    Bindings must already be checked against their native target/provenance by
    the WMData reader. Rule expressions are evaluated once per RGB column and
    each window reduces through prefix sums, not repeated source-table scans.
    """
    for key in ('dataset_id', 'dataset_version', 'trajectory_index', 'rgb_stream_id', 'segment_id'):
        scope[key]
    scope_start = _integer(scope['start_ns'], 'scope start_ns')
    scope_end = _integer(scope['end_ns'], 'scope end_ns')
    if not 0 <= scope_start < scope_end:
        raise ValueError('scope requires a positive half-open continuous interval')
    times = _timestamps(rgb_timestamps_ns, 'RGB timestamps')
    inside = (times >= scope_start) & (times < scope_end)
    times = times[inside]
    aliases = policy['bindings']
    if not isinstance(aliases, dict):
        raise ValueError('policy bindings must be an object')
    aligned = {alias: align_binding(bindings[alias], times, start_ns=scope_start, end_ns=scope_end)
               for alias in aliases}
    if policy['unknown_target'] not in ('withhold', 'context_only'):
        raise ValueError('unknown_target must be withhold or context_only')
    if not isinstance(policy['version'], str) or not policy['version']:
        raise ValueError('policy requires an explicit version')
    ids = [window['id'] for window in windows]
    if len(set(ids)) != len(ids) or any(not isinstance(identifier, str) or not identifier for identifier in ids):
        raise ValueError('window IDs must be unique nonempty strings')
    starts, ends = [], []
    for window in windows:
        for key in ('dataset_id', 'dataset_version', 'trajectory_index', 'rgb_stream_id', 'segment_id'):
            if key in window and window[key] != scope[key]:
                raise ValueError('window cannot cross Dataset/trajectory/camera/continuous-segment scope')
        start = _integer(window['start_ns'], 'window start_ns')
        end = _integer(window['end_ns'], 'window end_ns')
        if not scope_start <= start < end <= scope_end:
            raise ValueError('window must stay within the continuous segment')
        starts.append(start)
        ends.append(end)
    starts = np.searchsorted(times, starts, side='left')
    ends = np.searchsorted(times, ends, side='left')
    rules = {}
    for rule in policy['rules']:
        identifier = rule['id']
        if not isinstance(identifier, str) or not identifier or identifier in rules:
            raise ValueError('rule IDs must be unique nonempty strings')
        values = _expression(rule['expression'], aligned, len(times))
        rules[identifier] = _aggregate(values, starts, ends, rule['aggregation'])
    count = len(windows)
    groups = {}
    for name in ('hard', 'soft', 'context_required', 'target_required'):
        names = policy[name]
        if not isinstance(names, list) or len(set(names)) != len(names):
            raise ValueError(name + ' must be a list of distinct rule IDs')
        values = [rules[identifier] for identifier in names]
        groups[name] = _any(values, count) if name in ('hard', 'soft') else _all(values, count)
    classified = []
    indices = {category: [] for category in ('A', 'B', 'C')}
    withheld = []
    for position, window in enumerate(windows):
        hard = groups['hard'][position]
        soft = groups['soft'][position]
        context = groups['context_required'][position]
        target = groups['target_required'][position]
        reasons = []
        if hard == TRUE:
            category = 'A'
            reasons = ['hard:' + name for name in policy['hard'] if rules[name][position] == TRUE]
        elif context == FALSE:
            category = 'A'
            reasons = ['context_failed:' + name for name in policy['context_required']
                       if rules[name][position] == FALSE]
        elif hard == UNKNOWN or context == UNKNOWN:
            category = None
            reasons = ['hard_unknown:' + name for name in policy['hard'] if rules[name][position] == UNKNOWN]
            reasons += ['context_unknown:' + name for name in policy['context_required']
                        if rules[name][position] == UNKNOWN]
        elif soft == TRUE or target == FALSE:
            category = 'B'
            reasons = ['soft:' + name for name in policy['soft'] if rules[name][position] == TRUE]
            reasons += ['target_failed:' + name for name in policy['target_required']
                        if rules[name][position] == FALSE]
        elif soft == UNKNOWN or target == UNKNOWN:
            category = 'B' if policy['unknown_target'] == 'context_only' else None
            reasons = ['soft_unknown:' + name for name in policy['soft'] if rules[name][position] == UNKNOWN]
            reasons += ['target_unknown:' + name for name in policy['target_required']
                        if rules[name][position] == UNKNOWN]
        else:
            category = 'C'
            reasons = ['all_required_evidence_satisfied']
        if starts[position] == ends[position]:
            category, reasons = None, ['no_rgb_frames']
        if category is None:
            withheld.append(window['id'])
        else:
            indices[category].append(window['id'])
        classified.append({**window, 'class': category,
            'evidence_status': 'review' if category is None else 'classified',
            'context_eligible': category in ('B', 'C'), 'target_eligible': category == 'C',
            'reason_codes': reasons, 'frame_count': int(ends[position] - starts[position]),
            'rules': {name: LABEL_NAMES[int(values[position])] for name, values in rules.items()}})
    rule_counts = {name: {label: int(np.count_nonzero(values == code)) for code, label in LABEL_NAMES.items()}
                   for name, values in rules.items()}
    names = list(rules)
    overlap = [{'rules': [left, right],
                'windows': int(np.count_nonzero((rules[left] == TRUE) & (rules[right] == TRUE)))}
               for i, left in enumerate(names) for right in names[i + 1:]]
    return {'format': 'wmtrain_abc_selection_v1', 'scope': dict(scope), 'policy': policy,
            'windows': classified, 'indices': indices, 'withheld_ids': withheld,
            'counts': {**{category: len(indices[category]) for category in indices},
                       'withheld': len(withheld), 'total': count},
            'rule_counts': rule_counts, 'rule_overlap': overlap}
