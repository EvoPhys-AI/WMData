import numpy as np
import pytest

from wmtrain.sampler import _uniform_time_rows, select_context


def previous_selection(rows, timestamps, count):
    if count == 0:
        return rows[:0]
    times = timestamps[rows]
    if count == 1:
        return rows[len(rows) // 2:len(rows) // 2 + 1]
    queries = np.linspace(times[0], times[-1], count)
    right = np.clip(np.searchsorted(times, queries), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(queries - times[left] <= times[right] - queries, left, right)
    positions = np.maximum.accumulate(np.maximum(nearest, np.arange(count)))
    positions = np.minimum(positions, len(rows) - count + np.arange(count))
    return rows[positions]


def test_clustered_timestamps_select_strictly_increasing_rows():
    timestamps = np.array([0, 1, 2, 3, 4, 100, 101, 102, 103, 104])
    rows = np.arange(len(timestamps))
    assert previous_selection(rows, timestamps, 6).tolist() == [0, 4, 4, 5, 5, 9]
    assert _uniform_time_rows(rows, timestamps, 6).tolist() == [0, 4, 5, 6, 7, 9]


@pytest.mark.parametrize('times', [
    [0],
    [0, 0, 0, 0, 0],
    [0, 1, 2, 3, 4, 100, 101, 102, 103, 104],
    [0, 1000, 1001, 1002, 1003, 1004],
    [0, 1, 2, 3, 4, 1000],
])
def test_all_supported_counts_keep_exact_size_and_unique_candidate_rows(times):
    rows = np.arange(len(times)) * 3 + 2
    timestamps = np.zeros(rows[-1] + 1, dtype=np.int64)
    timestamps[rows] = times
    for count in range(len(rows) + 1):
        selected = _uniform_time_rows(rows, timestamps, count)
        assert len(selected) == count
        assert np.all(np.diff(selected) > 0)
        assert np.isin(selected, rows).all()
    assert _uniform_time_rows(rows, timestamps, len(rows)).tolist() == rows.tolist()
    assert _uniform_time_rows(rows, timestamps, 1).tolist() == [rows[len(rows) // 2]]


def test_random_clustered_timestamps_are_unique_and_preserve_valid_old_selection():
    generator = np.random.default_rng(20261024)
    unchanged = 0
    for _ in range(20_000):
        size = int(generator.integers(1, 257))
        timestamps = np.cumsum(generator.choice([0, 1, 2, 1000], size=size))
        rows = np.flatnonzero(generator.random(size) < 0.8)
        count = int(generator.integers(0, len(rows) + 1))
        selected = _uniform_time_rows(rows, timestamps, count)
        assert len(selected) == count
        assert np.all(np.diff(selected) > 0)
        assert np.isin(selected, rows).all()
        previous = previous_selection(rows, timestamps, count)
        if np.all(np.diff(previous) > 0):
            np.testing.assert_array_equal(selected, previous)
            unchanged += 1
    assert unchanged > 1000


def test_fixed_quota_context_remains_unique_and_natural_keeps_recent_rows():
    timestamps = np.array([0, 1, 2, 3, 4, 40, 41, 42, 43, 44,
                           50, 51, 52, 53, 54, 140, 141, 142, 143, 144])
    frames = np.arange(len(timestamps)) * 5
    report = {'scope': {'start_ns': 0, 'end_ns': 240}, 'windows': [
        {'id': 'B', 'start_ns': 0, 'end_ns': 50, 'class': 'B',
         'context_eligible': True, 'target_eligible': False},
        {'id': 'C', 'start_ns': 50, 'end_ns': 150, 'class': 'C',
         'context_eligible': True, 'target_eligible': True},
        {'id': 'target', 'start_ns': 200, 'end_ns': 240, 'class': 'C',
         'context_eligible': True, 'target_eligible': True},
    ]}
    fixed = select_context(report, timestamps, frames, 'target', {
        'mode': 'fixed', 'context_frames': 12, 'history_span_ns': 1000, 'b_fraction': 0.5})
    assert fixed['status'] == 'ready'
    assert fixed['selected_b_count'] == fixed['selected_c_count'] == 6
    assert len(fixed['memory_row_indices']) == 12
    assert np.all(np.diff(fixed['memory_row_indices']) > 0)
    assert np.all(np.diff(fixed['frame_indices']) > 0)
    natural = select_context(report, timestamps, frames, 'target', {
        'mode': 'natural', 'selection': 'recent', 'context_frames': 12, 'history_span_ns': 1000})
    assert natural['memory_row_indices'] == list(range(8, 20))
    assert natural['frame_indices'] == frames[8:].tolist()
