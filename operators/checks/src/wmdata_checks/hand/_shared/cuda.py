from functools import lru_cache
from pathlib import Path
import cupy as cp
import numpy as np
from wmdata_qc_review.common import LANDMARK_CONNECTIONS, LANDMARK_SCHEMA

@lru_cache(maxsize=1)
def _module():
    return cp.RawModule(code=Path(__file__).with_name("geometry.cu").read_text(), options=("--std=c++17", "--fmad=false"))

def _optional(row, key):
    return row[key] if key in row else None


def _numeric_array(value, shape):
    # Malformed/ragged payloads are evidence, not exceptions that abort a package.
    try:
        array = np.asarray(value)
    except (ValueError, TypeError):
        return None
    return array if array.shape == shape and array.dtype.kind in "fiu" else None


def _finite_arrays(arrays):
    if not arrays:
        return np.empty(0, dtype=bool)
    offsets = np.concatenate(([0], np.cumsum([array.size for array in arrays], dtype=np.int64)))
    values = cp.asarray(np.concatenate([np.asarray(array, dtype=np.float64).ravel() for array in arrays]))
    output = cp.empty(len(arrays), dtype=cp.uint8)
    _module().get_function("finite_payloads")((len(arrays),), (128,),
                                             (values, cp.asarray(offsets), output))
    return output.get().astype(bool)


def _profile_values(profile, rule):
    samples, rows = profile["geometry"], profile["rows"]
    if len(samples) != len(rows):
        raise ValueError("geometry and source rows must have identical lengths")
    times = np.asarray([sample.timestamp_ns for sample in samples], dtype=np.int64)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("hand timestamps must be unique and strictly increasing")
    count = len(samples)
    points = np.zeros((count, 21, 3), dtype=np.float64)
    structural = np.zeros(count, dtype=bool)
    if profile["stream"]["schema_id"] == LANDMARK_SCHEMA:
        for i, sample in enumerate(samples):
            if sample.status == "valid" and sample.points_ref is not None and sample.points_ref.shape == (21, 3):
                points[i] = sample.points_ref
                structural[i] = True
    device_points = cp.asarray(points)
    finite = cp.empty(count, dtype=cp.uint8)
    if count:
        _module().get_function("finite_payloads")((count,), (128,),
            (device_points, cp.asarray(np.arange(count + 1, dtype=np.int64) * 63), finite))
    valid = structural & finite.get().astype(bool)
    starts = set(rule["segment_start_timestamps_ns"] if "segment_start_timestamps_ns" in rule else [])
    groups = np.full(count, -1, dtype=np.int64)
    group = -1
    for i in range(count):
        if not valid[i]:
            continue
        if (not i or groups[i - 1] < 0 or times[i] - times[i - 1] > rule["max_continuity_gap_ms"] * 1e6
                or _optional(rows[i], "segment_id") != _optional(rows[i - 1], "segment_id") or times[i] in starts):
            group += 1
        groups[i] = group
    device_groups = cp.asarray(groups)
    lengths = cp.empty((count, 20), dtype=cp.float64)
    values = cp.empty((count, 124), dtype=cp.float64)
    if count:
        _module().get_function("skeleton_lengths")(((count * 20 + 127) // 128,), (128,),
            (device_points, device_groups, cp.asarray(np.asarray(LANDMARK_CONNECTIONS, dtype=np.int32)), lengths, np.int32(count)))
        _module().get_function("quality_edges")(((count + 127) // 128,), (128,),
            (device_points, cp.asarray(times), device_groups, lengths, values, np.int32(count)))
    return times, groups, values, values.get()

