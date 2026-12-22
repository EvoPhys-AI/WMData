"""Exact integer capture-clock differences on CUDA; no video decoding."""
import math
import numpy as np


def check(timestamps, timestamp_origin, limit_ns):
    import cupy as cp
    values = ['unknown'] * len(timestamps)
    if timestamp_origin not in ('sensor_capture', 'synchronized_capture') or len(timestamps) < 2:
        return values
    # Compare to floor(limit), since timestamps and their differences are integers.
    # Upload timestamps as int64, including absolute timestamps above 2**53.
    # An unsigned view keeps an increasing signed-int64 span exact even when
    # the difference exceeds the signed range.
    times = cp.asarray(np.asarray(timestamps, dtype=np.int64))
    # Finite public parameters can overflow when deriving the gap threshold.
    # Preserve Python's comparison semantics for +/-inf and NaN as well.
    if math.isnan(limit_ns) or limit_ns == math.inf:
        hits = cp.zeros(len(times)-1, dtype=cp.bool_)
    elif limit_ns == -math.inf:
        hits = cp.ones(len(times)-1, dtype=cp.bool_)
    else:
        limit = math.floor(limit_ns)
        if limit < 0:
            hits = cp.ones(len(times)-1, dtype=cp.bool_)
        elif limit >= np.iinfo(np.uint64).max:
            hits = cp.zeros(len(times)-1, dtype=cp.bool_)
        else:
            hits = (times[1:].view(cp.uint64) - times[:-1].view(cp.uint64)) > np.uint64(limit)
    values[1:] = ['true' if hit else 'false' for hit in hits.get()]
    return values
