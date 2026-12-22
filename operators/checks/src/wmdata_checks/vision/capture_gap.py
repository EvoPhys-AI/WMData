"""Capture gaps require a trusted source capture clock."""
def check(timestamps, timestamp_origin, limit_ns, *, backend="cpu"):
    if backend == 'cuda':
        from .capture_gap_cuda import check as cuda_check
        return cuda_check(timestamps, timestamp_origin, limit_ns)
    if backend != 'cpu':
        raise ValueError('backend must be cpu or cuda')
    values = ['unknown'] * len(timestamps)
    if timestamp_origin in ('sensor_capture', 'synchronized_capture'):
        for i in range(1, len(timestamps)):
            values[i] = str(timestamps[i]-timestamps[i-1] > limit_ns).lower()
    return values
