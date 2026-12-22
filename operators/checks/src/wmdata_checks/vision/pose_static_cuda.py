"""FP64 Rotation6D, adjacent velocity and interval reduction on CUDA."""
from functools import lru_cache
from pathlib import Path
import math
import numpy as np


@lru_cache(maxsize=1)
def _module():
    import cupy as cp
    return cp.RawModule(code=Path(__file__).with_suffix('.cu').read_text(),
        options=('--std=c++17', '--fmad=false'))


def compute(rows, pt, ts, config):
    import cupy as cp
    # Structural/status handling belongs to the CPU; numeric validation and all
    # geometric calculations belong to the selected CUDA backend.
    payload = []
    valid = []
    for row in rows:
        if row['status'] not in ('valid', 'fail'):
            raise ValueError('Invalid pose status')
        is_valid = row['status'] == 'valid'
        value = row['pose9'] if is_valid else [0.] * 9
        if is_valid and np.shape(value) != (9,):
            raise ValueError('pose9 must be finite float[9]')
        payload.append(value)
        valid.append(is_valid)
    times = cp.asarray(np.asarray(pt, dtype=np.int64))
    rgb = cp.asarray(np.asarray(ts, dtype=np.int64))
    count, size = len(pt), len(ts)
    poses = cp.asarray(np.asarray(payload, dtype=np.float64))
    active = cp.asarray(np.asarray(valid, dtype=np.int32))
    transforms = cp.empty((count, 9), dtype=cp.float64)
    errors = cp.zeros(count, dtype=cp.int32)
    condition = cp.zeros(count, dtype=cp.float64)
    module = _module()
    module.get_function('pose_rotation')(((count+127)//128,), (128,),
        (poses, active, transforms, errors, condition, np.int64(count)))
    # Only numerically pathological/degenerate rows use the CPU reference.
    # A GPU-side validation error must be confirmed against that reference:
    # a rounding difference at the 1e-12 axis gate must not change acceptance.
    suspect = ((errors != 0) | ~cp.isfinite(condition)).get()
    host_errors = errors.get()
    reference = {}
    def reference_transform(index):
        if index not in reference:
            from wmdata_qc_review.common import pose9_to_matrix
            reference[index] = pose9_to_matrix(payload[index])
        return reference[index]
    for index in range(count):
        if valid[index] and suspect[index]:
            matrix = reference_transform(index)
            if host_errors[index]:
                transforms[index] = cp.asarray(matrix[:3,:3].T.copy().reshape(9))
                condition[index] = cp.inf
    for index in range(1, count):
        if valid[index-1] and valid[index] and pt[index] <= pt[index-1]:
            if pt[index] == pt[index-1]:
                raise ZeroDivisionError('float division by zero')
            raise ValueError('Valid adjacent pose timestamps must increase')
    delta = times[1:] - times[:-1]
    limit = cp.maximum(np.float64(config['continuity_floor_ms']*1e6),
        cp.median(delta).astype(cp.float64)*config['gap_factor'])
    velocity = cp.empty((count, 2), dtype=cp.float64)
    known = cp.zeros(count, dtype=cp.int32)
    boundary = cp.zeros(count, dtype=cp.int32)
    module.get_function('pose_velocity')(((count+127)//128,), (128,),
        (poses, transforms, active, times, limit, velocity, known, condition, boundary, np.int64(count),
         np.float64(config['pose_rotation_deg_s']), np.float64(config['pose_translation_m_s'])))
    # Recompute only edges whose conservative CUDA error envelope intersects a
    # decision threshold, or whose Rotation6D basis is ill-conditioned. This is
    # explicit boundary arbitration, never an alternate full-operator backend.
    for index in np.flatnonzero(boundary.get()):
        a, b = reference_transform(index-1), reference_transform(index)
        seconds = (pt[index]-pt[index-1])/1e9
        angle = math.degrees(math.acos(float(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))))
        velocity[index] = cp.asarray([angle/seconds,
            float(np.linalg.norm(b[:3,3]-a[:3,3]))/seconds], dtype=cp.float64)
    flags = cp.full(size, -1, dtype=cp.int32)
    maxima = cp.empty((size, 2), dtype=cp.float64)
    if size:
        module.get_function('pose_intervals')(((size+127)//128,), (128,),
            (times, rgb, velocity, known, flags, maxima, np.int64(count), np.int64(size),
             np.float64(config['pose_rotation_deg_s']), np.float64(config['pose_translation_m_s'])))
    flags, maxima = flags.get(), maxima.get()
    return ([None if flag < 0 else bool(flag) for flag in flags],
        [None if flag < 0 else dict(rotation_deg_s=float(speed[0]), translation_m_s=float(speed[1]))
         for flag, speed in zip(flags, maxima)])
