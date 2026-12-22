from functools import lru_cache
from pathlib import Path
import cupy as cp
import numpy as np
from wmdata_qc_review.common import LANDMARK_CONNECTIONS, LANDMARK_SCHEMA

from .._shared.common import result, settings
from .._shared.cuda import _optional, _numeric_array

@lru_cache(maxsize=1)
def _module():
    return cp.RawModule(code=Path(__file__).with_name("kernels.cu").read_text(), options=("--std=c++17", "--fmad=false"))

def _bone_results(profile, rule, groups, values):
    stream, samples = profile["stream"], profile["geometry"]
    device = cp.asarray(values)
    if len(samples):
        _module().get_function("bone_flags")(((len(samples)+127)//128,), (128,), (device, np.int32(len(samples)), np.float64(rule["bone_length_jump_absolute_m"]), np.float64(rule["bone_length_jump_relative"]), np.float64(rule["bone_min_length_m"])))
    values = device.get()
    thresholds = {key: rule[key] for key in ("max_continuity_gap_ms", "bone_length_jump_absolute_m",
                  "bone_length_jump_relative", "bone_min_length_m")}
    output = []
    for i, sample in enumerate(samples):
        reason, flag, metrics = None, None, {}
        if stream["schema_id"] != LANDMARK_SCHEMA:
            reason = "requires_landmarks21"
        elif groups[i] < 0:
            reason = "invalid_current_observation"
        elif not i or groups[i - 1] < 0:
            reason = "no_valid_predecessor"
        elif groups[i] != groups[i - 1]:
            reason = "continuity_boundary"
        else:
            flags = values[i, 103:123].astype(np.int32)
            if any(flags & 2):
                reason = "degenerate_skeleton"
                metrics = dict(degenerate_bones=[list(edge) for edge, code in zip(LANDMARK_CONNECTIONS, flags) if code & 2])
            else:
                flag = bool(any(flags & 1))
                metrics = dict(bones=[dict(joint_indices=list(edge), previous_length_m=row[0],
                    length_m=row[1], delta_m=row[2], relative_change=row[3],
                    label="true" if code & 1 else "false")
                    for edge, row, code in zip(LANDMARK_CONNECTIONS, values[i, 23:103].reshape(20, 4).tolist(), flags)],
                    numerically_complete=True, point_tracking_confidence_available=False)
        start = samples[i - 1].timestamp_ns if i and groups[i] >= 0 and groups[i] == groups[i - 1] else sample.timestamp_ns
        output.append(result([stream], sample.timestamp_ns, "bone_length_jump", flag,
            reason or ("bone_length_jump_candidate" if flag else "within_threshold"), metrics, dict(thresholds), start))
    return output

