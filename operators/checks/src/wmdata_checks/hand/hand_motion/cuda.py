from functools import lru_cache
from pathlib import Path
import cupy as cp
import numpy as np
from wmdata_qc_review.common import LANDMARK_CONNECTIONS, LANDMARK_SCHEMA

from .._shared.common import result, settings
from .._shared.cuda import _optional, _numeric_array
from .._shared.sources import motion_source
from .policy import motion_speed_gate

@lru_cache(maxsize=1)
def _module():
    return cp.RawModule(code=Path(__file__).with_name("kernels.cu").read_text(), options=("--std=c++17", "--fmad=false"))

def _motion_results(profile, policy, rule, times, groups, device_values, values):
    stream, samples = profile["stream"], profile["geometry"]
    source = motion_source(profile, policy)
    speed_gate, speed_basis = motion_speed_gate(source, policy, stream, rule)
    thresholds = {key: rule[key] for key in ("max_continuity_gap_ms", "motion_min_displacement_m",
                  "motion_speed_warning_mps", "motion_baseline_mad_multiplier",
                  "motion_context_window_ms", "motion_min_baseline_edges")}
    thresholds["motion_speed_warning_mps"] = speed_gate
    neighborhoods, tested, offsets, neighbors = {}, [], [0], []
    if source["source_class"] != "unknown":
        radius = int(rule["motion_context_window_ms"] * 1e6)
        for i in range(1, len(samples)):
            if groups[i] < 0 or groups[i] != groups[i - 1]:
                continue
            if values[i, 0] <= rule["motion_min_displacement_m"] or values[i, 1] <= speed_gate:
                continue
            lo = int(np.searchsorted(times, int(times[i]) - radius, side="left"))
            hi = int(np.searchsorted(times, int(times[i]) + radius, side="right"))
            local = [j for j in range(lo, hi) if abs(j - i) > 1 and groups[j] == groups[i] and values[j, 123]]
            neighborhoods[i] = local
            if len(local) >= rule["motion_min_baseline_edges"]:
                tested.append(i)
                neighbors.extend(local)
                offsets.append(len(neighbors))
    baselines = {}
    if tested:
        output = cp.empty((len(tested), 4), dtype=cp.float64)
        scratch = cp.empty(len(neighbors), dtype=cp.float64)
        _module().get_function("motion_baselines")(((len(tested) + 127) // 128,), (128,),
            (device_values, cp.asarray(np.asarray(tested, dtype=np.int64)),
             cp.asarray(np.asarray(offsets, dtype=np.int64)), cp.asarray(np.asarray(neighbors, dtype=np.int64)),
             scratch, output, np.int32(len(tested)), np.float64(rule["motion_baseline_mad_multiplier"])))
        baselines = dict(zip(tested, output.get()))
    output = []
    for i, sample in enumerate(samples):
        flag, metrics, start = None, {}, sample.timestamp_ns
        if stream["schema_id"] != LANDMARK_SCHEMA:
            reason = "requires_landmarks21"
        elif groups[i] < 0:
            reason = "invalid_current_observation"
        elif not i or groups[i - 1] < 0:
            reason = "no_valid_predecessor"
        elif groups[i] != groups[i - 1]:
            reason = "continuity_boundary"
        elif source["source_class"] == "unknown":
            reason = "unknown_motion_source"
        else:
            start = samples[i - 1].timestamp_ns
            metrics = dict(wrist_displacement_m=float(values[i, 0]), wrist_speed_mps=float(values[i, 1]),
                dt_seconds=float(values[i, 2]), wrist_joint_index=0, palm_joint_indices=[0, 5, 9, 13, 17],
                palm_displacements_m=values[i, 3:18].reshape(5, 3).tolist(),
                fingertip_joint_indices=[4, 8, 12, 16, 20], fingertip_speeds_mps=values[i, 18:23].tolist(),
                baseline_edge_count=0)
            if values[i, 0] <= rule["motion_min_displacement_m"] or values[i, 1] <= speed_gate:
                flag, reason = False, "below_displacement_or_speed_gate"
            else:
                local = neighborhoods[i]
                metrics["baseline_edge_count"] = len(local)
                metrics["baseline_edge_end_timestamps_ns"] = [int(times[j]) for j in local]
                if len(local) < rule["motion_min_baseline_edges"]:
                    reason = "insufficient_local_baseline"
                else:
                    median, mad, upper, hit = baselines[i]
                    metrics.update(baseline_median_speed_mps=float(median), baseline_mad_speed_mps=float(mad),
                                   baseline_upper_speed_mps=float(upper))
                    flag = bool(hit)
                    reason = "wrist_position_jump_candidate" if flag else "within_local_motion_range"
        metrics.update(motion_source=source, speed_gate_basis=speed_basis)
        check = result([stream], sample.timestamp_ns, "hand_wrist_motion_jump", flag, reason, metrics, thresholds, start)
        check["operator_version"] = "3"
        output.append(check)
    return output

