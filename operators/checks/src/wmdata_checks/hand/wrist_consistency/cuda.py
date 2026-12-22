from functools import lru_cache
from pathlib import Path
import cupy as cp
import numpy as np
from wmdata_qc_review.common import LANDMARK_CONNECTIONS, LANDMARK_SCHEMA

from .._shared.common import result, settings
from .._shared.cuda import _optional, _numeric_array
from wmdata_qc_review.common import WRIST_SCHEMA
from .pairing import consistency_enabled, select_pairs

@lru_cache(maxsize=1)
def _module():
    return cp.RawModule(code=Path(__file__).with_name("kernels.cu").read_text(), options=("--std=c++17", "--fmad=false"))

def _position(row, schema):
    if row is None or _optional(row, "status") != "valid":
        return None
    name = "positions_ref" if schema == LANDMARK_SCHEMA else "wrist_pose9"
    if name not in row:
        return None
    array = _numeric_array(row[name], (21, 3) if schema == LANDMARK_SCHEMA else (9,))
    return None if array is None else np.asarray(array[0] if schema == LANDMARK_SCHEMA else array[:3], dtype=np.float64)


def _wrist_results(profiles, policy):
    if "cross_source_landmark_pairs" in policy["hand"] and policy["hand"]["cross_source_landmark_pairs"]:
        raise ValueError("cross-source landmark comparison is no longer supported")
    if not consistency_enabled(policy):
        return [result([profile["stream"]], row["timestamp_ns"], "hand_annotation_inconsistent", None, "operator_disabled")
                for profile in profiles for row in profile["rows"]]
    output, covered = [], set()
    pairs, _ = select_pairs(profiles, policy)
    for landmarks, wrist, method in pairs:
        streams = [landmarks["stream"], wrist["stream"]]
        covered.update(stream["stream_id"] for stream in streams)
        a = {row["timestamp_ns"]: row for row in landmarks["rows"]}
        b = {row["timestamp_ns"]: row for row in wrist["rows"]}
        if len(a) != len(landmarks["rows"]) or len(b) != len(wrist["rows"]):
            raise ValueError("duplicate timestamps in wrist/landmark pair")
        times = sorted(a.keys() | b.keys())
        positions = np.full((len(times), 2, 3), np.nan, dtype=np.float64)
        for i, timestamp in enumerate(times):
            if timestamp in a and timestamp in b:
                for column, row, schema in ((0, a[timestamp], LANDMARK_SCHEMA), (1, b[timestamp], WRIST_SCHEMA)):
                    position = _position(row, schema)
                    if position is not None:
                        positions[i, column] = position
        distances = cp.empty((len(times), 2), dtype=cp.float64)
        if times:
            _module().get_function("wrist_distances")(((len(times) + 127) // 128,), (128,),
                (cp.asarray(positions), distances, np.int32(len(times))))
        distances = distances.get()
        threshold = settings(policy, streams[0])["wrist_landmark_origin_error_m"]
        for i, timestamp in enumerate(times):
            flag, metrics = None, {}
            if timestamp not in a or timestamp not in b:
                reason = "no_exact_timestamp_match"
            elif not distances[i, 0]:
                reason = "position_unavailable"
            else:
                distance = float(distances[i, 1])
                metrics = dict(distance_m=distance, landmark0_position_m=positions[i, 0].tolist(),
                               wrist_position_m=positions[i, 1].tolist())
                flag = distance > threshold
                reason = "wrist_position_inconsistent" if flag else "wrist_position_consistent"
            metrics.update(comparison_kind="wrist_position_landmark0", pairing_method=method)
            output.append(result(streams, timestamp, "hand_annotation_inconsistent", flag, reason, metrics, {"distance_m": threshold}))
    for profile in profiles:
        if profile["stream"]["stream_id"] not in covered:
            output.extend(result([profile["stream"]], row["timestamp_ns"], "hand_annotation_inconsistent", None,
                                 "no_configured_comparable_pair") for row in profile["rows"])
    return output

