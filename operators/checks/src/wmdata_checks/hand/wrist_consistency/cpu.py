"""Compare paired wrist positions with landmark 0 at exactly equal timestamps."""
from __future__ import annotations

import numpy as np

from wmdata_qc_review.common import LANDMARK_SCHEMA, WRIST_SCHEMA
from .._shared.common import result, settings
from .pairing import consistency_enabled, select_pairs


def _position(row, schema):
    """Only the compared position must be finite; wrist rotation is not checked."""
    if row is None or row.get("status") != "valid":
        return None
    try:
        value = np.asarray(row["positions_ref"] if schema == LANDMARK_SCHEMA else row["wrist_pose9"])
        if value.shape != ((21, 3) if schema == LANDMARK_SCHEMA else (9,)) or value.dtype.kind not in "fiu":
            return None
        position = np.asarray(value[0] if schema == LANDMARK_SCHEMA else value[:3], dtype=float)
        return position if np.isfinite(position).all() else None
    except (KeyError, ValueError, TypeError):
        return None


def wrist_pair_results(landmarks, wrist, policy):
    """Compare one bound pair at exact timestamps; unmatched rows stay unknown."""
    streams = [landmarks["stream"], wrist["stream"]]
    if (streams[0]["schema_id"] != LANDMARK_SCHEMA or streams[1]["schema_id"] != WRIST_SCHEMA
            or streams[0].get("side") not in ("left", "right")
            or any(streams[0].get(k) != streams[1].get(k) for k in ("side", "trajectory_index"))):
        raise ValueError("invalid wrist/landmark pair binding")
    rule = settings(policy, streams[0])
    a = {r["timestamp_ns"]: r for r in landmarks["rows"]}
    b = {r["timestamp_ns"]: r for r in wrist["rows"]}
    if len(a) != len(landmarks["rows"]) or len(b) != len(wrist["rows"]):
        raise ValueError("duplicate timestamps in wrist/landmark pair")
    output = []
    for t in sorted(a.keys() | b.keys()):
        flag, metrics = None, {}
        if t not in a or t not in b:
            reason = "no_exact_timestamp_match"
        else:
            landmark_position, wrist_position = _position(a[t], LANDMARK_SCHEMA), _position(b[t], WRIST_SCHEMA)
            if landmark_position is None or wrist_position is None:
                reason = "position_unavailable"
            else:
                distance = float(np.linalg.norm(wrist_position - landmark_position))
                metrics = {"distance_m": distance, "landmark0_position_m": landmark_position.tolist(),
                           "wrist_position_m": wrist_position.tolist()}
                flag = distance > rule["wrist_landmark_origin_error_m"]
                reason = "wrist_position_inconsistent" if flag else "wrist_position_consistent"
        output.append(result(streams, t, "wrist_pose_origin_mismatch", flag, reason, metrics,
                             {"distance_m": rule["wrist_landmark_origin_error_m"]}))
    return output


def wrist_consistency_results(profiles, policy):
    """Evaluate matched streams and emit unknown evidence for unpaired streams."""
    if policy['hand'].get('cross_source_landmark_pairs'):
        raise ValueError('cross-source landmark comparison is no longer supported')
    if not consistency_enabled(policy):
        return [result([profile['stream']], row['timestamp_ns'], 'hand_annotation_inconsistent',
                       None, 'operator_disabled')
                for profile in profiles for row in profile['rows']]
    output, covered = [], set()
    pairs, _ = select_pairs(profiles, policy)
    for landmarks, wrist, method in pairs:
        covered.update(p['stream']['stream_id'] for p in (landmarks, wrist))
        for check in wrist_pair_results(landmarks, wrist, policy):
            check['operator_id'] = 'hand_annotation_inconsistent'
            check['metrics'].update(comparison_kind='wrist_position_landmark0', pairing_method=method)
            output.append(check)
    for profile in profiles:
        if profile['stream']['stream_id'] not in covered:
            output.extend(result([profile['stream']], row['timestamp_ns'], 'hand_annotation_inconsistent', None,
                                 'no_configured_comparable_pair') for row in profile['rows'])
    return output
