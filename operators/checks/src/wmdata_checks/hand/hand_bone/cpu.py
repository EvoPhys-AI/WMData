"""Detect adjacent bone-length changes on complete, nondegenerate hands."""
from __future__ import annotations

import numpy as np

from wmdata_qc_review.common import LANDMARK_SCHEMA, LANDMARK_CONNECTIONS
from .._shared.common import result, segment_ids, settings


def bone_results(profile, policy):
    """Compare complete 21-point skeletons on adjacent native observations."""
    stream, samples = profile["stream"], profile["geometry"]
    rule = settings(policy, stream)
    groups = segment_ids(profile, rule)
    edges = np.asarray(LANDMARK_CONNECTIONS)
    lengths = [None if group is None else np.linalg.norm(
        sample.points_ref[edges[:, 1]] - sample.points_ref[edges[:, 0]], axis=1)
        for sample, group in zip(samples, groups)]
    output = []
    for i, current in enumerate(samples):
        reason, flag, metrics = None, None, {}
        if stream["schema_id"] != LANDMARK_SCHEMA:
            reason = "requires_landmarks21"
        elif groups[i] is None:
            reason = "invalid_current_observation"
        elif i == 0 or groups[i - 1] is None:
            reason = "no_valid_predecessor"
        elif groups[i] != groups[i - 1]:
            reason = "continuity_boundary"
        elif np.any(lengths[i - 1] < rule["bone_min_length_m"]) or np.any(lengths[i] < rule["bone_min_length_m"]):
            # A collapsed skeleton cannot establish complete geometric evidence.
            # A zero coordinate by itself is never treated as a missing point.
            reason = "degenerate_skeleton"
            metrics = {"degenerate_bones": [list(LANDMARK_CONNECTIONS[j]) for j in range(len(edges))
                       if min(lengths[i - 1][j], lengths[i][j]) < rule["bone_min_length_m"]]}
        thresholds = {k: rule[k] for k in ("max_continuity_gap_ms", "bone_length_jump_absolute_m",
                       "bone_length_jump_relative", "bone_min_length_m")}
        if reason is None:
            before, after = lengths[i - 1], lengths[i]
            delta = np.abs(after - before)
            relative = delta / before
            hits = (delta > rule["bone_length_jump_absolute_m"]) & (relative > rule["bone_length_jump_relative"])
            flag = bool(np.any(hits))
            metrics = {"bones": [{"joint_indices": list(edge), "previous_length_m": float(a),
                       "length_m": float(b), "delta_m": float(d), "relative_change": float(r),
                       "label": "true" if hit else "false"}
                       for edge, a, b, d, r, hit in zip(LANDMARK_CONNECTIONS, before, after, delta, relative, hits)],
                       "numerically_complete": True, "point_tracking_confidence_available": False}
        output.append(result([stream], current.timestamp_ns, "bone_length_jump", flag,
                      reason or ("bone_length_jump_candidate" if flag else "within_threshold"), metrics, thresholds,
                      samples[i - 1].timestamp_ns if i and groups[i] is not None and groups[i] == groups[i - 1]
                      else current.timestamp_ns))
    return output
