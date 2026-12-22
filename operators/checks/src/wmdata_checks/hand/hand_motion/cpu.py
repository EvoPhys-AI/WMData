"""Detect wrist trajectory discontinuities and summarize related motion events."""
from __future__ import annotations

import numpy as np

from wmdata_qc_review.common import LANDMARK_SCHEMA
from .._shared.common import result, segment_ids, settings
from .._shared.sources import motion_source
from .policy import motion_speed_gate


def motion_results(profile, policy):
    stream, samples = profile['stream'], profile['geometry']
    rule = settings(policy, stream)
    source = motion_source(profile, policy)
    speed_gate, speed_basis = motion_speed_gate(source, policy, stream, rule)
    groups = segment_ids(profile, rule)
    times = np.asarray([s.timestamp_ns for s in samples], dtype=np.int64)
    speeds = np.full(len(samples), np.nan)
    displacements = np.full(len(samples), np.nan)
    for i in range(1, len(samples)):
        if groups[i] is not None and groups[i] == groups[i - 1]:
            displacements[i] = np.linalg.norm(samples[i].points_ref[0] - samples[i - 1].points_ref[0])
            speeds[i] = displacements[i] / ((times[i] - times[i - 1]) / 1e9)
    thresholds = {k: rule[k] for k in ('max_continuity_gap_ms', 'motion_min_displacement_m',
                  'motion_speed_warning_mps', 'motion_baseline_mad_multiplier',
                  'motion_context_window_ms', 'motion_min_baseline_edges')}
    thresholds['motion_speed_warning_mps'] = speed_gate
    output = []
    for i, sample in enumerate(samples):
        flag, metrics, start = None, {}, sample.timestamp_ns
        if stream['schema_id'] != LANDMARK_SCHEMA:
            reason = 'requires_landmarks21'
        elif groups[i] is None:
            reason = 'invalid_current_observation'
        elif i == 0 or groups[i - 1] is None:
            reason = 'no_valid_predecessor'
        elif groups[i] != groups[i - 1]:
            reason = 'continuity_boundary'
        elif source['source_class'] == 'unknown':
            reason = 'unknown_motion_source'
        else:
            start = samples[i - 1].timestamp_ns
            delta = samples[i].points_ref - samples[i - 1].points_ref
            dt = (sample.timestamp_ns - start) / 1e9
            metrics = {
                'wrist_displacement_m': float(displacements[i]), 'wrist_speed_mps': float(speeds[i]),
                'dt_seconds': dt, 'wrist_joint_index': 0,
                'palm_joint_indices': [0, 5, 9, 13, 17],
                'palm_displacements_m': delta[[0, 5, 9, 13, 17]].tolist(),
                'fingertip_joint_indices': [4, 8, 12, 16, 20],
                'fingertip_speeds_mps': (np.linalg.norm(delta[[4, 8, 12, 16, 20]], axis=1) / dt).tolist(),
                'baseline_edge_count': 0,
            }
            if displacements[i] <= rule['motion_min_displacement_m'] or speeds[i] <= speed_gate:
                flag, reason = False, 'below_displacement_or_speed_gate'
            else:
                radius = int(rule['motion_context_window_ms'] * 1e6)
                lo = int(np.searchsorted(times, times[i] - radius, side='left'))
                hi = int(np.searchsorted(times, times[i] + radius, side='right'))
                # Exclude the tested edge and both neighbors: an isolated spike has
                # an entry and an exit edge, neither should normalize the other.
                neighbors = [j for j in range(lo, hi) if abs(j - i) > 1 and groups[j] == groups[i]
                             and np.isfinite(speeds[j])]
                metrics['baseline_edge_count'] = len(neighbors)
                metrics['baseline_edge_end_timestamps_ns'] = [int(times[j]) for j in neighbors]
                if len(neighbors) < rule['motion_min_baseline_edges']:
                    reason = 'insufficient_local_baseline'
                else:
                    baseline = speeds[neighbors]
                    median = float(np.median(baseline))
                    mad = float(np.median(np.abs(baseline - median)))
                    upper = median + rule['motion_baseline_mad_multiplier'] * 1.4826 * mad
                    metrics.update(baseline_median_speed_mps=median, baseline_mad_speed_mps=mad,
                                   baseline_upper_speed_mps=upper)
                    # Tiny float roundoff must not turn exactly constant-speed
                    # motion with MAD=0 into a discontinuity.
                    flag = bool(speeds[i] > upper and not np.isclose(speeds[i], upper, rtol=1e-7, atol=1e-9))
                    reason = 'wrist_position_jump_candidate' if flag else 'within_local_motion_range'
        metrics.update(motion_source=source, speed_gate_basis=speed_basis)
        check = result([stream], sample.timestamp_ns, 'hand_wrist_motion_jump', flag,
                       reason, metrics, thresholds, start)
        check['operator_version'] = '3'
        output.append(check)
    return output


def motion_events(profile, evidence):
    """Merge adjacent hit edges; these are event summaries, not extra frame hits."""
    groups, current = [], []
    for row in evidence:
        if row['label'] == 'true':
            if current and row['start_timestamp_ns'] != current[-1]['end_timestamp_ns']:
                groups.append(current)
                current = []
            current.append(row)
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    by_time = {s.timestamp_ns: s for s in profile['geometry']}
    output = []
    for rows in groups:
        start, end = rows[0]['start_timestamp_ns'], rows[-1]['end_timestamp_ns']
        distance = float(np.linalg.norm(by_time[end].points_ref[0] - by_time[start].points_ref[0]))
        kind = ('returning_jump_candidate' if len(rows) > 1 and distance <= rows[0]['thresholds']['motion_min_displacement_m']
                else 'position_jump_candidate')
        output.append({
            'category': 'motion_continuity', 'event_type': kind,
            'input_stream_ids': rows[0]['input_stream_ids'], 'side': rows[0]['side'],
            'start_timestamp_ns': start, 'end_timestamp_ns': end, 'hit_edge_count': len(rows),
            'net_wrist_displacement_m': distance,
            'peak_speed_mps': max(r['metrics']['wrist_speed_mps'] for r in rows),
            'review_status': 'pending',
        })
    return output
