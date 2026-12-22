"""Reproduce the four v2 checks with fully specified synthetic controls.

No video, network access or test fixtures are needed. Inputs and full numerical
evidence are saved alongside expectations; these controls do not calibrate real
data thresholds. Run from a checkout with the documented dependencies installed.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys


import numpy as np
from wmdata_standard.contracts import registered_schemas
from wmdata_checks.hand._shared.profile import prepare_profile
from quality_test_support import evaluate_checks
from wmdata_checks.hand.hand_motion.cpu import motion_events
from wmdata_checks.hand._shared.parameters import parameters


def base_hand():
    """Wrist plus five four-point fingers; finite nonzero lengths in meters."""
    points = [[0., 0., .5]]
    for finger in range(5):
        x = (finger - 2) * .02
        points.extend([[x, .03 + joint * .02, .5] for joint in range(4)])
    return np.asarray(points)


def landmark_input():
    stream = {'stream_id': 'landmarks', 'schema_id': 'hand/landmarks21@v1',
              'side': 'left', 'trajectory_index': 0, 'provenance_id': 'controlled',
              'timestamp_origin': 'sensor_capture'}
    rows = [{'timestamp_ns': i * 20_000_000, 'status': 'valid', 'fail_reason': None,
             'positions_ref': base_hand().tolist()} for i in range(25)]
    return {'stream': stream, 'rows': rows,
            'provenance': {'provenance_id': 'controlled', 'origin': 'native', 'method_id': None}}


def translate(row, distance):
    points = np.asarray(row['positions_ref'])
    points[:, 0] += distance
    row['positions_ref'] = points.tolist()


def make_cases():
    """Every perturbation is explicit; expected hit times are not inferred from QC."""
    cases = []

    def case(name, description, category, hits=(), unknown=()):
        entry = {'case_id': name, 'construction': description,
                 'inputs': [landmark_input()], 'focus_category': category,
                 'expected_hit_timestamps_ns': list(hits),
                 'required_unknown_timestamps_ns': list(unknown)}
        cases.append(entry)
        return entry['inputs'][0]['rows'], entry

    rows, _ = case('missing_run', 'Rows 12 and 13 are fail/null between valid rows; one two-record missing event.',
                   'data_validity', [240_000_000, 260_000_000])
    for row in rows[12:14]:
        row.update(status='fail', positions_ref=None, fail_reason='source_tracking_unavailable')

    rows, _ = case('invalid_shape', 'Row 12 has 20 rather than 21 points; geometry must not bridge it.',
                   'data_validity', [240_000_000])
    rows[12]['positions_ref'].pop()

    rows, _ = case('status_conflict', 'Row 12 claims fail but retains a non-null payload.',
                   'data_validity', [240_000_000])
    rows[12]['status'] = 'fail'

    rows, _ = case('smooth_fast_motion', 'All 21 points translate 20 cm per 20 ms (10 m/s) at constant speed.',
                   'motion_continuity')
    for i, row in enumerate(rows):
        translate(row, i * .2)

    rows, _ = case('wrist_spike', 'Translate the whole hand 30 cm at row 12 and return at row 13.',
                   'motion_continuity', [240_000_000, 260_000_000])
    translate(rows[12], .3)

    rows, _ = case('wrist_step', 'Translate the whole hand 30 cm from row 12 onward; the preceding frame is not a hit.',
                   'motion_continuity', [240_000_000])
    for row in rows[12:]:
        translate(row, .3)

    rows, _ = case('thumb_flick', 'Rotate thumb points 2-4 by 90 degrees around point 1 at row 12; wrist and bone lengths stay fixed.',
                   'motion_continuity')
    points = np.asarray(rows[12]['positions_ref'])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    points[2:5] = (points[2:5] - points[1]) @ rotation.T + points[1]
    rows[12]['positions_ref'] = points.tolist()

    rows, _ = case('bone_jump', 'Move fingertip 8 by 8 cm at row 12; both entry and return length changes are candidates.',
                   'bone_stability', [240_000_000, 260_000_000])
    rows[12]['positions_ref'][8][0] += .08

    rows, _ = case('incomplete_bone_input', 'Remove point 8 at row 12; both affected adjacent comparisons are unknown.',
                   'bone_stability', unknown=[240_000_000, 260_000_000])
    rows[12]['positions_ref'].pop(8)

    for name, description, hits in [
        ('wrist_position_offset', 'A paired wrist has a 5 cm position offset only at row 12.', [240_000_000]),
        ('wrist_rotation_only', 'A paired wrist flips its rotation at row 12; all positions remain equal.', []),
        ('unmatched_timestamps', 'Every paired wrist timestamp is shifted by 1 ns; no exact-time comparison is possible.', []),
    ]:
        rows, entry = case(name, description, 'annotation_consistency', hits)
        entry['configuration'] = {'enable_wrist_consistency': True}
        wrist = copy.deepcopy(entry['inputs'][0])
        wrist['stream'].update(stream_id='wrist', schema_id='hand/wrist_pose@v1')
        for row in wrist['rows']:
            row['wrist_pose9'] = row.pop('positions_ref')[0] + [1., 0., 0., 0., 1., 0.]
        if name == 'wrist_position_offset':
            wrist['rows'][12]['wrist_pose9'][0] += .05
        elif name == 'wrist_rotation_only':
            wrist['rows'][12]['wrist_pose9'][3:] = [-1., 0., 0., 0., 1., 0.]
        else:
            for row in wrist['rows']:
                row['timestamp_ns'] += 1
            entry['required_unknown_timestamps_ns'] = [r['timestamp_ns'] for r in rows]
        entry['inputs'].append(wrist)
    return cases


def evaluate_case(case, config=None):
    policy = parameters({} if config is None else config)
    # Only the three declared legacy diagnostic controls opt in to check 4.
    policy['hand'].update(case.get('configuration', {}))
    schemas = registered_schemas()['schemas']
    profiles, validity = [], []
    for entry in case['inputs']:
        profile, checks = prepare_profile(entry['stream'], entry['rows'], schemas[entry['stream']['schema_id']])
        profile['provenance'] = entry.get('provenance')
        profiles.append(profile)
        validity.extend(checks)
    frames = evaluate_checks(profiles, validity, policy)
    events = [event for profile in profiles for event in profile['missing_events']]
    for profile in profiles:
        events.extend(motion_events(profile, [r for r in frames if r['category'] == 'motion_continuity'
                                             and r['input_stream_ids'] == [profile['stream']['stream_id']]]))
    focus = [r for r in frames if r['category'] == case['focus_category'] and 'landmarks' in r['input_stream_ids']]
    hits = [r['timestamp_ns'] for r in focus if r['label'] == 'true']
    unknown = {r['timestamp_ns'] for r in focus if r['label'] == 'unknown'}
    verified = hits == case['expected_hit_timestamps_ns'] and set(case['required_unknown_timestamps_ns']) <= unknown
    return {'case_id': case['case_id'], 'expectation_met': verified,
            'actual_hit_timestamps_ns': hits, 'frame_results': frames, 'event_results': events}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing results are never overwritten')
    args = parser.parse_args(argv)
    cases = make_cases()
    results = [evaluate_case(case) for case in cases]
    args.output.mkdir(parents=True, exist_ok=False)
    # JSON is portable, inspectable and contains no opaque generated binary input.
    for name, value in [('inputs.json', cases), ('config.json', parameters({})), ('results.json', results)]:
        (args.output/name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    summary = {'cases': len(cases), 'expectations_met': sum(r['expectation_met'] for r in results),
               'synthetic_controls_only': True, 'calibrates_real_thresholds': False}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary))
    return 0 if all(r['expectation_met'] for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
