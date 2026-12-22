"""Publish camera-specific boundary candidates without rewriting source samples."""
from __future__ import annotations

from bisect import bisect_right
import math
import numpy as np

from wmdata_operator_support.package import Result, rows_for
from wmdata_qc_review.common import (calibration_samples, pose9_to_matrix,
                                   transform_reference_to_camera)
from .geometry import nearest_row, classify_points, validate_domain

METHOD_ID = 'evophys/hand_visibility@v1'
HAND_SCHEMAS = {'hand/landmarks21@v1': 21, 'hand/joint_poses25@v1': 25}


def parameters(config):
    if not isinstance(config, dict) or set(config) - {'visibility', 'ffprobe_timeout_seconds'}:
        raise ValueError('unknown visibility configuration fields')
    p = {'max_time_delta_ns': 20_000_000, 'border_margin_ratio': 0.01,
         'bindings': {}, 'camera_domains': {}}
    raw = config.get('visibility', {})
    if not isinstance(raw, dict) or set(raw) - set(p):
        raise ValueError('unknown visibility parameters')
    p.update(raw)
    if type(p['max_time_delta_ns']) is not int or not 0 <= p['max_time_delta_ns'] <= 1_000_000_000:
        raise ValueError('max_time_delta_ns must be integer in [0, 1 second]')
    if (isinstance(p['border_margin_ratio'], bool) or not isinstance(p['border_margin_ratio'], (int, float))
            or not math.isfinite(p['border_margin_ratio']) or not 0 <= p['border_margin_ratio'] < 0.25):
        raise ValueError('border_margin_ratio must be finite in [0, 0.25)')
    if not isinstance(p['bindings'], dict) or not isinstance(p['camera_domains'], dict):
        raise ValueError('bindings and camera_domains must be objects keyed by RGB stream ID')
    # Reject mistyped domain settings even when missing hands prevent projection.
    for domain in p['camera_domains'].values():
        validate_domain(domain)
    timeout = config.get('ffprobe_timeout_seconds', 600.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('ffprobe_timeout_seconds must be finite and positive')
    return p


def _bindings(reader, rgb, p):
    manual = p['bindings'].get(rgb['stream_id'], {})
    if not isinstance(manual, dict) or set(manual) - {'left', 'right', 'pose', 'calibration'}:
        raise ValueError('RGB binding supports only left, right, pose and calibration')
    same = [s for s in reader.streams if s['trajectory_index'] == rgb['trajectory_index']]
    choices = {
        'left': [s for s in same if s['schema_id'] in HAND_SCHEMAS and s['side'] == 'left'],
        'right': [s for s in same if s['schema_id'] in HAND_SCHEMAS and s['side'] == 'right'],
        'pose': [s for s in same if s['schema_id'] == 'camera_pose/pose9@v1'
                 and s['camera_frame_id'] == rgb['camera_frame_id']],
        'calibration': [s for s in same if s['schema_id'].startswith('camera_calibration/')
                        and s['camera_frame_id'] == rgb['camera_frame_id']
                        and s['pixel_domain_id'] == rgb['pixel_domain_id']],
    }
    selected = {}
    for role, candidates in choices.items():
        if role in manual:
            match = [s for s in candidates if s['stream_id'] == manual[role]]
            if len(match) != 1:
                raise ValueError(f'invalid {role} binding for {rgb["stream_id"]}: wrong schema, side, trajectory or camera')
            selected[role] = match[0]
        else:
            selected[role] = candidates[0] if len(candidates) == 1 else None
    return selected


def _hand_points(row, schema):
    if row is None or row.get('status') != 'valid':
        return None
    try:
        if schema == 'hand/landmarks21@v1':
            points = np.asarray(row['positions_ref'], dtype=np.float64)
        else:
            poses = np.asarray(row['joint_pose_ref'], dtype=np.float64)
            if poses.shape != (25, 9) or not np.isfinite(poses).all():
                return None
            points = poses[:, :3]
        return points if points.shape == (HAND_SCHEMAS[schema], 3) and np.isfinite(points).all() else None
    except (TypeError, ValueError, KeyError):
        return None


def evaluate(reader, config):
    p = parameters(config)
    targets = [s for s in reader.streams if s['schema_id'] == 'rgb/frames@v1']
    target_ids = {s['stream_id'] for s in targets}
    if (set(p['bindings']) | set(p['camera_domains'])) - target_ids:
        raise ValueError('configuration names a nonexistent RGB target')
    cached = {}
    def read(stream):
        if stream is None:
            return []
        key = stream['stream_id']
        if key not in cached:
            if stream['modality'] == 'camera_calibration':
                # Core permits nondecreasing effective-from calibration events.
                # Legacy Fisheye624 packages may repeat an identical t=0 anchor. Collapse only
                # identical events in memory; conflicting same-time events fail.
                extents = [e for e in reader.extents if e['stream_id'] == key]
                types = {reader.files_by_id[str(e['file_id'])]['content_type'] for e in extents}
                if len(types) != 1:
                    raise ValueError('calibration requires one registered content type')
                raw = reader.component(key, types.pop()).to_pylist()
                if len(raw) != stream['sample_count']:
                    raise ValueError('calibration sample count mismatch')
                unique = []
                for row in raw:
                    t = row.get('timestamp_ns')
                    if type(t) is not int or t < 0 or (unique and t < unique[-1]['timestamp_ns']):
                        raise ValueError('calibration timestamps must be nonnegative and nondecreasing')
                    if unique and t == unique[-1]['timestamp_ns']:
                        if row != unique[-1]:
                            raise ValueError('conflicting calibration events at the same timestamp')
                    else:
                        unique.append(row)
                cached[key] = unique
            else:
                cached[key] = rows_for(reader, stream)
        return cached[key]
    results, diagnostics = [], []
    prov = {x['provenance_id']: x for x in reader.provenance}
    for rgb in targets:
        selected = _bindings(reader, rgb, p)
        inputs = {k: read(s) for k, s in selected.items()}
        cal = selected['calibration']
        calibrations = calibration_samples(cal['schema_id'], inputs['calibration']) if cal else []
        cal_times = [c.timestamp_ns for c in calibrations]
        rgb_sizes = {(e['file']['video_width'], e['file']['video_height'])
                     for e in reader.video_extents(rgb['stream_id'])}
        output_rows = []
        for frame_index, frame in enumerate(read(rgb)):
            t = frame['timestamp_ns']
            row = {'timestamp_ns': t}
            ci = bisect_right(cal_times, t) - 1
            active_cal = calibrations[ci] if ci >= 0 else None
            pose = nearest_row(inputs['pose'], t, p['max_time_delta_ns'])
            matrix, pose_reason = None, 'camera_pose_unavailable_or_unsynchronized'
            if pose is not None and pose.get('status') == 'valid':
                try:
                    matrix = pose9_to_matrix(pose['pose9'])
                except (KeyError, TypeError, ValueError):
                    pose_reason = 'invalid_camera_pose'
            for side in ('left', 'right'):
                hand_stream = selected[side]
                hand = nearest_row(inputs[side], t, p['max_time_delta_ns'])
                check = {'label': 'unknown', 'reason': 'hand_binding_missing_or_ambiguous', 'metrics': {}, 'pixels': None}
                if hand_stream:
                    points = _hand_points(hand, hand_stream['schema_id'])
                    if points is None:
                        check['reason'] = 'hand_unavailable_or_unsynchronized'
                    elif matrix is None:
                        check['reason'] = pose_reason
                    elif active_cal is None or active_cal.status != 'valid':
                        check['reason'] = 'calibration_unavailable'
                    elif rgb_sizes != {(active_cal.width, active_cal.height)}:
                        check['reason'] = 'calibration_image_size_mismatch'
                    else:
                        check = classify_points(transform_reference_to_camera(points, matrix), active_cal,
                                                p['border_margin_ratio'], p['camera_domains'].get(rgb['stream_id']))
                row[f'{side}_hand_out_of_frame'] = check['label']
                diagnostics.append({
                    'operator': METHOD_ID, 'dataset_id': reader.dataset['dataset_id'],
                    'rgb_stream_id': rgb['stream_id'], 'frame_index': frame_index,
                    'timestamp_ns': t, 'side': side,
                    'hand_stream_id': hand_stream['stream_id'] if hand_stream else None,
                    'hand_method_id': prov[hand_stream['provenance_id']]['method_id'] if hand_stream else None,
                    'hand_origin': prov[hand_stream['provenance_id']]['origin'] if hand_stream else None,
                    'hand_timestamp_ns': hand['timestamp_ns'] if hand else None,
                    'hand_time_delta_ns': hand['timestamp_ns'] - t if hand else None,
                    'pose_timestamp_ns': pose['timestamp_ns'] if pose else None,
                    'calibration_timestamp_ns': active_cal.timestamp_ns if active_cal else None,
                    'image_size': [active_cal.width, active_cal.height] if active_cal else None,
                    'bindings': {k: s['stream_id'] if s else None for k, s in selected.items()},
                    'occlusion_status': 'not_assessed', 'annotation_accuracy': 'not_assessed',
                    'review_status': 'requires_image_review', **check})
            output_rows.append(row)
        results.append(Result(rgb, output_rows, [s['stream_id'] for s in selected.values() if s]))
    return results, diagnostics

