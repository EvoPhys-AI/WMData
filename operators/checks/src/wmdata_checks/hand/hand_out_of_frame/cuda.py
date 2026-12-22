"""FP64 CUDA visibility with CPU metadata binding and original Result assembly."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import cpu
from .geometry import validate_domain
from wmdata_operator_support.package import Result, rows_for
from wmdata_qc_review.common import CALIBRATION_MODELS, calibration_samples


PARAMETERS = ('fx', 'fy', 'cx', 'cy', 'xi', 'alpha', 'k0', 'k1', 'k2', 'k3', 'k4', 'k5',
              'p0', 'p1', 'p2', 's0', 's1', 's2', 's3')
MODELS = {'pinhole': 0, 'opencv_radtan5': 1, 'opencv_fisheye4': 2,
          'fisheye624': 3, 'double_sphere': 4}
REASONS = ('invalid_geometry', 'degenerate_hand', 'invalid_calibration',
           'singular_camera_point', 'fisheye_valid_domain_unavailable',
           'singular_camera_plane', 'projection_outside_calibrated_domain',
           'projection_domain_or_calibration_failure', 'near_image_boundary',
           'all_joints_outside', 'part_of_hand_outside', 'all_joints_inside',
           'hand_binding_missing_or_ambiguous', 'hand_unavailable_or_unsynchronized',
           'camera_pose_unavailable_or_unsynchronized', 'invalid_camera_pose',
           'calibration_unavailable', 'calibration_image_size_mismatch', 'invalid_center')


@lru_cache(maxsize=None)
def _module(device):
    import cupy as cp
    return cp.RawModule(code=Path(__file__).with_name('projection.cu').read_text(),
                        options=('--std=c++17', '--fmad=false'))


def match_timestamps(source, targets, max_delta_ns, *, active=False):
    """GPU binary search; nearest ties choose earlier and never skip invalid rows."""
    import cupy as cp
    source = cp.asarray(source, dtype=cp.int64)
    targets = cp.asarray(targets, dtype=cp.int64)
    result = cp.empty(len(targets), dtype=cp.int64)
    if len(targets):
        kernel = _module(cp.cuda.runtime.getDevice()).get_function('match_times')
        kernel(((len(targets) + 127) // 128,), (128,),
               (source, np.int32(len(source)), targets, np.int32(len(targets)),
                np.int64(max_delta_ns), np.int32(active), result))
    return result.get()


def _numeric(value, shape):
    # Malformed observations are unknown in the CPU contract, not fatal packages.
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.shape == shape else None


def _hand_arrays(rows, schema):
    count = cpu.HAND_SCHEMAS[schema]
    values = np.zeros((len(rows), 25, 9), dtype=np.float64)
    available = np.zeros(len(rows), dtype=np.int32)
    field = 'positions_ref' if count == 21 else 'joint_pose_ref'
    shape = (21, 3) if count == 21 else (25, 9)
    for i, row in enumerate(rows):
        if 'status' not in row or row['status'] != 'valid' or field not in row:
            continue
        array = _numeric(row[field], shape)
        if array is not None:
            values[i, :count, :shape[1]] = array
            available[i] = 1
    return values, available, count


def _pose_arrays(rows):
    values = np.zeros((len(rows), 9), dtype=np.float64)
    states = np.zeros(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        if 'status' not in row or row['status'] != 'valid':
            continue
        array = _numeric(row['pose9'], (9,)) if 'pose9' in row else None
        states[i] = 2 if array is None else 1
        if array is not None:
            values[i] = array
    return values, states


def _run(hands, info, poses, calibrations, domains, margin, *, transform, evaluation):
    import cupy as cp
    count = len(hands)
    if not count:
        return []
    parameters = np.full((count, len(PARAMETERS)), np.nan, dtype=np.float64)
    models = np.zeros(count, dtype=np.int32)
    masks = np.zeros(count, dtype=np.int32)
    sizes = np.zeros((count, 2), dtype=np.int32)
    domain_values = np.zeros((count, 4), dtype=np.float64)
    domain_flags = np.zeros(count, dtype=np.int32)
    for i, (cal, domain) in enumerate(zip(calibrations, domains)):
        domain = validate_domain(domain)
        if cal is None:
            continue
        models[i] = MODELS[cal.model]
        sizes[i] = cal.width, cal.height
        for j, name in enumerate(PARAMETERS):
            if name in cal.parameters:
                parameters[i, j] = cal.parameters[name]
        masks[i] = sum(1 << PARAMETERS.index(name) for name in CALIBRATION_MODELS[cal.schema_id][1])
        if 'valid_radius_px' in domain:
            domain_flags[i] |= 1
            domain_values[i, 0] = domain['valid_radius_px']
        if 'max_solid_angle_rad' in domain:
            domain_flags[i] |= 2
            domain_values[i, 1] = domain['max_solid_angle_rad']
        domain_values[i, 2:] = domain['valid_center_px'] if 'valid_center_px' in domain else parameters[i, 2:4]
    pixels = cp.empty((count, 25, 2), dtype=cp.float64)
    reasons = cp.empty(count, dtype=cp.int32)
    stages = cp.empty(count, dtype=cp.int32)
    counts = cp.empty((count, 6), dtype=cp.int32)
    metrics = cp.empty((count, 3), dtype=cp.float64)
    inputs = [cp.asarray(value) for value in (hands, info, poses, models, parameters,
                                             masks, sizes, domain_values, domain_flags)]
    kernel = _module(cp.cuda.runtime.getDevice()).get_function('visibility')
    kernel(((count + 63) // 64,), (64,),
           (*inputs, np.int32(count), np.float64(margin), np.int32(transform),
            np.int32(evaluation), pixels, reasons, stages, counts, metrics))
    pixels, reasons, stages, counts, metrics = [value.get() for value in (pixels, reasons, stages, counts, metrics)]
    pixel_rows = pixels.tolist()
    finite_rows = np.isfinite(pixels).all(axis=2).tolist()
    result = []
    for i, (reason, stage) in enumerate(zip(reasons, stages)):
        if reason == 18:
            raise ValueError('valid_center_px must be finite [x,y]')
        check = {'label': 'true' if reason in (9, 10) else 'false' if reason == 11 else 'unknown',
                 'reason': REASONS[reason], 'metrics': {}, 'pixels': None}
        if stage:
            check['pixels'] = [point if finite else None for point, finite in
                               zip(pixel_rows[i][:info[i, 0]], finite_rows[i])]
        if stage >= 2:
            cal, domain = calibrations[i], domains[i]
            check['metrics'] = {
                'joint_count': int(counts[i, 0]), 'finite_projection_count': int(counts[i, 1]),
                'margin_px': float(metrics[i, 0]), 'rect_outside_count': int(counts[i, 2]),
                'minimum_rect_distance_px': float(metrics[i, 1]) if counts[i, 1] else None,
                'max_ray_angle_rad': float(metrics[i, 2]), 'camera_model': cal.model,
                'domain_source': domain['source'] if domain and 'source' in domain else None,
            }
        if stage in (3, 4):
            check['metrics']['outside_model_count'] = int(counts[i, 3])
        if stage == 4:
            check['metrics'].update(outside_count=int(counts[i, 4]), far_outside_count=int(counts[i, 5]))
        result.append(check)
    return result


def classify_batch(points, calibrations, margin_ratio=0.01, domains=None, *, poses=None):
    """GPU counterpart of classify_points; optional pose9 transforms reference points."""
    if not np.isfinite(margin_ratio) or not 0 <= margin_ratio < .25:
        raise ValueError('border_margin_ratio must be finite in [0, 0.25)')
    count = len(points)
    assert len(calibrations) == count
    domains = [None] * count if domains is None else domains
    assert len(domains) == count
    hands = np.zeros((count, 25, 9), dtype=np.float64)
    info = np.ones((count, 7), dtype=np.int32)
    pose_values = np.zeros((count, 9), dtype=np.float64)
    for i, (value, cal) in enumerate(zip(points, calibrations)):
        array = np.asarray(value, dtype=np.float64)
        valid = array.ndim == 2 and array.shape[1] == 3 and len(array) in (21, 25)
        info[i, 0] = len(array) if valid else 0
        info[i, 6] = cal.status == 'valid'
        if valid:
            hands[i, :len(array), :3] = array
        if poses is not None:
            array = _numeric(poses[i], (9,))
            info[i, 3] = 2 if array is None else 1
            if array is not None:
                pose_values[i] = array
    return _run(hands, info, pose_values, calibrations, domains, margin_ratio,
                transform=poses is not None, evaluation=False)


def _read_stream(reader, stream, cache):
    if stream is None:
        return []
    key = stream['stream_id']
    if key in cache:
        return cache[key]
    if stream['modality'] != 'camera_calibration':
        cache[key] = rows_for(reader, stream)
        return cache[key]
    extents = [e for e in reader.extents if e['stream_id'] == key]
    types = {reader.files_by_id[str(e['file_id'])]['content_type'] for e in extents}
    if len(types) != 1:
        raise ValueError('calibration requires one registered content type')
    raw = reader.component(key, types.pop()).to_pylist()
    if len(raw) != stream['sample_count']:
        raise ValueError('calibration sample count mismatch')
    unique = []
    for row in raw:
        t = row['timestamp_ns'] if 'timestamp_ns' in row else None
        if type(t) is not int or t < 0 or (unique and t < unique[-1]['timestamp_ns']):
            raise ValueError('calibration timestamps must be nonnegative and nondecreasing')
        if unique and t == unique[-1]['timestamp_ns']:
            if row != unique[-1]:
                raise ValueError('conflicting calibration events at the same timestamp')
        else:
            unique.append(row)
    cache[key] = unique
    return unique


def evaluate(reader, config):
    """Preserve CPU visibility bindings, three-state labels and diagnostic records."""
    p = cpu.parameters(config)
    targets = [s for s in reader.streams if s['schema_id'] == 'rgb/frames@v1']
    if (set(p['bindings']) | set(p['camera_domains'])) - {s['stream_id'] for s in targets}:
        raise ValueError('configuration names a nonexistent RGB target')
    cache, packed_hands = {}, {}
    provenance = {row['provenance_id']: row for row in reader.provenance}
    results, diagnostics = [], []
    for rgb in targets:
        selected = cpu._bindings(reader, rgb, p)
        inputs = {role: _read_stream(reader, stream, cache) for role, stream in selected.items()}
        frames = _read_stream(reader, rgb, cache)
        times = np.asarray([row['timestamp_ns'] for row in frames], dtype=np.int64)
        matches = {role: match_timestamps(np.asarray([row['timestamp_ns'] for row in rows], dtype=np.int64),
                                          times, p['max_time_delta_ns'])
                   for role, rows in inputs.items() if role != 'calibration'}
        cal_stream = selected['calibration']
        calibrations = calibration_samples(cal_stream['schema_id'], inputs['calibration']) if cal_stream else []
        cal_indices = match_timestamps(np.asarray([c.timestamp_ns for c in calibrations], dtype=np.int64),
                                       times, 0, active=True)
        sizes = {(extent['file']['video_width'], extent['file']['video_height'])
                 for extent in reader.video_extents(rgb['stream_id'])}
        pose_values, pose_states = _pose_arrays(inputs['pose'])
        cases = len(frames) * 2
        hands = np.zeros((cases, 25, 9), dtype=np.float64)
        info = np.zeros((cases, 7), dtype=np.int32)
        poses = np.zeros((cases, 9), dtype=np.float64)
        active_cal, domains = [], []
        domain = p['camera_domains'][rgb['stream_id']] if rgb['stream_id'] in p['camera_domains'] else None
        for frame_index in range(len(frames)):
            cal_index, pose_index = int(cal_indices[frame_index]), int(matches['pose'][frame_index])
            cal = calibrations[cal_index] if cal_index >= 0 else None
            for side_index, side in enumerate(('left', 'right')):
                i = frame_index * 2 + side_index
                stream = selected[side]
                hand_index = int(matches[side][frame_index])
                info[i, 1] = stream is not None
                if stream is not None:
                    key = stream['stream_id']
                    if key not in packed_hands:
                        packed_hands[key] = _hand_arrays(inputs[side], stream['schema_id'])
                    values, available, joint_count = packed_hands[key]
                    info[i, 0] = joint_count
                    if hand_index >= 0:
                        hands[i] = values[hand_index]
                        info[i, 2] = available[hand_index]
                if pose_index >= 0:
                    poses[i] = pose_values[pose_index]
                    info[i, 3] = pose_states[pose_index]
                info[i, 4] = cal is not None and cal.status == 'valid'
                info[i, 5] = cal is not None and sizes == {(cal.width, cal.height)}
                info[i, 6] = cal is not None and cal.status == 'valid'
                active_cal.append(cal)
                domains.append(domain)
        checks = _run(hands, info, poses, active_cal, domains, p['border_margin_ratio'],
                      transform=True, evaluation=True)
        output = []
        for frame_index, frame in enumerate(frames):
            row = {'timestamp_ns': frame['timestamp_ns']}
            for side_index, side in enumerate(('left', 'right')):
                i = frame_index * 2 + side_index
                check, stream, cal = checks[i], selected[side], active_cal[i]
                hand_index, pose_index = int(matches[side][frame_index]), int(matches['pose'][frame_index])
                hand = inputs[side][hand_index] if hand_index >= 0 else None
                pose = inputs['pose'][pose_index] if pose_index >= 0 else None
                row[f'{side}_hand_out_of_frame'] = check['label']
                diagnostics.append({
                    'operator': cpu.METHOD_ID, 'dataset_id': reader.dataset['dataset_id'],
                    'rgb_stream_id': rgb['stream_id'], 'frame_index': frame_index,
                    'timestamp_ns': frame['timestamp_ns'], 'side': side,
                    'hand_stream_id': stream['stream_id'] if stream else None,
                    'hand_method_id': provenance[stream['provenance_id']]['method_id'] if stream else None,
                    'hand_origin': provenance[stream['provenance_id']]['origin'] if stream else None,
                    'hand_timestamp_ns': hand['timestamp_ns'] if hand else None,
                    'hand_time_delta_ns': hand['timestamp_ns'] - frame['timestamp_ns'] if hand else None,
                    'pose_timestamp_ns': pose['timestamp_ns'] if pose else None,
                    'calibration_timestamp_ns': cal.timestamp_ns if cal else None,
                    'image_size': [cal.width, cal.height] if cal else None,
                    'bindings': {role: value['stream_id'] if value else None for role, value in selected.items()},
                    'occlusion_status': 'not_assessed', 'annotation_accuracy': 'not_assessed',
                    'review_status': 'requires_image_review', **check})
            output.append(row)
        results.append(Result(rgb, output, [stream['stream_id'] for stream in selected.values() if stream]))
    return results, diagnostics
