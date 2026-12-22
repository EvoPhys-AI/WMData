"""Independent visual checks with one shared decode pass when pixels are needed."""
from __future__ import annotations

from wmdata_checks.model import CheckResult

FIELDS = {
    'rgb_near_black': 'near_black_exception', 'rgb_near_white': 'near_white_exception',
    'rgb_stripe': 'color_stripe_candidate', 'overexposure': 'overexposure_candidate',
    'pose_static': 'pose_static_candidate', 'image_static': 'image_static_candidate',
    'capture_gap': 'capture_gap_candidate', 'joint_static': 'joint_static_candidate',
    'image_pose_conflict': 'image_static_pose_moving_candidate',
}
IMAGE_TEMPORAL = {'image_static', 'joint_static', 'image_pose_conflict'}
POSE_TEMPORAL = {'pose_static', 'joint_static', 'image_pose_conflict'}
PIXELS = {'rgb_near_black', 'rgb_near_white', 'rgb_stripe', 'overexposure'} | IMAGE_TEMPORAL
CONFIG_KEYS = {
    'rgb_near_black': set(), 'rgb_near_white': set(),
    'rgb_stripe': {'stripe_cross_samples', 'stripe_true_score', 'stripe_review_score'},
    'overexposure': {'clip_channel_floor', 'clip_global_fraction', 'clip_local_enabled', 'clip_tile_fraction', 'clip_local_area_min', 'clip_grid'},
    'capture_gap': {'gap_factor', 'gap_floor_ms'},
}
for _name in IMAGE_TEMPORAL | POSE_TEMPORAL:
    CONFIG_KEYS[_name] = {'static_min_ms', 'continuity_floor_ms', 'gap_factor', 'gap_floor_ms'}
    if _name in IMAGE_TEMPORAL:
        CONFIG_KEYS[_name] |= {'analysis_max_side', 'image_mad_max', 'image_block_mad_max'}
    if _name in POSE_TEMPORAL:
        CONFIG_KEYS[_name] |= {'pose_rotation_deg_s', 'pose_translation_m_s', 'pose_streams'}


def parameters(operator_ids, config):
    """Reject unknown and irrelevant settings instead of silently dropping them."""
    if not isinstance(operator_ids, list) or not operator_ids or any(not isinstance(x, str) for x in operator_ids) or len(set(operator_ids)) != len(operator_ids) or set(operator_ids)-FIELDS.keys():
        raise ValueError('operator_ids must select distinct existing visual checks')
    if not isinstance(config, dict):
        raise ValueError('Vision config must be an object')
    allowed = {'stream_ids'} | set().union(*(CONFIG_KEYS[name] for name in operator_ids))
    unexpected = config.keys()-allowed
    if unexpected:
        raise ValueError('Unknown or irrelevant visual configuration: '+', '.join(sorted(unexpected)))
    from ._shared.parameters import parameters as legacy_parameters
    return legacy_parameters(config)


def evaluate_vision(reader, operator_ids: list[str], config: dict, *, backend='cpu'):
    """Return one independently bound result per selected check and RGB Stream."""
    c = parameters(operator_ids, config)
    if backend not in ('cpu', 'cuda'):
        raise ValueError('backend must be cpu or cuda')
    import numpy as np
    from wmdata_operator_support.package import rows_for
    from . import capture_gap, image_pose_conflict, joint_static, pose_static

    enabled = set(operator_ids)
    streams = [s for s in reader.streams if s['schema_id'] == 'rgb/frames@v1']
    selected = config.get('stream_ids')
    if selected is not None:
        if not isinstance(selected, list) or not selected or any(not isinstance(x, str) for x in selected) or len(set(selected)) != len(selected) or set(selected)-{s['stream_id'] for s in streams}:
            raise ValueError('stream_ids must name distinct existing RGB streams')
        streams = [s for s in streams if s['stream_id'] in selected]
    pose_selection = config.get('pose_streams', {})
    if not isinstance(pose_selection, dict) or set(pose_selection)-{s['stream_id'] for s in streams} or any(not isinstance(x, str) for x in pose_selection.values()):
        raise ValueError('pose_streams must map selected RGB IDs to pose Stream IDs')
    outputs, diagnostics = [], []
    for stream in streams:
        sid = stream['stream_id']
        metadata = rows_for(reader, stream)
        ts = [row['timestamp_ns'] for row in metadata]
        if any(type(t) is not int for t in ts) or any(b <= a for a,b in zip(ts,ts[1:])):
            raise ValueError('RGB timestamps must be strictly increasing integers')
        values = {name: ['unknown']*len(ts) for name in operator_ids}
        dt = np.diff(ts)
        gap_limit = max(c['gap_floor_ms']*1e6, float(np.median(dt))*c['gap_factor']) if len(dt) else 0
        continuity = max(c['continuity_floor_ms']*1e6, gap_limit)
        records = [dict(frame_index=i, timestamp_ns=t) for i,t in enumerate(ts)]
        poses = [None]*len(ts)
        pose_id = None
        pose_status = 'not_requested'
        if enabled & POSE_TEMPORAL:
            poses, speeds, pose_id, pose_status = pose_static.edges(reader, stream, ts, c, pose_selection.get(sid), backend=backend)
            for i in range(len(ts)):
                if i and not 0 < ts[i]-ts[i-1] <= continuity:
                    poses[i] = None
                records[i]['pose_speed'] = speeds[i]
        images = [None]*len(ts)
        if enabled & PIXELS:
            from .pixels import cpu_frames, cuda_frames
            frames = cuda_frames if backend == 'cuda' else cpu_frames
            old_shape = None
            seen = 0
            for i, flags, metrics, shape, scores in frames(reader, sid, c, enabled) if metadata else []:
                if type(i) is not int or i != seen or i >= len(ts):
                    raise ValueError('Decoder ownership/order mismatch')
                for name in enabled & {'rgb_near_black', 'rgb_near_white', 'rgb_stripe', 'overexposure'}:
                    values[name][i] = flags[FIELDS[name]]
                records[i].update(metrics)
                if enabled & IMAGE_TEMPORAL and i and scores is not None:
                    if 0 < ts[i]-ts[i-1] <= continuity and old_shape == shape:
                        images[i] = scores['mean'] <= c['image_mad_max'] and scores['local'] <= c['image_block_mad_max']
                        records[i].update(image_mad_before=scores['mean'], max_block_mad_before=scores['local'])
                old_shape = shape
                seen += 1
            if seen != len(ts):
                raise ValueError('Decoder did not return every registered frame; no partial results')
        intervals = []
        evidence = {'pose_static': poses, 'image_static': images}
        if 'joint_static' in enabled:
            evidence['joint_static'] = joint_static.edges(poses, images)
        if 'image_pose_conflict' in enabled:
            evidence['image_pose_conflict'] = image_pose_conflict.edges(poses, images)
        from ._shared.temporal import sustained_members
        for name in operator_ids:
            if name in evidence:
                values[name], spans = sustained_members(ts, evidence[name], c['static_min_ms'], FIELDS[name])
                intervals.extend(spans)
            elif name == 'capture_gap':
                values[name] = capture_gap.check(ts, stream['timestamp_origin'], gap_limit, backend=backend)
            outputs.append(CheckResult(name, stream, [dict(timestamp_ns=t, **{FIELDS[name]: v}) for t,v in zip(ts, values[name])], [pose_id] if pose_id and name in POSE_TEMPORAL else []))
        diagnostics.append(dict(stream_id=sid, operator_ids=list(operator_ids), backend=backend,
            pixel_execution=('nvdec_cuda' if backend == 'cuda' else 'cpu') if enabled & PIXELS else 'not_requested',
            selected_pose_execution=('cuda_fp64_with_cpu_boundary' if backend == 'cuda' else 'cpu') if enabled & POSE_TEMPORAL else 'not_requested',
            selected_capture_timestamp_execution=('cuda_int64' if backend == 'cuda' else 'cpu') if 'capture_gap' in enabled else 'not_requested',
            metadata_execution='cpu', parameters={key:c[key] for key in sorted(set().union(*(CONFIG_KEYS[name] for name in operator_ids))) if key in c}, pose_stream_id=pose_id, pose_status=pose_status, intervals=intervals, samples=records))
    return outputs, diagnostics
