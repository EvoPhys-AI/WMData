"""Cheap backend preflight and runtime evidence, separate from label contracts."""
from __future__ import annotations

import importlib.metadata
import sys


def layout(plan):
    from .catalog import CHECKS
    from .vision import PIXELS, POSE_TEMPORAL
    ids = set(plan['operators'])
    pixels = ids & PIXELS
    hands = {name for name in ids if CHECKS[name].domain == 'hand'}
    poses = ids & POSE_TEMPORAL
    gaps = 'capture_gap' in ids
    cuda = plan['backend'] == 'cuda'
    evidence = {'backend': plan['backend'], 'metadata': 'cpu',
        'pixels': ('nvdec_cuda' if cuda else 'cpu') if pixels else 'not_requested',
        'hand_geometry': ('cuda_fp64' if cuda else 'cpu') if hands else 'not_requested'}
    if any(CHECKS[name].domain == 'pose' for name in ids):
        evidence['pose_series'] = 'cpu'  # No CUDA path yet, on either backend.
    if cuda and poses:
        evidence['pose_geometry'] = 'cuda_fp64_with_cpu_boundary'
    if cuda and gaps:
        evidence['capture_timestamps'] = 'cuda_int64'
    if cuda and pixels:
        features = {'rgb_extremes', 'rgb_scanlines', 'rgb_clipping', 'image_edges'}
        selected = set().union(*(CHECKS[name].features for name in pixels)) & features
        evidence.update(pixel_features=sorted(selected), image_mode='graph_batch',
            frame_batch_size=8)
    return evidence


def validate_record(record, plan):
    """Check runtime record structure and selected execution, not historical hardware identity."""
    expected = layout(plan)
    if not isinstance(record, dict) or any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('execution record differs from selected backend/features')
    fields = {'python': str}
    if plan['backend'] == 'cuda' and any(expected.get(key, 'not_requested') != 'not_requested' for key in ('pixels', 'hand_geometry', 'pose_geometry', 'capture_timestamps')):
        fields.update(cupy=str, cuda_runtime=int, cuda_driver=int, gpu=str, logical_device=int)
        if expected['pixels'] != 'not_requested': fields['PyNvVideoCodec'] = str
    if set(record) != set(expected) | set(fields) or any(type(record.get(k)) is not t for k, t in fields.items()):
        raise ValueError('execution runtime fingerprint is missing or malformed')
    if any(not record[k] for k, t in fields.items() if t is str):
        raise ValueError('execution runtime fingerprint has empty identity fields')
    if 'logical_device' in fields and (record['logical_device'] != 0 or record['cuda_runtime'] <= 0 or record['cuda_driver'] <= 0):
        raise ValueError('execution CUDA device/runtime identity is invalid')


def preflight(reader, plan):
    from .catalog import CHECKS
    from .vision import parameters
    evidence = {**layout(plan), 'python': sys.version.split()[0]}
    if plan['backend'] == 'cpu' or all(evidence.get(key, 'not_requested') == 'not_requested' for key in ('pixels', 'hand_geometry', 'pose_geometry', 'capture_timestamps')):
        return evidence
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1 or cp.cuda.runtime.getDevice() != 0:
            raise ValueError('CUDA checks require logical cuda:0; select an idle GPU with CUDA_VISIBLE_DEVICES')
        device = cp.cuda.runtime.getDeviceProperties(0)
        name = device['name']
        evidence.update(cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver=cp.cuda.runtime.driverGetVersion(), gpu=name.decode() if isinstance(name, bytes) else name,
            logical_device=0)
        if evidence['pixels'] != 'not_requested':
            import PyNvVideoCodec  # noqa: F401
            from .vision._shared.cuda.preflight import check_video_headers, decoder_capabilities
            config = parameters([name for name in plan['operators'] if CHECKS[name].domain == 'vision'], plan['vision'])
            if config['analysis_max_side'] != 192:
                raise ValueError('CUDA image checks require analysis_max_side=192')
            selected = plan['vision'].get('stream_ids')
            for stream in reader.streams:
                if stream['schema_id'] == 'rgb/frames@v1' and (selected is None or stream['stream_id'] in selected):
                    check_video_headers(reader, stream['stream_id'], capabilities=decoder_capabilities)
            evidence['PyNvVideoCodec'] = importlib.metadata.version('PyNvVideoCodec')
        if evidence['hand_geometry'] != 'not_requested':
            from .hand.hand_unavailable.cuda import prepare_profile  # noqa: F401
    except ImportError as exc:
        raise ValueError('CUDA dependencies are unavailable; install wmdata-checks[gpu] in Python 3.12+; no CPU fallback') from exc
    return evidence
