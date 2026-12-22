"""Backend adapters produce frame evidence; duration and pose logic stay shared."""
from __future__ import annotations


def cpu_frames(reader, stream_id, config, enabled):
    import numpy as np
    from ._shared import cpu as baseline
    from . import IMAGE_TEMPORAL, FIELDS
    from . import overexposure, rgb_near_black, rgb_near_white, rgb_stripe, image_static

    previous = None
    for index, frame in reader.iter_video_frames(stream_id):
        rgb, decision, scores, shape = None, None, None, None
        flags, metrics = {}, {}
        if enabled & ({'rgb_stripe', 'overexposure'} | IMAGE_TEMPORAL):
            rgb = frame.to_ndarray(format='rgb24')
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 3:
                raise ValueError('Expected uint8 RGB [H,W,3]')
        if enabled & {'rgb_near_black', 'rgb_near_white', 'rgb_stripe'}:
            sample=baseline._analysis_array(frame,192)
            evidence=baseline._screen_frame(sample,include_stripe='rgb_stripe' in enabled)
            black=rgb_near_black.check(evidence); white=rgb_near_white.check(evidence)
            audit=None
            if black=='unknown' or white=='unknown':
                audit=baseline._native_candidate_features(frame.to_ndarray(format='rgb24'),baseline.DETECTOR_CONFIG)
            from .rgb_stripe.decision import screen_label
            stripe=screen_label(evidence,black,white)
            black=rgb_near_black.check(evidence,audit); white=rgb_near_white.check(evidence,audit)
            decision=dict(black=black,white=white,stripe=stripe)
        for name, module in [('rgb_near_black', rgb_near_black), ('rgb_near_white', rgb_near_white)]:
            if name in enabled:
                flags[FIELDS[name]] = decision['black' if name=='rgb_near_black' else 'white']
        if 'rgb_stripe' in enabled:
            flags[FIELDS['rgb_stripe']], evidence = rgb_stripe.check(frame, rgb, config, decision)
            metrics.update(evidence)
        if 'overexposure' in enabled:
            flags[FIELDS['overexposure']], evidence = overexposure.check(rgb, config)
            metrics.update(evidence)
        if enabled & IMAGE_TEMPORAL:
            current = image_static.thumbnail(rgb, config)
            shape = current.shape
            if previous is not None and previous.shape == shape:
                _, evidence = image_static.edge(previous, current, config)
                scores = {'mean': evidence['image_mad_before'], 'local': evidence['max_block_mad_before']}
            previous = current
        yield index, flags, metrics, shape, scores


def cuda_frames(reader, stream_id, config, enabled):
    """Reuse NVDEC and CUDA graphs; create temporal graph state per RGB stream."""
    from wmdata_checks.catalog import CHECKS
    from ._shared.cuda.selected import evaluate_frames, FEATURES
    selected = set().union(*(CHECKS[name].features for name in enabled)) & FEATURES
    yield from evaluate_frames(reader, stream_id, config, selected)
