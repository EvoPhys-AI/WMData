import math
DEFAULTS = dict(analysis_max_side=192, image_mad_max=1.0, image_block_mad_max=4.0,
                static_min_ms=500.0, continuity_floor_ms=100.0, gap_factor=1.8, gap_floor_ms=50.0,
                pose_rotation_deg_s=1.0, pose_translation_m_s=0.005,
                # These physical tolerances define near-stationarity, not exact zero motion.
                # Review feedback: use 10% full-image area while ignoring local highlights; not a fitted accuracy optimum.
                clip_channel_floor=250, clip_global_fraction=0.10, clip_local_enabled=False, clip_tile_fraction=0.70,
                clip_local_area_min=0.02, clip_grid=8,
                # Preserve the scan axis; only average across the orthogonal direction.
                stripe_cross_samples=96, stripe_true_score=0.90, stripe_review_score=0.78,
                ffprobe_timeout_seconds=600.0, seed=0)


def parameters(config):
    allowed = {*DEFAULTS, 'stream_ids', 'quality_streams', 'pose_streams', '_runtime_dependencies'}
    if set(config)-allowed:
        raise ValueError('Unknown Vision v1 configuration keys')
    c = {**DEFAULTS, **{k:v for k,v in config.items() if k in DEFAULTS}}
    for k,v in c.items():
        if k=='clip_local_enabled':
            if type(v) is not bool:
                raise ValueError('clip_local_enabled must be boolean')
            continue
        if type(v) not in (int,float) or not math.isfinite(v) or v < (0 if k=='seed' else 1e-15):
            raise ValueError('Invalid finite parameter: '+k)
    for k in ('analysis_max_side','clip_channel_floor','clip_grid','stripe_cross_samples','seed'):
        if type(c[k]) is not int:
            raise ValueError(k+' must be integer')
    if c['analysis_max_side']<3 or c['stripe_cross_samples']<3 or c['clip_channel_floor']>255:
        raise ValueError('Invalid image dimensions or channel threshold')
    for k in ('clip_global_fraction','clip_tile_fraction','clip_local_area_min','stripe_true_score','stripe_review_score'):
        if not 0<c[k]<=1:
            raise ValueError('Invalid ratio: '+k)
    if c['stripe_review_score']>=c['stripe_true_score']:
        raise ValueError('Review threshold must be lower than positive threshold')
    return c

