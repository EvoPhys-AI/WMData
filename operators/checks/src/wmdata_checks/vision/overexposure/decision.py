def check(metrics,c):
    result=metrics['clipped_rgb_fraction']>=c['clip_global_fraction'] or (c['clip_local_enabled'] and metrics['clipped_rgb_fraction']>=c['clip_local_area_min'] and metrics['max_clipped_tile_fraction']>=c['clip_tile_fraction'])
    return str(bool(result)).lower()
