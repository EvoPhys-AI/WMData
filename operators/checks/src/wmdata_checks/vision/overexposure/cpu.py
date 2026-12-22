"""Native-resolution clipped-pixel area check."""
import numpy as np


def check(rgb, config):
    mask = np.min(rgb, axis=2) >= config['clip_channel_floor']
    fraction = float(mask.mean())
    ys = np.linspace(0, rgb.shape[0], min(config['clip_grid'], rgb.shape[0])+1, dtype=int)
    xs = np.linspace(0, rgb.shape[1], min(config['clip_grid'], rgb.shape[1])+1, dtype=int)
    tiles = [mask[a:b, d:e] for a,b in zip(ys,ys[1:]) for d,e in zip(xs,xs[1:])]
    peak = max(float(tile.mean()) for tile in tiles)
    result = fraction >= config['clip_global_fraction'] or (config['clip_local_enabled'] and fraction >= config['clip_local_area_min'] and peak >= config['clip_tile_fraction'])
    return str(bool(result)).lower(), {'clipped_rgb_fraction': fraction, 'max_clipped_tile_fraction': peak}
