from functools import lru_cache
import cupy as cp
import numpy as np
from .._shared.cuda.arithmetic import double
@lru_cache(maxsize=None)
def exposure_areas(width,height,grid):
    xs=np.linspace(0,width,min(grid,width)+1,dtype=int)
    ys=np.linspace(0,height,min(grid,height)+1,dtype=int)
    return cp.asarray(np.diff(ys)[:,None]*np.diff(xs)[None,:])

def values(image,kernels,c):
    height,width=image.shape[:2]
    counts=kernels.exposure_counts(image,c['clip_channel_floor'],c['clip_grid'])
    areas=exposure_areas(width,height,c['clip_grid']); fractions=counts/areas
    return {'clipped_rgb_fraction':double(counts.sum())/(height*width),
            'clipped_tile_area_fraction':double(cp.where(fractions>=c['clip_tile_fraction'],areas,0).sum())/(height*width),
            'max_clipped_tile_fraction':fractions.max()}
