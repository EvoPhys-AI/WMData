"""Opt-in numerical checks for per-operator CUDA kernels, independent of NVDEC."""
import os
import av
import numpy as np
import pytest

pytestmark=pytest.mark.skipif(os.environ.get('WMDATA_RUN_CUDA')!='1',reason='requires an idle CUDA device')

@pytest.mark.parametrize('size',[(194,146),(256,192),(320,240),(382,286),(384,288),(1920,1080)])
@pytest.mark.parametrize('kind',['black','white','scanline','noise','partial_clip'])
def test_captured_pixel_features_match_cpu(kind,size):
    import cupy as cp
    from wmdata_checks.vision._shared.cuda.plan import FeaturePlan
    from wmdata_checks.vision._shared.cuda.selected import FEATURES
    from wmdata_checks.vision._shared.cuda.batch_graph import BatchImageGraph
    from wmdata_checks.vision._shared.parameters import parameters
    from .support import image_checks
    width,height=size
    rgb=np.full((height,width,3),100,dtype=np.uint8)
    if kind=='black':rgb[:]=0
    elif kind=='white':rgb[:]=255
    elif kind=='scanline':rgb[:]=np.repeat((((np.arange(height)//2)%2)*255).astype(np.uint8)[:,None,None],width,axis=1)
    elif kind=='noise':rgb=np.random.default_rng(23).integers(0,256,rgb.shape,dtype=np.uint8)
    else:rgb[:height//2,:width//2]=255
    frame=av.VideoFrame.from_ndarray(rgb,format='rgb24').reformat(format='yuv420p')
    nv12=cp.asarray(frame.to_ndarray(format='nv12'))
    c=parameters({});engine=FeaturePlan(c,FEATURES)
    graph=BatchImageGraph(engine,nv12,width,height,8)
    actual=graph([nv12]*3)
    expected,metrics,thumbnail=image_checks(frame,c)
    for flags,m,shape,scores in actual:
        assert flags==expected
        assert shape==thumbnail.shape
        for key in ('native_scanline_score','clipped_rgb_fraction','max_clipped_tile_fraction'):
            assert m[key]==pytest.approx(metrics[key],abs=1e-4,rel=1e-5)
    assert actual[1][3]==dict(mean=0.,local=0.)
    assert actual[2][3]==dict(mean=0.,local=0.)
