FEATURES=frozenset(('rgb_extremes','rgb_scanlines','rgb_clipping','image_edges'))
from .preflight import decoder_capabilities,check_video_headers

def evaluate_frames(reader,stream_id,config,selected_features):
    selected=frozenset(selected_features)
    if not selected or selected-FEATURES:raise ValueError('unknown or empty CUDA pixel feature selection')
    if 'rgb_scanlines' in selected and 'rgb_extremes' not in selected:raise ValueError('rgb_scanlines requires rgb_extremes')
    if config['analysis_max_side']!=192:raise ValueError('CUDA image checks require analysis_max_side=192')
    check_video_headers(reader,stream_id,capabilities=decoder_capabilities)
    from .plan import FeaturePlan
    from .decode import CudaFrames
    evaluator=CudaFrames();evaluator.engine=FeaturePlan(config,selected)
    for index,flags,metrics,_,shape,scores in evaluator.image_frames(reader,stream_id):
        yield index,flags,metrics,shape,scores
