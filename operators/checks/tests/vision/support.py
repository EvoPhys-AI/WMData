from types import SimpleNamespace
import av
from wmdata_checks.vision._shared import cpu
from wmdata_checks.vision import rgb_near_black,rgb_near_white,rgb_stripe,overexposure,image_static
from wmdata_checks.vision._shared.parameters import parameters
from wmdata_checks.vision._shared.config import DETECTOR_CONFIG

def classify_video_frame(frame,config=DETECTOR_CONFIG,include_stripe=True):
    sample=cpu._analysis_array(frame,config['analysis_max_side'])
    m=cpu._screen_frame(sample,config,include_stripe=include_stripe)
    black=rgb_near_black.screen_label(m,config);white=rgb_near_white.screen_label(m,config)
    from wmdata_checks.vision.rgb_stripe.decision import screen_label
    stripe=screen_label(m,black,white,config) if include_stripe else 'unknown'
    if black=='unknown' or white=='unknown':
        audit=cpu._native_candidate_features(frame.to_ndarray(format='rgb24'),config)
        m.update(audit);black=rgb_near_black.refine(black,audit,config);white=rgb_near_white.refine(white,audit,config)
    labels=dict(near_black_exception=black,near_white_exception=white,color_stripe_exception=stripe)
    return SimpleNamespace(**labels,features=m,labels=lambda:labels)

def classify_frame(rgb,config=DETECTOR_CONFIG):
    return classify_video_frame(av.VideoFrame.from_ndarray(rgb,format='rgb24'),config)

def image_checks(frame,c):
    rgb=frame.to_ndarray(format='rgb24');decision=classify_video_frame(frame)
    stripe,sm=rgb_stripe.check(frame,rgb,c,dict(black=decision.near_black_exception,white=decision.near_white_exception,stripe=decision.color_stripe_exception))
    exposure,em=overexposure.check(rgb,c)
    flags=dict(near_black_exception=decision.near_black_exception,near_white_exception=decision.near_white_exception,color_stripe_candidate=stripe,overexposure_candidate=exposure)
    return flags,{**sm,**em},image_static.thumbnail(rgb,c)
