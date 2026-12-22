import cupy as cp
from .ops import ImageKernels
from .arithmetic import host_values
from .extrema import ExtremaEvidence
from ..config import DETECTOR_CONFIG
from ...rgb_near_black.decision import screen_label as black_label,refine as black_refine
from ...rgb_near_white.decision import screen_label as white_label,refine as white_refine
from ...rgb_stripe.decision import screen_label as stripe_label,finish_label
from ...overexposure.decision import check as exposure_label

class FeaturePlan(ExtremaEvidence):
    def __init__(self,config,selected):
        from ...rgb_stripe.chromatic_finish import ChromaticFinish
        self.chromatic_finish=ChromaticFinish()
        self.kernels=ImageKernels(); self.rgb_config=DETECTOR_CONFIG;self.vision_config=config;self.selected=selected

    def screen_values(self,image):
        if 'rgb_extremes' not in self.selected: return {}
        metrics=super().screen_values(image)
        if 'rgb_scanlines' in self.selected:
            from ...rgb_stripe.cuda import screen_values
            metrics.update(screen_values(image,self.kernels,self.rgb_config,self.chromatic_finish))
        return metrics

    def native_values(self,image):
        from ...rgb_stripe.cuda import native_values
        from ...overexposure.cuda import values
        from ...image_static.cuda import thumbnail
        m={}
        if 'rgb_scanlines' in self.selected: m.update(native_values(image,self.kernels,self.vision_config,self.rgb_config))
        if 'rgb_clipping' in self.selected: m.update(values(image,self.kernels,self.vision_config))
        thumb=thumbnail(image,self.kernels,self.vision_config) if 'image_edges' in self.selected else image[:3,:3]
        return m,thumb

    def screen_labels(self,m):
        if 'rgb_extremes' not in self.selected: return {}
        return {'near_black_exception':black_label(m),'near_white_exception':white_label(m)}

    def finish_labels(self,image,base,metrics,thumbnail):
        flags=self.screen_labels(base)
        if flags:
            black,white=flags['near_black_exception'],flags['near_white_exception']
            stripe=stripe_label(base,black,white) if 'rgb_scanlines' in self.selected else None
            if black=='unknown' or white=='unknown':
                audit=self.native_audit(image)
                black=black_refine(black,audit);white=white_refine(white,audit)
            flags.update(near_black_exception=black,near_white_exception=white)
            if stripe is not None:flags['color_stripe_candidate']=finish_label(stripe,metrics['native_scanline_score'],black,white,self.vision_config)
        if 'rgb_clipping' in self.selected:flags['overexposure_candidate']=exposure_label(metrics,self.vision_config)
        return flags,metrics,thumbnail
