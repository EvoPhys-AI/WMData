import cupy as cp
import numpy as np
from .._shared.cuda.arithmetic import gray,double
from .chromatic_finish import ChromaticFinish
def chromatic_statistics(image,axis,c):
    value=image.astype(cp.float32)
    profile=value.mean(axis=1-axis)
    if profile.shape[0]<12:
        zero=cp.asarray(0,dtype=cp.float64)
        return {name:zero for name in ("chroma_amplitude","within","boundary_fraction","denominator","peakmax","profile_coverage")}
    within=double(value.std(axis=1-axis).mean())
    chroma=profile-profile.mean(axis=1,keepdims=True)
    amplitude=double(cp.sqrt(cp.mean(cp.square(chroma))))
    deltas=cp.linalg.norm(cp.diff(chroma,axis=0),axis=1)
    boundaries=(deltas>=28.0).mean()
    centered=chroma-chroma.mean(axis=0,keepdims=True)
    power=cp.square(cp.abs(cp.fft.rfft(centered,axis=0))).sum(axis=1)
    denominator=double(power[1:].sum())
    peakmax=double(power[2:].max())
    residual=cp.linalg.norm(value-(profile[:,None,:] if axis==0 else profile[None,:,:]),axis=2)
    return {"chroma_amplitude":amplitude,"within":within,"boundary_fraction":boundaries,
            "denominator":denominator,"peakmax":peakmax,"profile_coverage":(residual<=c["stripe_profile_residual_max"]).mean()}

def scanline_score(image,axis,c):
    value=gray(image)
    primary=cp.abs(cp.diff(value,axis=axis))
    orthogonal=cp.abs(cp.diff(value,axis=1-axis))
    primary_mean=double(primary.mean())
    orthogonal_mean=double(orthogonal.mean())
    line_mean=primary.mean(axis=1-axis)
    line_std=primary.std(axis=1-axis)
    ratio=line_mean/cp.maximum(line_std,1.0)
    coherence=((line_mean>=c["scanline_gradient_threshold"])&(ratio>=c["scanline_coherence_ratio"])).mean()
    anisotropy=primary_mean/cp.maximum(orthogonal_mean,1.0)
    a=cp.clip((anisotropy-c["scanline_anisotropy_offset"])/c["scanline_anisotropy_scale"],0,1)
    g=cp.clip((primary_mean-c["scanline_gradient_offset"])/c["scanline_gradient_scale"],0,1)
    f=cp.clip(coherence/c["scanline_coherent_fraction_scale"],0,1)
    return 0.40*a+0.25*g+0.35*f

def screen_values(image,kernels,c,finish):
    selected=finish(*[chromatic_statistics(image,axis,c) for axis in (0,1)])
    return {'stripe_score':selected['score'],'stripe_axis':selected['stripe_axis'],
            'stripe_profile_coverage':selected['profile_coverage'],'stripe_chroma_amplitude':selected['chroma_amplitude'],
            'stripe_boundary_fraction':selected['boundary_fraction'],'stripe_periodic_peak_fraction':selected['periodic_peak_fraction'],
            'stripe_profile_coherence':selected['profile_coherence'],
            'scanline_score':cp.maximum(kernels.scanline_score(image,0,c),kernels.scanline_score(image,1,c))}

def native_values(image,kernels,c,rgb_config):
    height,width=image.shape[:2]
    sizes=[(min(c['stripe_cross_samples'],width),max(3,height//d)) for d in (1,2,4,8)]
    sizes += [(max(3,width//d),min(c['stripe_cross_samples'],height)) for d in (1,2,4,8)]
    return {'native_scanline_score':kernels.scanline_scores8(kernels.resize_many(image,sizes),rgb_config).max()}
