"""Near-white threshold and native audit decisions."""
from .._shared.config import DETECTOR_CONFIG

def screen_label(m,c=DETECTOR_CONFIG):
    strict=all(m[k]<=c[t] for k,t in [('luma_std','true_luma_std_max'),('entropy','true_entropy_max'),('edge_fraction','true_edge_fraction_max'),('dynamic_range','true_dynamic_range_max'),('tile_mean_std','true_tile_mean_std_max')])
    candidate=all(m[k]<=c[t] for k,t in [('luma_std','candidate_luma_std_max'),('entropy','candidate_entropy_max'),('edge_fraction','candidate_edge_fraction_max'),('dynamic_range','candidate_dynamic_range_max')])
    if m['white_fraction']>=c['true_extreme_fraction'] and strict: return 'true'
    if m['white_fraction']>=c['candidate_extreme_fraction'] and candidate: return 'unknown'
    low=(m['coarse_bright_coverage']>=c['low_information_bright_coverage_min'] and c['low_information_bright_mean_min']<=m['coarse_luma_mean']<=c['low_information_bright_mean_max'] and m['coarse_laplacian_var']<=c['low_information_laplacian_var_max'] and m['coarse_edge_fraction']<=c['low_information_coarse_edge_fraction_max'])
    return 'unknown' if low else 'false'

def refine(label,audit,c=DETECTOR_CONFIG):
    if label=='unknown' and (audit['native_white_fraction']<c['candidate_white_fraction_min'] or audit['native_bright_tile_fraction']<c['candidate_bright_tile_fraction_min'] or audit['audit_scene_structure']): return 'false'
    return label
