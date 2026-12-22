from .._shared.config import DETECTOR_CONFIG

def screen_label(m,black,white,c=DETECTOR_CONFIG):
    if black=='true' or white=='true': return 'false'
    gate=m['stripe_profile_coverage']>=c['stripe_profile_coverage_min'] and m['stripe_boundary_fraction']>=c['stripe_boundary_fraction_min']
    if m['scanline_score']>=c['scanline_true_score']: return 'true'
    if (gate and m['stripe_score']>=c['stripe_unknown_score']) or m['scanline_score']>=c['scanline_unknown_score']: return 'unknown'
    return 'false'

def finish_label(label,score,black,white,c):
    if black!='true' and white!='true':
        if score>=c['stripe_true_score']: return 'true'
        if score>=c['stripe_review_score'] and label=='false': return 'unknown'
    return label
