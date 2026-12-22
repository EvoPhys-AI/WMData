"""Thin dispatch over shared geometry and operator-owned CUDA rules."""
from .hand_unavailable.cuda import prepare_profile
from ._shared.common import settings
from ._shared.cuda import _profile_values
from .hand_motion.cuda import _motion_results
from .hand_bone.cuda import _bone_results

def evaluate_profile(profile, validity, policy, requested):
    output = {}
    if 'hand_unavailable' in requested:
        output['hand_unavailable'] = validity
    if requested & {'hand_motion', 'hand_bone'}:
        rule = settings(policy, profile['stream'])
        times, groups, device_values, values = _profile_values(profile, rule)
        if 'hand_motion' in requested:
            output['hand_motion'] = _motion_results(profile, policy, rule, times, groups, device_values, values)
        if 'hand_bone' in requested:
            output['hand_bone'] = _bone_results(profile, rule, groups, values)
    return output
