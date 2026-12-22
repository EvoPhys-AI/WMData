"""Test-only grouping for the original numerical controls."""
from wmdata_checks.hand.hand_motion.cpu import motion_results
from wmdata_checks.hand.hand_bone.cpu import bone_results
from wmdata_checks.hand.wrist_consistency.cpu import wrist_consistency_results
CATEGORIES = ('data_validity','motion_continuity','bone_stability','annotation_consistency')
def evaluate_checks(profiles, validity, policy):
    output = [{**r, 'category':'data_validity'} for r in validity]
    for profile in profiles:
        output.extend({**r, 'category':'motion_continuity'} for r in motion_results(profile,policy))
        output.extend({**r, 'category':'bone_stability'} for r in bone_results(profile,policy))
    output.extend({**r, 'category':'annotation_consistency'} for r in wrist_consistency_results(profiles,policy))
    return output

def cuda_evaluate_checks(profiles, validity, policy):
    from wmdata_checks.hand.cuda import evaluate_profile
    from wmdata_checks.hand.wrist_consistency.cuda import _wrist_results
    output = [{**r, 'category':'data_validity'} for r in validity]
    for profile in profiles:
        result = evaluate_profile(profile, [], policy, {'hand_motion','hand_bone'})
        for key,category in [('hand_motion','motion_continuity'),('hand_bone','bone_stability')]:
            output.extend({**r, 'category':category} for r in result[key])
    output.extend({**r, 'category':'annotation_consistency'} for r in _wrist_results(profiles,policy))
    return output
