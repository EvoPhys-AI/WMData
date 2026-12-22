"""Check temporal changes in bone lengths."""
from .cpu import bone_results

def evaluate(profile, validity, policy):
    return bone_results(profile, policy)
