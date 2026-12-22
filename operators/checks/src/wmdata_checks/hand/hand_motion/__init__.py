"""Check source-aware wrist motion continuity."""
from .cpu import motion_results

def evaluate(profile, validity, policy):
    return motion_results(profile, policy)
