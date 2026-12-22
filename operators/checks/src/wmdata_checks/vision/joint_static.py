"""Conjunction of adjacent pose/image evidence BEFORE duration gating."""
def edges(poses, images):
    return [None if a is None or b is None else a and b for a,b in zip(poses, images)]
