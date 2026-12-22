"""Image-still / pose-moving adjacent evidence BEFORE duration gating."""
def edges(poses, images):
    return [None if a is None or b is None else b and not a for a,b in zip(poses, images)]
