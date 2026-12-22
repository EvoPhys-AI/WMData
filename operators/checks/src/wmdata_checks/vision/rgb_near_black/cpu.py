from .decision import screen_label,refine

def check(evidence,audit=None):
    label=screen_label(evidence)
    return refine(label,audit) if audit is not None else label
