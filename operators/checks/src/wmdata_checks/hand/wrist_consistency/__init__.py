"""Optional exact-timestamp wrist/landmark consistency."""
from .cpu import wrist_consistency_results
from .pairing import select_pairs

def evaluate(profiles, policy, *, backend='cpu'):
    pairs, _ = select_pairs(profiles, policy)
    support = {p['stream']['stream_id']: [] for p in profiles}
    for a, b, _ in pairs:
        support[a['stream']['stream_id']].append(b['stream']['stream_id'])
        support[b['stream']['stream_id']].append(a['stream']['stream_id'])
    compute = wrist_consistency_results
    if backend == 'cuda':
        from .cuda import _wrist_results as evaluate_wrist
        compute = evaluate_wrist
    return compute(profiles, policy), support
