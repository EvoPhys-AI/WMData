"""Independent hand checks with shared source profiles and explicit bindings."""
from copy import deepcopy

from wmdata_standard.contracts import registered_schemas
from wmdata_qc_review.common import HAND_CONTENT_TYPES
from wmdata_operator_support.package import rows_for
from ._shared.parameters import parameters
from ._shared.profile import prepare_profile
from .hand_unavailable.cpu import validity_results
from ._shared.common import settings
from ._shared.sources import motion_source
from wmdata_checks.model import CheckResult
from . import hand_unavailable as unavailable, hand_motion as motion, hand_bone as bone, wrist_consistency as wrist, hand_out_of_frame as out_of_frame

CHECKS = {
    'hand_unavailable': ('hand_unavailable', unavailable.evaluate),
    'hand_motion': ('motion_outlier', motion.evaluate),
    'hand_bone': ('bone_length_jump', bone.evaluate),
}
HAND_IDS = frozenset((*CHECKS, 'wrist_consistency', 'hand_out_of_frame'))

def evaluate_hand(reader, operator_ids, config, *, backend='cpu'):
    """Compute only requested checks; source validation is a shared prerequisite."""
    requested = set(operator_ids) & HAND_IDS
    if backend not in ('cpu', 'cuda'):
        raise ValueError('backend must be cpu or cuda')
    if not requested:
        return [], []
    if not isinstance(config, dict) or set(config) - {
            'hand', 'visibility', 'hand_stream_ids', 'rgb_stream_ids', 'ffprobe_timeout_seconds'}:
        raise ValueError('unknown atomic hand configuration fields')
    results, diagnostics = [], []
    quality = requested - {'hand_out_of_frame'}
    if quality:
        cfg = {k: deepcopy(v) for k, v in config.items() if k in ('hand', 'ffprobe_timeout_seconds')}
        hand = cfg.setdefault('hand', {})
        if 'wrist_consistency' in quality:
            # Explicit pairs enable only those pairs. Otherwise explicit operator
            # selection opts into the existing unambiguous provenance pairing.
            if not hand.get('wrist_landmark_pairs'):
                hand['enable_wrist_consistency'] = True
        else:
            hand['enable_wrist_consistency'] = False
        policy = parameters(cfg)
        schemas = registered_schemas()['schemas']
        targets = [s for s in reader.streams if s['schema_id'] in HAND_CONTENT_TYPES]
        ids = {s['stream_id'] for s in targets}
        if set(policy['hand']['stream_overrides']) - ids:
            raise ValueError('stream override references a missing hand Stream')
        for pair in policy['hand']['wrist_landmark_pairs']:
            if set(pair.values()) - ids:
                raise ValueError('configured wrist pair references a missing hand Stream')
        selected = config.get('hand_stream_ids')
        if selected is not None:
            if not isinstance(selected, list) or any(not isinstance(s, str) for s in selected) or set(selected) - ids:
                raise ValueError('hand_stream_ids must name existing supported hand Streams')
            targets = [s for s in targets if s['stream_id'] in selected]
        provenance = {p['provenance_id']: p for p in getattr(reader, 'provenance', [])}
        for trajectory in sorted({s['trajectory_index'] for s in targets}):
            profiles, validities, cuda_evidence = [], {}, {}
            for stream in targets:
                if stream['trajectory_index'] != trajectory:
                    continue
                source_rows = rows_for(reader, stream)
                if backend == 'cuda' or quality & {'hand_motion', 'hand_bone'}:
                    prepare = prepare_profile
                    if backend == 'cuda':
                        from . import cuda
                        prepare = cuda.prepare_profile
                    profile, validity = prepare(stream, source_rows, schemas[stream['schema_id']],
                        segment_starts=settings(policy, stream).get('segment_start_timestamps_ns', []))
                else:
                    times = [r['timestamp_ns'] for r in source_rows]
                    if any(type(t) is not int or t < 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
                        raise ValueError('hand timestamps must be unique ordered nonnegative integers')
                    profile = {'stream': stream, 'rows': source_rows}
                    validity = (validity_results(stream, source_rows, schemas[stream['schema_id']])
                                if 'hand_unavailable' in quality else [])
                profile['provenance'] = provenance.get(stream.get('provenance_id'))
                profiles.append(profile)
                validities[stream['stream_id']] = validity
                if backend == 'cuda':
                    cuda_evidence[stream['stream_id']] = cuda.evaluate_profile(profile, validity, policy, quality)
            for operator_id, (field, compute) in CHECKS.items():
                if operator_id not in quality:
                    continue
                for profile in profiles:
                    sid = profile['stream']['stream_id']
                    evidence = cuda_evidence[sid][operator_id] if backend == 'cuda' else compute(profile, validities[sid], policy)
                    rows = [{'timestamp_ns': e['timestamp_ns'], field: e['label']} for e in evidence]
                    results.append(CheckResult(operator_id, profile['stream'], rows))
                    diagnostics.extend({**e, 'operator_id': operator_id,
                        **({'source_resolution': motion_source(profile, policy)} if operator_id == 'hand_motion' else {})}
                        for e in evidence)
            if 'wrist_consistency' in quality:
                evidence, support = wrist.evaluate(profiles, policy, backend=backend)
                for profile in profiles:
                    sid = profile['stream']['stream_id']
                    indexed = {r['timestamp_ns']: {'timestamp_ns': r['timestamp_ns'],
                               'wrist_landmark_inconsistent': 'unknown'} for r in profile['rows']}
                    for e in evidence:
                        if sid in e['input_stream_ids'] and e['timestamp_ns'] in indexed:
                            indexed[e['timestamp_ns']]['wrist_landmark_inconsistent'] = e['label']
                    results.append(CheckResult('wrist_consistency', profile['stream'], list(indexed.values()), support[sid]))
                diagnostics.extend({**e, 'operator_id': 'wrist_consistency'} for e in evidence)
    if 'hand_out_of_frame' in requested:
        visibility_results, visibility_diagnostics = out_of_frame.evaluate(reader, config, backend=backend)
        results.extend(visibility_results)
        diagnostics.extend(visibility_diagnostics)
    return results, [{**d, 'backend': backend} for d in diagnostics]
