import copy
import json
import math
from pathlib import Path
from .common import DEFAULTS, settings
from .sources import SOURCE_CLASSES
DEFAULT_POLICY = Path(__file__).with_name("default.json")

def parameters(config):
    defaults = json.loads(DEFAULT_POLICY.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) - {'hand', 'ffprobe_timeout_seconds'}:
        raise ValueError('unknown hand quality configuration key')
    supplied = config.get('hand', {})
    if not isinstance(supplied, dict) or set(supplied) - set(defaults['hand']):
        raise ValueError('unknown hand quality rule')
    policy = copy.deepcopy(defaults)
    policy['hand'].update(copy.deepcopy(supplied))
    overrides = policy['hand']['stream_overrides']
    if not isinstance(overrides, dict):
        raise ValueError('stream_overrides must be an object')
    if type(policy['hand']['enable_wrist_consistency']) is not bool:
        raise ValueError('enable_wrist_consistency must be boolean')
    methods = policy['hand']['motion_source_methods']
    if (not isinstance(methods, dict) or any(
            not isinstance(method, str) or not method.strip() or method != method.strip()
            or not isinstance(source, str) or source not in SOURCE_CLASSES
            for method, source in methods.items())):
        raise ValueError('motion_source_methods requires exact method IDs mapped to native/wilor_derived/unknown')
    numeric = set(DEFAULTS)
    for sid, override in overrides.items():
        if (not isinstance(sid, str) or not sid or not isinstance(override, dict)
                or set(override) - (numeric | {'segment_start_timestamps_ns', 'motion_source_class'})):
            raise ValueError('invalid hand stream override')
        source = override.get('motion_source_class', 'unknown')
        if not isinstance(source, str) or source not in SOURCE_CLASSES:
            raise ValueError('motion_source_class must be native, wilor_derived or unknown')
        starts = override.get('segment_start_timestamps_ns', [])
        if not isinstance(starts, list) or any(type(t) is not int or t < 0 for t in starts) or starts != sorted(set(starts)):
            raise ValueError('segment starts must be unique ordered nonnegative integers')
        settings(policy, {'stream_id': sid})
    settings(policy, {'stream_id': ''})
    pairs = policy['hand']['wrist_landmark_pairs']
    if not isinstance(pairs, list) or any(not isinstance(p, dict) or set(p) != {'landmark_stream_id', 'wrist_stream_id'}
            or any(not isinstance(v, str) or not v for v in p.values()) for p in pairs):
        raise ValueError('wrist pairs require two explicit stream IDs')
    timeout = config.get('ffprobe_timeout_seconds', 600.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('ffprobe_timeout_seconds must be finite and positive')
    policy['ffprobe_timeout_seconds'] = timeout
    return policy

