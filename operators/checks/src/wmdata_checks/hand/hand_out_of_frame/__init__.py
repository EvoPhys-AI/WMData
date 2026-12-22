"""Publish each bound hand independently on the RGB timeline."""
from .cpu import evaluate as geometry_evaluate
from wmdata_checks.model import CheckResult

def evaluate(reader, config, *, backend='cpu'):
    selected = config.get('rgb_stream_ids')
    if selected is not None:
        from .cpu import parameters
        ids = {s['stream_id'] for s in reader.streams if s['schema_id'] == 'rgb/frames@v1'}
        if not isinstance(selected, list) or any(not isinstance(s, str) for s in selected) or set(selected) - ids:
            raise ValueError('rgb_stream_ids must name existing RGB Streams')
        p = parameters({k: v for k, v in config.items()
                        if k in ('visibility', 'ffprobe_timeout_seconds')})
        if (set(p['bindings']) | set(p['camera_domains'])) - ids:
            raise ValueError('configuration names a nonexistent RGB target')
        # Restrict computation as well as publication; retain all support streams.
        from copy import copy
        reader = copy(reader)
        reader.streams = [s for s in reader.streams if s['schema_id'] != 'rgb/frames@v1' or s['stream_id'] in selected]
        config = dict(config)
        visibility = dict(config.get('visibility', {}))
        for key in ('bindings', 'camera_domains'):
            if key in visibility:
                visibility[key] = {k: v for k, v in visibility[key].items() if k in selected}
        config['visibility'] = visibility
    compute = geometry_evaluate
    if backend == 'cuda':
        from .cuda import evaluate as compute
    results, diagnostics = compute(reader, {
        k: v for k, v in config.items() if k in ('visibility', 'ffprobe_timeout_seconds')})
    output = []
    for result in results:
        rgb_id = result.target['stream_id']
        evidence = [d for d in diagnostics if d['rgb_stream_id'] == rgb_id]
        for side in ('left', 'right'):
            own = [d for d in evidence if d['side'] == side]
            # Binding selection is constant over a Stream, including empty streams.
            if own:
                bindings = own[0]['bindings']
            else:
                from .cpu import _bindings, parameters
                bindings = {k: s['stream_id'] if s else None for k, s in
                            _bindings(reader, result.target, parameters({
                                k: v for k, v in config.items()
                                if k in ('visibility', 'ffprobe_timeout_seconds')})).items()}
            sid = bindings[side]
            instance = f'{side}:{sid or "unresolved"}'
            support = list(dict.fromkeys(s for s in (sid, bindings['pose'], bindings['calibration']) if s))
            rows = [{'timestamp_ns': r['timestamp_ns'], 'hand_out_of_frame': r[f'{side}_hand_out_of_frame']}
                    for r in result.rows]
            output.append(CheckResult('hand_out_of_frame', result.target, rows, support, instance))
            for d in own:
                d['operator_id'] = 'hand_out_of_frame'
                d['instance_id'] = instance
                # Do not imply that the other hand supported this independent judgment.
                d['bindings'] = {k: v for k, v in bindings.items() if k in (side, 'pose', 'calibration')}
    return output, diagnostics
