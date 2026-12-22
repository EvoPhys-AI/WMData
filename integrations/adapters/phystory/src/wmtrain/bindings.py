"""Resolve explicitly declared quality producers, never a preferred first match."""


def resolve_bindings(package, configured, trajectory_index, rgb_stream_id):
    result = {}
    for alias, binding in configured.items():
        if 'stream_id' in binding:
            result[alias] = dict(binding)
            continue
        selector = binding['selector']
        target = selector['target']
        if target['role'] == 'rgb':
            target_sid = rgb_stream_id
        elif target['role'] == 'hand':
            candidates = []
            for stream in package.streams:
                if stream['trajectory_index'] != trajectory_index or stream['modality'] != 'hand':
                    continue
                provenance = next(p for p in package.provenance if p['provenance_id'] == stream['provenance_id'])
                if (stream['schema_id'] == target['schema_id'] and stream['side'] == target['side']
                        and provenance['origin'] == target['origin']
                        and ('method_id' not in target or provenance['method_id'] == target['method_id'])):
                    candidates.append(stream['stream_id'])
            if len(candidates) != 1:
                raise ValueError(f'{alias}: explicit Hand selector matched {len(candidates)} Streams')
            target_sid = candidates[0]
        else:
            raise ValueError('target role must be explicitly rgb or hand')
        candidates = []
        for stream in package.streams:
            if stream['trajectory_index'] != trajectory_index or stream['schema_id'] != selector['schema_id']:
                continue
            provenance = next(p for p in package.provenance if p['provenance_id'] == stream['provenance_id'])
            if provenance['method_id'] != selector['method_id']:
                continue
            refs = provenance['source_refs']
            if refs and refs[0]['kind'] == 'wmdata_stream' and refs[0]['object_id'] == target_sid:
                candidates.append(stream['stream_id'])
        if len(candidates) != 1:
            raise ValueError(f'{alias}: explicit quality selector matched {len(candidates)} Streams')
        result[alias] = {key: value for key, value in binding.items() if key != 'selector'}
        result[alias].update(stream_id=candidates[0], target_stream_id=target_sid)
    return result
