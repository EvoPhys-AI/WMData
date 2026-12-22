import re
import numpy as np
from .._shared.common import result

def validity_results(stream, rows, schema):
    """Fixed format/status/missing rules; no geometry or duration threshold."""
    fields = [f for f in schema['fields'] if f.get('logical_type', '').startswith('float32[')]
    if not fields:
        raise ValueError('schema has no registered numeric hand fields')
    output = []
    for row in rows:
        errors = []
        status = row.get('status')
        if status not in ('valid', 'fail'):
            errors.append({'field': 'status', 'reason': 'invalid_status'})
        for field in fields:
            name, value = field['name'], row.get(field['name'])
            if name not in row:
                errors.append({'field': name, 'reason': 'missing_payload_column'})
            if status == field.get('null_when_status'):
                if value is not None:
                    errors.append({'field': name, 'reason': 'failed_payload_not_null'})
            elif status == 'valid' and value is None:
                errors.append({'field': name, 'reason': 'valid_payload_null'})
            if value is not None:
                shape = tuple(int(x) for x in re.findall(r'\d+', field['logical_type'].split('[', 1)[1]))
                try:
                    array = np.asarray(value)
                    if array.shape != shape or array.dtype.kind not in 'fiu':
                        errors.append({'field': name, 'reason': 'wrong_shape_or_numeric_type'})
                    elif not np.isfinite(array).all():
                        errors.append({'field': name, 'reason': 'nonfinite_value'})
                except (ValueError, TypeError):
                    errors.append({'field': name, 'reason': 'wrong_shape_or_numeric_type'})
        available = not errors and status == 'valid'
        missing = status == 'fail' or any(row.get(f['name']) is None for f in fields)
        reasons = {e['reason'] for e in errors}
        output.append(result([stream], row['timestamp_ns'], 'hand_data_invalid', not available,
            'invalid_payload' if errors else 'observation_unavailable' if not available else 'payload_available',
            {'violations': errors, 'observation_status': status, 'source_fail_reason': row.get('fail_reason'),
             'format_valid': not errors, 'available': available,
             'checks': {
                 'invalid_numeric_payload': bool(reasons & {'wrong_shape_or_numeric_type', 'nonfinite_value'}),
                 'status_payload_conflict': bool(reasons & {'invalid_status', 'missing_payload_column',
                                                          'failed_payload_not_null', 'valid_payload_null'}),
                 'source_unavailable': missing, 'bounded_missing_run': False,
             }}, {}))
    return output


def missing_run_events(stream, rows, checks, segment_starts=()):
    """Report missing records bracketed by available records, without a duration gate.

    No expected timeline is invented. A long run is still a bounded missing run,
    not necessarily a short tracking loss. Explicit recording/reset boundaries end it.
    """
    starts = set(segment_starts)
    def boundary(i):
        return (i > 0 and (rows[i].get('segment_id') != rows[i - 1].get('segment_id')
                          or rows[i]['timestamp_ns'] in starts))
    events, i = [], 0
    while i < len(rows):
        if not checks[i]['metrics']['checks']['source_unavailable']:
            i += 1
            continue
        begin, end = i, i + 1
        while end < len(rows) and checks[end]['metrics']['checks']['source_unavailable'] and not boundary(end):
            end += 1
        if (begin > 0 and end < len(rows) and not boundary(begin) and not boundary(end)
                and checks[begin - 1]['metrics']['available'] and checks[end]['metrics']['available']):
            first, last, recovery = rows[begin]['timestamp_ns'], rows[end - 1]['timestamp_ns'], rows[end]['timestamp_ns']
            event_id = f"{stream['stream_id']}:{first}:{last}"
            events.append({
                'event_id': event_id, 'category': 'data_validity', 'event_type': 'bounded_missing_run',
                'input_stream_ids': [stream['stream_id']], 'side': stream.get('side'),
                'start_timestamp_ns': first, 'end_timestamp_ns': last,
                'previous_valid_timestamp_ns': rows[begin - 1]['timestamp_ns'],
                'next_valid_timestamp_ns': recovery, 'missing_observation_count': end - begin,
                'first_missing_to_recovery_ns': recovery - first,
                'cause': 'undetermined',
            })
            for check in checks[begin:end]:
                check['metrics']['checks']['bounded_missing_run'] = True
                check['metrics']['missing_event_id'] = event_id
        i = end
    return events

