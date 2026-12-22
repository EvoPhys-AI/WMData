from wmdata_qc_review.common import HandGeometrySample, LANDMARK_SCHEMA, hand_geometry_samples
from ..hand_unavailable.cpu import validity_results, missing_run_events

def prepare_profile(stream, rows, schema, *, segment_starts=()):
    """Preserve native order; only decode complete landmarks needed by geometry QC."""
    times = [r['timestamp_ns'] for r in rows]
    if any(type(t) is not int or t < 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('hand timestamps must be unique ordered nonnegative integers')
    validity = validity_results(stream, rows, schema)
    samples = []
    for row, check in zip(rows, validity):
        if check['metrics']['available'] and stream['schema_id'] == LANDMARK_SCHEMA:
            samples.append(hand_geometry_samples(LANDMARK_SCHEMA, [row])[0])
        else:
            # Rotation/mesh decoding is outside these four checks. Exact-time
            # wrist comparison reads only the required positions from raw rows.
            samples.append(HandGeometrySample(row['timestamp_ns'], row.get('status', 'fail'), None, None, None))
    events = missing_run_events(stream, rows, validity, segment_starts)
    return {'stream': stream, 'rows': rows, 'geometry': tuple(samples), 'missing_events': events}, validity

