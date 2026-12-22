import re
import numpy as np
from wmdata_qc_review.common import HandGeometrySample, LANDMARK_SCHEMA
from .._shared.common import result
from .._shared.cuda import _optional, _numeric_array, _finite_arrays
from .cpu import missing_run_events

def prepare_profile(stream, rows, schema, *, segment_starts=()):
    """Preserve CPU format/status evidence; numeric finite reductions run on CUDA."""
    times = [row["timestamp_ns"] for row in rows]
    if any(type(t) is not int or t < 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("hand timestamps must be unique ordered nonnegative integers")
    fields = [field for field in schema["fields"]
              if "logical_type" in field and field["logical_type"].startswith("float32[")]
    if not fields:
        raise ValueError("schema has no registered numeric hand fields")
    arrays, pending, parsed = [], [], {}
    for index, row in enumerate(rows):
        status = _optional(row, "status")
        errors = []
        if status not in ("valid", "fail"):
            errors.append(("status", "invalid_status", -1))
        for field in fields:
            name = field["name"]
            value = _optional(row, name)
            if name not in row:
                errors.append((name, "missing_payload_column", -1))
            if status == _optional(field, "null_when_status"):
                if value is not None:
                    errors.append((name, "failed_payload_not_null", -1))
            elif status == "valid" and value is None:
                errors.append((name, "valid_payload_null", -1))
            if value is not None:
                shape = tuple(int(x) for x in re.findall(r"\d+", field["logical_type"].split("[", 1)[1]))
                array = _numeric_array(value, shape)
                if array is None:
                    errors.append((name, "wrong_shape_or_numeric_type", -1))
                else:
                    errors.append((name, "nonfinite_value", len(arrays)))
                    arrays.append(array)
                    parsed[index, name] = array
        pending.append(errors)
    finite = _finite_arrays(arrays)
    checks, samples = [], []
    for index, (row, errors) in enumerate(zip(rows, pending)):
        errors = [dict(field=name, reason=reason) for name, reason, probe in errors
                  if probe < 0 or not finite[probe]]
        status = _optional(row, "status")
        available = not errors and status == "valid"
        missing = status == "fail" or any(_optional(row, field["name"]) is None for field in fields)
        reasons = {error["reason"] for error in errors}
        checks.append(result([stream], row["timestamp_ns"], "hand_data_invalid", not available,
            "invalid_payload" if errors else "observation_unavailable" if not available else "payload_available",
            dict(violations=errors, observation_status=status, source_fail_reason=_optional(row, "fail_reason"),
                 format_valid=not errors, available=available,
                 checks=dict(invalid_numeric_payload=bool(reasons & {"wrong_shape_or_numeric_type", "nonfinite_value"}),
                             status_payload_conflict=bool(reasons & {"invalid_status", "missing_payload_column",
                                                                   "failed_payload_not_null", "valid_payload_null"}),
                             source_unavailable=missing, bounded_missing_run=False)), {}))
        points = np.asarray(parsed[index, "positions_ref"], dtype=np.float64) if available and stream["schema_id"] == LANDMARK_SCHEMA else None
        samples.append(HandGeometrySample(row["timestamp_ns"], row["status"] if "status" in row else "fail",
                                          points, None, None))
    events = missing_run_events(stream, rows, checks, segment_starts)
    return dict(stream=stream, rows=rows, geometry=tuple(samples), missing_events=events), checks

