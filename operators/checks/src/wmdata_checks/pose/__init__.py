"""Checks on a camera pose Stream's own timeline; video is never decoded."""
from __future__ import annotations

from wmdata_checks.model import CheckResult
from wmdata_operator_support.package import rows_for

from . import pose_jump

FIELDS = {'pose_jump': 'pose_jump_candidate'}


def evaluate_pose(reader, operator_ids, config, *, backend='cpu'):
    """Return one result per selected pose Stream.

    The series computation is CPU only; a CUDA run keeps it here and records
    that in the execution evidence as ``pose_series: cpu``.
    """
    if backend not in ('cpu', 'cuda'):
        raise ValueError('backend must be cpu or cuda')
    if set(operator_ids) - FIELDS.keys():
        raise ValueError('operator_ids must select existing pose checks')
    c = pose_jump.parameters({k: v for k, v in config.items() if k != 'stream_ids'})
    streams = [s for s in reader.streams if s['schema_id'] == 'camera_pose/pose9@v1']
    selected = config.get('stream_ids')
    if selected is not None:
        if (not isinstance(selected, list) or not selected or any(not isinstance(x, str) for x in selected)
                or len(set(selected)) != len(selected) or set(selected) - {s['stream_id'] for s in streams}):
            raise ValueError('stream_ids must name distinct existing pose Streams')
        streams = [s for s in streams if s['stream_id'] in selected]
    outputs, diagnostics = [], []
    for stream in streams:
        rows = rows_for(reader, stream)
        labels, evidence = pose_jump.assess(rows, c)
        outputs.append(CheckResult('pose_jump', stream, [
            dict(timestamp_ns=row['timestamp_ns'], pose_jump_candidate=label) for row, label in zip(rows, labels)]))
        diagnostics.append(dict(operator_id='pose_jump', stream_id=stream['stream_id'], backend=backend,
                                pose_series_execution='cpu', parameters=c, **evidence))
    return outputs, diagnostics
