import json
import os
from pathlib import Path
import sys


PREPARATION_VERSION = 'wmtrain_preparation_v3'
RGB_FRAME_LOCATOR = 'decoded_pts_v1'


def configure_worker_cpu():
    """Bound native pools before imports so GPU workers do not oversubscribe CPUs."""
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[name] = '1'
    import torch
    torch.set_num_threads(1)


def bootstrap_model(path=None):
    """Register an explicitly selected external PhyStory model checkout, if supplied."""
    if path is None:
        if 'WMTRAIN_MODEL_ROOT' not in os.environ:
            return None
        path = os.environ['WMTRAIN_MODEL_ROOT']
    path = Path(path).resolve()
    if not (path / 'diffsynth').is_dir():
        raise ValueError('WMTRAIN_MODEL_ROOT must contain the PhyStory diffsynth package: ' + str(path))
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def jobs_from_manifest(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    value = read_json(path)
    return value if isinstance(value, list) else value['jobs']


def remap_paths(value, mapping):
    if isinstance(value, dict):
        return {key: remap_paths(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [remap_paths(item, mapping) for item in value]
    if isinstance(value, str):
        for source in sorted(mapping, key=len, reverse=True):
            if value == source or value.startswith(source.rstrip('/') + '/'):
                return mapping[source].rstrip('/') + value[len(source):]
    return value


def mapped_plan_index(index, mapping, destination):
    """Create explicit local plan views; immutable prepared plans stay unchanged."""
    if not mapping:
        return index
    result = remap_paths(index, mapping)
    destination = Path(destination).absolute()
    destination.mkdir(parents=True, exist_ok=True)
    plans = []
    for plan in result['sequences']:
        source = Path(plan['timeline_path']).with_name('plan.json')
        metadata = remap_paths(read_json(source), mapping)
        path = destination / (plan['sequence_id'] + '.json')
        if path.exists():
            if read_json(path) != metadata:
                raise ValueError('Existing mapped plan differs: ' + str(path))
        else:
            write_json(path, metadata)
        plans.append({**plan, 'plan_path': str(path)})
    result['sequences'] = plans
    result['path_map'] = mapping
    return result
