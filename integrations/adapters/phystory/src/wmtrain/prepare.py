"""Use generic WMData plans while retaining every quality label independently."""
from pathlib import Path
import time
from types import SimpleNamespace

from .common import PREPARATION_VERSION, bootstrap_model, read_json, remap_paths, write_json


def preparation_identity(jobs, options):
    """Bind selectors, frozen assertions and active source versions to a plan."""
    sources = []
    for job in jobs:
        dataset = read_json(Path(job['package_root']) / 'dataset.json')
        for field in ('dataset_version', 'metadata_path'):
            if field in job and dataset.get(field) != job[field]:
                raise ValueError(f"{job['id']}: frozen {field}={job[field]!r}, active {dataset.get(field)!r}")
        sources.append({'job': job, 'dataset': dataset})
    return {'format': PREPARATION_VERSION, 'sources': sources, 'options': options}


def validate_prepared(index, jobs, options):
    if index.get('input_identity') != preparation_identity(jobs, options):
        raise ValueError('Prepared input identity differs or is legacy; use a new output root')


def prepare_run(jobs, destination, options):
    bootstrap_model()
    from wmtrain.model.preprocess.prepare_wmdata import prepare_sequence
    from wmtrain.model.preprocess.wmdata_common import safe_name, training_contract
    from wmtrain.model.preprocess.wmdata_reader import WMDataPackage
    from .quality import snapshot_quality

    started = time.perf_counter()
    input_identity = preparation_identity(jobs, options)
    destination = Path(destination).absolute()
    if any(destination.resolve().is_relative_to(Path(job['package_root']).resolve()) for job in jobs):
        raise ValueError('Prepared output must remain outside the immutable source Dataset')
    destination.mkdir(parents=True, exist_ok=False)
    sequences, rejected, packages = [], [], []
    args = SimpleNamespace(**options)
    for job in jobs:
        package = WMDataPackage(Path(job['package_root']))
        identity = package.dataset
        for field in ('dataset_version', 'metadata_path'):
            if field in job and identity[field] != job[field]:
                raise ValueError(f"{job['id']}: frozen {field}={job[field]!r}, active {identity[field]!r}")
        package_key = safe_name(job['id'])
        quality_root = destination / 'quality' / package_key
        quality = snapshot_quality(package, quality_root)
        package_record = {'package_root': job['package_root'], 'dataset': identity,
                          'quality_root': str(quality_root), 'quality': quality}
        packages.append(package_record)
        accepted = set(options['accepted_trajectory_status']) if 'accepted_trajectory_status' in options else {'ready'}
        descriptors = package.sequence_descriptors(accepted_trajectory_status=accepted,
            rgb_stream_ids=set(job['rgb_stream_ids']), hand_stream_ids=set(job['hand_stream_ids']))
        for descriptor in descriptors:
            if 'split_bindings' in options and options['split_bindings']:
                from .bindings import resolve_bindings
                from .quality import read_bindings
                import numpy as np
                trajectory = descriptor['trajectory']['trajectory_index']
                rgb_sid = descriptor['rgb_stream']['stream_id']
                specified = resolve_bindings(package, options['split_bindings'], trajectory, rgb_sid)
                columns = read_bindings(package, specified, trajectory, rgb_sid)
                descriptor['continuity_breaks_ns'] = np.unique(np.concatenate([
                    column['timestamps_ns'][column['labels'] == 1] for column in columns.values()]))
            plans, rejection = prepare_sequence(descriptor, destination / 'plans', args)
            for plan in plans:
                plan = remap_paths(plan, {str(destination.resolve()): str(destination),
                                         str(package.root): job['package_root']})
                plan['quality_root'] = str(quality_root)
                plan['source_dataset'] = identity
                plan['prepare_options'] = options
                write_json(Path(plan['timeline_path']).with_name('plan.json'), plan)
                sequences.append(plan)
            if rejection is not None:
                rejected.append({'dataset_id': identity['dataset_id'], **rejection})
    index = {'format': 'evophys_wmdata_training_plan_index_v2',
             'adapter': 'wmtrain_quality_gpu_v1', 'training_contract': training_contract(),
             'packages': packages, 'sequences': sequences, 'rejected': rejected,
             'quality_preserved': True, 'policy_independent': True,
             'elapsed_seconds': time.perf_counter() - started, 'options': options,
             'input_identity': input_identity}
    index = remap_paths(index, {str(destination.resolve()): str(destination)})
    write_json(destination / 'index.json', index)
    return index
