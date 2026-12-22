"""Bounded source preparation, persistent encoding, and committed Policy Group views."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time

from .common import PREPARATION_VERSION, configure_worker_cpu, read_json, write_json


def request_identity(job, config):
    return {'job': job, 'preparation_version': PREPARATION_VERSION,
            'dataset': read_json(Path(job['package_root']) / 'dataset.json'),
            'deltas': {name: read_json(path) for name, path in job['annotation_deltas'].items()},
            **{name: config[name] for name in ('encoding', 'prepare_options', 'context_config', 'execution')}}


def verify_readback(saved, samples):
    import torch
    from .sampler import PolicyDataset
    checked = []
    for group in saved['groups']:
        dataset = PolicyDataset(group['view'])
        positions = sorted(set([*range(min(samples, len(dataset))), len(dataset) - 1])) if len(dataset) else []
        for position in positions:
            sample = dataset[position]
            for field in ('target_latents', 'target_keypoint_latents', 'context_latents', 'context_keypoint_latents'):
                if not torch.isfinite(sample[field]).all():
                    raise ValueError('Non-finite published training tensor: ' + field)
            checked.append({'group': group['policy_group'], 'position': position, 'sample_id': sample['sample_id']})
    return {'status': 'pass' if checked else 'no_ready_targets', 'samples': checked}


def validate_execution(config):
    if config['execution'] not in ('standard', 'pipelined') or config['readback_samples'] < 1:
        raise ValueError('Expected execution standard/pipelined and at least one readback sample')
    if config['execution'] == 'pipelined' and (config['encoding']['backend'] != 'exact_u8'
            or config['encoding']['vae_fusion'] != 'memory_image_encoder_norm_spatial'
            or config['encoding']['frame_prefetch'] != 64
            or config['encoding']['target_batch_size'] != 1):
        raise ValueError('Pipelined execution requires exact_u8, memory_image_encoder_norm_spatial, '
                         'frame_prefetch=64, and target_batch_size=1')


def pipeline_run(config, *, resume=False):
    from .batch import _idle_devices, _run_prepared
    from .bindings import resolve_bindings
    from .compose import compose
    from .encode import PersistentEncoder
    from .policy_groups import make_policy
    from .policy_views import select_job
    from .model.preprocess.wmdata_reader import WMDataPackage
    from .prepare import prepare_run
    from .publish import publish_job
    from .quality import read_bindings

    jobs = config['jobs']
    ids = [job['id'] for job in jobs]
    if len(set(ids)) != len(ids) or any(not value or Path(value).name != value or value in ('.', '..') for value in ids):
        raise ValueError('Job IDs must be unique, nonempty directory components')
    validate_execution(config)
    output, scratch, state = (Path(config[name]).absolute() for name in ('output_root', 'scratch_root', 'state_root'))
    roots = (output, scratch, state)
    if any(a == b or a.is_relative_to(b) or b.is_relative_to(a)
           for i, a in enumerate(roots) for b in roots[i + 1:]):
        raise ValueError('Output, scratch, and state roots must be disjoint')
    if any(root.resolve().is_relative_to(Path(job['package_root']).resolve()) for root in roots for job in jobs):
        raise ValueError('Pipeline outputs must remain outside immutable source Datasets')
    if resume and (state / 'DRAIN').exists():
        raise ValueError('Remove the completed DRAIN request before resuming')
    state.mkdir(parents=True, exist_ok=resume)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    attempt = state / 'attempts' / stamp
    attempt.mkdir(parents=True)
    scratch = scratch / stamp
    scratch.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=True)
    write_json(state / 'LATEST_ATTEMPT.json', {'path': str(attempt), 'pid': os.getpid()})
    pending, reused = [], []
    for job in jobs:
        marker = output / job['id'] / 'SOURCE_COMPLETE.json'
        if marker.exists():
            if not resume:
                raise FileExistsError(marker)
            record = read_json(marker)
            if record['request'] != request_identity(job, config):
                raise ValueError('Committed source identity changed: ' + job['id'])
            for member in record['members']:
                path = output / job['id'] / member['path']
                if path.stat().st_size != member['size']:
                    raise ValueError('Incomplete committed source member: ' + str(path))
            reused.append({key: record[key] for key in ('id', 'status', 'nonempty')})
        elif (output / job['id']).exists():
            raise ValueError('Uncommitted output retained; inspect before retry: ' + str(output / job['id']))
        else:
            pending.append(job)
    preflight = _idle_devices([config['device']]) if pending else {'mode': 'committed reuse; no GPU work'}
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['device'])
    configure_worker_cpu()
    write_json(attempt / 'preflight.json', preflight)
    records = []
    validated_families = set()
    drain = state / 'DRAIN'

    def status(stage, identifier):
        write_json(attempt / 'status.json', {'stage': stage, 'id': identifier, 'pid': os.getpid(),
            'at': datetime.now(timezone.utc).isoformat(), 'counts': dict(Counter(r['status'] for r in records)),
            'reused': len(reused), 'assigned': len(jobs)})

    def prepare(request):
        started = time.monotonic()
        work = scratch / request['id']
        work.mkdir()
        try:
            identity = request_identity(request, config)
            for field in ('dataset_version', 'metadata_path'):
                if field in request and request[field] != identity['dataset'][field]:
                    raise ValueError('Frozen source ' + field + ' differs: ' + request['id'])
            if request['annotation_deltas']:
                package, _ = compose(request['package_root'], request['annotation_deltas'], work / 'source', config['composition_version'])
            else:
                package = work / 'source'
                shutil.copytree(request['package_root'], package)
            job = {key: value for key, value in request.items() if key not in ('annotation_deltas', 'bindings')}
            job['package_root'] = str(package)
            options = ({**config['prepare_options'], **request['prepare_options']}
                       if 'prepare_options' in request else config['prepare_options'])
            reader = WMDataPackage(package)
            for field in ('dataset_version', 'metadata_path'):
                if field in job:
                    job[field] = reader.dataset[field]
            for descriptor in reader.sequence_descriptors(
                    accepted_trajectory_status=set(options['accepted_trajectory_status']),
                    rgb_stream_ids=set(job['rgb_stream_ids']), hand_stream_ids=set(job['hand_stream_ids'])):
                trajectory = descriptor['trajectory']['trajectory_index']
                rgb = descriptor['rgb_stream']['stream_id']
                bindings = resolve_bindings(reader, request['bindings'], trajectory, rgb)
                read_bindings(reader, bindings, trajectory, rgb)
            for group in range(1, 7):
                make_policy(group, job['family'], request['bindings'])
            index = prepare_run([job], work / 'job/prepared', options)
        except (ValueError, FileNotFoundError) as error:
            shutil.rmtree(work)
            return {'status': 'held_input', 'id': request['id'], 'request': request,
                    'error_type': type(error).__name__, 'error': str(error)}
        return {'status': 'prepared', 'job': job, 'request': request, 'identity': identity, 'work': work,
                'root': str(work / 'job'), 'index': index, 'options': options,
                'prepare_seconds': time.monotonic() - started}

    def publish(item, result):
        destination = output / item['job']['id']
        publication = publish_job(item['root'], destination, config['publish_workers'])
        shutil.rmtree(item['work'])
        saved = read_json(destination / 'policy_views/POLICY_GROUPS_COMPLETE.json')
        nonempty = any(group['counts']['C'] for group in saved['groups'])
        family = item['job']['family']
        readback = nonempty and family not in validated_families
        if readback:
            verified = verify_readback(saved, config['readback_samples'])
            readback = verified['status'] == 'pass'
            if readback:
                write_json(destination / 'READBACK_PASS.json', verified)
                validated_families.add(family)
        record = {'format': 'wmtrain_source_complete_v1', 'status': 'complete', 'id': item['job']['id'],
                  'family': family, 'source': item['request'], 'request': item['identity'],
                  'output': str(destination), 'nonempty': nonempty, 'family_readback': readback,
                  'publication': publication, 'encoded_sequences': result['encoding']['encoded_sequences'],
                  'completed_at': datetime.now(timezone.utc).isoformat(),
                  'members': [{'path': str(path.relative_to(destination)), 'size': path.stat().st_size}
                              for path in destination.rglob('*') if path.is_file()]}
        write_json(destination / 'SOURCE_COMPLETE.json', record)
        return record

    def accept(record):
        if record['status'] == 'complete':
            record = {key: record[key] for key in ('status', 'id', 'family', 'output', 'nonempty',
                                                   'family_readback', 'encoded_sequences', 'completed_at')}
        records.append(record)
        write_json(attempt / 'records' / (record['id'] + '.json'), record)
        status(record['status'], record['id'])

    status('starting', None)
    with ExitStack() as runtime, ThreadPoolExecutor(1) as inputs, ThreadPoolExecutor(1) as outputs:
        encoder = runtime.enter_context(PersistentEncoder(config['encoding']))
        optimized = False
        ready = inputs.submit(prepare, pending[0]) if pending else None
        publications = []
        for position, request in enumerate(pending):
            item = ready.result()
            ready = None
            if drain.exists():
                if item['status'] == 'prepared':
                    shutil.rmtree(item['work'])
                break
            if position + 1 < len(pending):
                ready = inputs.submit(prepare, pending[position + 1])
            if item['status'] == 'held_input':
                accept(item)
                continue
            if config['execution'] == 'pipelined' and not optimized:
                from .execution.scope import optimized_runtime
                runtime.enter_context(optimized_runtime(encoder))
                optimized = True
            status('encoding', request['id'])
            current = {**config, 'prepare_options': item['options'], 'policy': make_policy(1, request['family'], {})}
            result = _run_prepared(item, current, encoder)
            select_job(item['job'], item['root'], Path(item['root']) / 'policy_views',
                       request['bindings'], config['context_config'], reuse_quality_packages=True)
            publications.append(outputs.submit(publish, item, result))
            if len(publications) == 2:
                accept(publications.pop(0).result())
        for future in publications:
            accept(future.result())
        if ready is not None:
            unused = ready.result()
            if unused['status'] == 'prepared':
                shutil.rmtree(unused['work'])
    counts = Counter(record['status'] for record in records)
    handled = {record['id'] for record in reused + records}
    remaining = [job for job in jobs if job['id'] not in handled]
    summary = {'status': 'drained' if remaining else 'finished_with_held_inputs' if counts['held_input'] else 'complete',
               'counts': dict(counts), 'reused': len(reused), 'remaining_jobs': remaining,
               'held_jobs': [record['request'] for record in records if record['status'] == 'held_input'],
               'zero_target_jobs': [record['id'] for record in reused + records if record['status'] == 'complete'
                                    and not record['nonempty']], 'assigned': len(jobs)}
    write_json(attempt / 'summary.json', summary)
    status(summary['status'], None)
    return summary
