"""Bounded CPU preparation and dynamic persistent single-GPU workers."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import subprocess
import time
import traceback

from .common import PREPARATION_VERSION, configure_worker_cpu, read_json, write_json


def _identity(job, config):
    return {'job': job, 'preparation_version': PREPARATION_VERSION, **{name: config[name] for name in
        ('prepare_options', 'encoding', 'policy', 'context_config')}}


def verified_job(job, config, root):
    from .prepare import validate_prepared

    marker = root / 'BATCH_JOB_COMPLETE.json'
    if not marker.is_file():
        return False
    receipt = read_json(marker)
    if receipt['status'] != 'pass' or receipt['identity'] != _identity(job, config):
        raise ValueError('Completed batch job identity differs; use batch-select for a new Policy without encoding: ' + str(marker))
    options = ({**config['prepare_options'], **job['prepare_options']}
               if 'prepare_options' in job else config['prepare_options'])
    validate_prepared(read_json(root / 'prepared/index.json'), [job], options)
    for member in receipt['members']:
        path = root / member['path']
        if path.stat().st_size != member['size']:
            raise ValueError('Completed batch member is incomplete: ' + str(path))
    return receipt


def _prepare_job(job, config, root):
    """CPU-only process; prepare the next package while a GPU encodes."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    configure_worker_cpu()
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    from .prepare import prepare_run, validate_prepared

    started = time.perf_counter()
    root = Path(root)
    options = ({**config['prepare_options'], **job['prepare_options']}
               if 'prepare_options' in job else config['prepare_options'])
    path = root / 'prepared/index.json'
    if path.is_file():
        index = read_json(path)
        validate_prepared(index, [job], options)
    else:
        index = prepare_run([job], root / 'prepared', options)
    return {'job': job, 'root': str(root), 'index': index,
            'prepared_at': datetime.now().astimezone().isoformat(),
            'prepare_seconds': time.perf_counter() - started}


def _run_prepared(prepared, config, encoder):
    from .views import build_view

    started = time.perf_counter()
    job, root, index = prepared['job'], Path(prepared['root']), prepared['index']
    at = time.perf_counter()
    encoded = encoder.encode(index, root / 'latents', resume=(root / 'latents').exists())
    encode_seconds = time.perf_counter() - at
    at = time.perf_counter()
    view_root = root / 'views' / config['policy']['version']
    if view_root.exists():
        raise ValueError('Uncommitted Policy output retained; inspect before recovery: ' + str(view_root))
    view = build_view(index, config['policy'], root / 'latents', view_root, config['context_config'])
    view_seconds = time.perf_counter() - at
    result = {'id': job['id'], 'status': 'pass', 'pid': os.getpid(),
        'prepared_sequences': len(index['sequences']), 'rejected_sequences': len(index['rejected']),
        'encoding': encoded, 'view': str(view_root / 'view.json'),
        'natural_window_counts': view['natural_window_counts'],
        'quality_preserved': True, 'policy_independent_latents': True,
        'stages': {'prepare_seconds': prepared['prepare_seconds'],
                   'encode_seconds': encode_seconds, 'view_seconds': view_seconds},
        'elapsed_seconds_after_preparation': time.perf_counter() - started,
        'finished_at': datetime.now().astimezone().isoformat()}
    report_path = root / ('RUN_' + config['policy']['version'] + '.json')
    write_json(report_path, result)
    # Only newly produced job members are published here; inherited WMData is read-only.
    paths = {path for path in root.rglob('*') if path.is_file()}
    # BOS directory listings can lag the just-written final report.
    paths.add(report_path)
    members = [{'path': str(path.relative_to(root)), 'size': path.stat().st_size}
               for path in sorted(paths)]
    receipt = {**result, 'identity': _identity(job, config), 'members': members}
    write_json(root / 'BATCH_JOB_COMPLETE.json', receipt)
    return result


def _serve_jobs(connection, config, device, encoder):
    connection.send({'event': 'ready', 'pid': os.getpid(), 'device': device})
    while True:
        started = time.perf_counter()
        prepared = connection.recv()
        wait_seconds = time.perf_counter() - started
        if prepared is None:
            connection.send({'event': 'stopped', 'pid': os.getpid(), 'device': device,
                             'model_load_count': encoder.model_load_count,
                             'jobs_encoded': encoder.jobs_encoded})
            return
        result = _run_prepared(prepared, config, encoder)
        result['ready_wait_seconds'] = wait_seconds
        connection.send({'event': 'complete', 'id': prepared['job']['id'], 'result': result})


def _gpu_worker(connection, config, device):
    # This module imports no Torch. Each spawned process binds its GPU first.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
    configure_worker_cpu()
    from .encode import PersistentEncoder

    try:
        with PersistentEncoder(config['encoding']) as encoder:
            _serve_jobs(connection, config, device, encoder)
    except Exception as error:
        # Exit after the first error; no new work reaches a potentially bad context.
        connection.send({'event': 'worker_failed', 'pid': os.getpid(), 'device': device,
                         'error_type': type(error).__name__, 'error': str(error),
                         'traceback': traceback.format_exc()})
        raise
    finally:
        connection.close()


def _idle_devices(devices):
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    applications = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                            '--format=csv,noheader'], text=True)
    occupied = {line.split(',')[0].strip() for line in applications.splitlines() if line.strip()}
    by_index = {}
    for line in rows.splitlines():
        index, uuid, memory = [value.strip() for value in line.split(',')]
        by_index[int(index)] = (uuid, int(memory))
    for device in devices:
        uuid, memory = by_index[device]
        if uuid in occupied or memory > 256:
            raise RuntimeError(f'Allocated GPU {device} is occupied; batch was not launched')
    return {'gpu_rows': rows, 'compute_apps': applications}


def batch_run(config, *, resume=False, worker_entry=None, prepare_entry=None):
    """Run one node only; explicit injected CPU functions are for controller tests.

    CPU preparation futures plus prepared packages never exceed the configured
    prefetch budget. Device processes independently request their next job;
    preparation overlaps encoding without a global batch barrier. Failed IDs
    and unprocessed work remain explicit and successful outputs are preserved.
    """
    started = time.perf_counter()
    devices, jobs = config['devices'], config['jobs']
    if (not devices or any(type(device) is not int or device < 0 for device in devices)
            or len(set(devices)) != len(devices)):
        raise ValueError('devices must be distinct allocated physical GPU indices')
    if config['prepare_workers'] <= 0 or config['prefetch_packages'] <= 0:
        raise ValueError('preparation and prefetch counts must be positive')
    ids = [job['id'] for job in jobs]
    if len(set(ids)) != len(ids) or any(Path(identifier).name != identifier or identifier in ('', '.', '..') for identifier in ids):
        raise ValueError('job IDs must be unique single path components')
    root = Path(config['output_root']).absolute()
    if root.exists() and not resume:
        raise FileExistsError('Batch output exists; explicitly resume: ' + str(root))
    preflight = {'mode': 'verified cache reuse; no GPU launch'}
    root.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime('attempt_%Y%m%dT%H%M%S_%f')
    run = root / run_name
    run.mkdir()
    write_json(run / 'config.json', config)
    write_json(run / 'preflight.json', preflight)
    completed, reused, failures, worker_errors, stopped = [], [], [], [], []
    pending = deque()
    for job in jobs:
        job_root = root / 'jobs' / job['id']
        receipt = verified_job(job, config, job_root) if resume else False
        if receipt:
            reused.append({'id': job['id'], 'receipt': str(job_root / 'BATCH_JOB_COMPLETE.json')})
        else:
            pending.append(job)
    if not pending:
        result = {'status': 'pass', 'jobs': len(jobs), 'successful_jobs': 0,
                  'reused_jobs': reused, 'failed_jobs': [], 'unprocessed': [],
                  'worker_errors': [], 'workers_started': 0,
                  'elapsed_seconds': time.perf_counter() - started}
        write_json(run / 'summary.json', result)
        write_json(root / 'LATEST_ATTEMPT.json', {'path': str(run), 'status': result['status']})
        return result
    preflight = _idle_devices(devices) if worker_entry is None else {'mode': 'explicit CPU controller test'}
    write_json(run / 'preflight.json', preflight)
    context = mp.get_context('spawn')
    workers, futures, ready, waiting, closing = {}, {}, deque(), deque(), set()
    worker_config = {name: config[name] for name in
                     ('prepare_options', 'encoding', 'policy', 'context_config')}
    for device in devices:
        parent, child = context.Pipe()
        process = context.Process(target=worker_entry or _gpu_worker,
                                  args=(child, worker_config, device))
        process.start()
        child.close()
        workers[parent] = {'process': process, 'device': device, 'job': None}
    pool = ProcessPoolExecutor(max_workers=config['prepare_workers'], mp_context=context)
    prefetch_peak = 0
    updated = 0.0
    while workers:
        while pending and len(futures) + len(ready) < config['prefetch_packages']:
            job = pending.popleft()
            future = pool.submit(prepare_entry or _prepare_job, job, worker_config,
                                 str(root / 'jobs' / job['id']))
            futures[future] = job
        prefetch_peak = max(prefetch_peak, len(futures) + len(ready))
        for future in [future for future in futures if future.done()]:
            job = futures.pop(future)
            try:
                prepared = future.result()
            except Exception as error:
                failure = {'id': job['id'], 'stage': 'prepare', 'error_type': type(error).__name__,
                           'error': str(error), 'traceback': traceback.format_exc()}
                failures.append(failure)
                write_json(run / 'failures' / (job['id'] + '.json'), failure)
            else:
                ready.append(prepared)
        while waiting and ready:
            connection = waiting.popleft()
            prepared = ready.popleft()
            workers[connection]['job'] = prepared['job']
            connection.send(prepared)
        if not pending and not futures and not ready:
            while waiting:
                connection = waiting.popleft()
                connection.send(None)
                closing.add(connection)
        for connection in wait(list(workers), timeout=0.1):
            item = workers[connection]
            try:
                message = connection.recv()
            except EOFError:
                item['process'].join()
                if item['job'] is not None:
                    failure = {'id': item['job']['id'], 'stage': 'worker_exited',
                               'device': item['device'], 'exitcode': item['process'].exitcode}
                    failures.append(failure)
                    write_json(run / 'failures' / (failure['id'] + '.json'), failure)
                elif connection not in closing:
                    worker_errors.append({'device': item['device'], 'stage': 'worker_exited_without_job',
                                          'exitcode': item['process'].exitcode})
                waiting = deque(c for c in waiting if c is not connection)
                closing.discard(connection)
                connection.close()
                del workers[connection]
                continue
            event = message['event']
            if event == 'ready':
                waiting.append(connection)
            elif event == 'complete':
                completed.append(message['result'])
                write_json(run / 'completed' / (message['id'] + '.json'), message['result'])
                item['job'] = None
                waiting.append(connection)
            elif event == 'worker_failed':
                if item['job'] is not None:
                    failure = {'id': item['job']['id'], 'stage': 'encode_or_view', **message}
                    failures.append(failure)
                    write_json(run / 'failures' / (failure['id'] + '.json'), failure)
                    item['job'] = None
                else:
                    worker_errors.append(message)
                closing.add(connection)
            elif event == 'stopped':
                stopped.append(message)
        elapsed = time.perf_counter() - started
        if elapsed - updated >= 2.0:
            write_json(run / 'status.json', {'complete': False, 'elapsed_seconds': elapsed,
                'successful_jobs': len(completed), 'reused_jobs': len(reused),
                'failed_jobs': len(failures), 'live_workers': len(workers),
                'preparing_jobs': len(futures), 'prepared_jobs': len(ready),
                'not_prepared_jobs': len(pending), 'in_flight': [
                    {'pid': item['process'].pid, 'device': item['device'],
                     'id': item['job']['id'] if item['job'] is not None else None}
                    for item in workers.values()]})
            updated = elapsed
    # At most prefetch_packages CPU tasks remain after all GPU workers exit.
    # Let already-running preparation finish; do not terminate other processes.
    pool.shutdown(wait=True, cancel_futures=True)
    finished_ids = {job['id'] for job in completed + reused + failures}
    unprocessed = [job for job in jobs if job['id'] not in finished_ids]
    result = {'status': 'pass' if not failures and not worker_errors and not unprocessed else 'failed',
        'jobs': len(jobs), 'successful_jobs': len(completed), 'reused_jobs': reused,
        'failed_jobs': failures, 'worker_errors': worker_errors, 'unprocessed': unprocessed,
        'workers_started': len(devices), 'workers': stopped,
        'prefetch_packages': config['prefetch_packages'], 'prefetch_peak': prefetch_peak,
        'elapsed_seconds': time.perf_counter() - started,
        'timing_scope': 'worker startup, CPU preparation/quality copy, persistent VAE encode, view/write and worker shutdown; overlapping stages are not summed',
        'completed': completed}
    write_json(run / 'summary.json', result)
    write_json(run / 'status.json', {**result, 'complete': True})
    write_json(root / 'LATEST_ATTEMPT.json', {'path': str(run), 'status': result['status']})
    return result
