"""Re-evaluate policies and create training views without running VAE encoding."""
from pathlib import Path
import time

import numpy as np

from .bindings import resolve_bindings
from .common import bootstrap_model, read_json, write_json


def validate_consumed_bindings(package, resolved, metadata):
    """Quality gates must describe the hand source actually consumed by the model."""
    selected = set(metadata['hand_stream_ids'])
    for alias, binding in resolved.items():
        quality = package.streams_by_id[binding['stream_id']]
        target = package.streams_by_id[binding['target_stream_id']]
        if target['modality'] == 'hand' and target['stream_id'] not in selected:
            raise ValueError(alias + ': Hand quality target is not a selected model Hand Stream')
        if target['modality'] == 'rgb':
            provenance = package.provenance_by_id[quality['provenance_id']]
            supports = [package.streams_by_id[ref['object_id']]
                        for ref in provenance['source_refs'][1:] if ref['kind'] == 'wmdata_stream']
            if any(stream['modality'] == 'hand' and stream['stream_id'] not in selected for stream in supports):
                raise ValueError(alias + ': RGB-bound Hand evidence uses an unselected Hand source')


def build_view(plan_index, policy, cache_root, destination, context_config, *, package_cache=None):
    bootstrap_model()
    from wmtrain.model.preprocess.wmdata_common import target_frame_indices, sample_id, SECTION_STEP
    from wmtrain.model.preprocess.wmdata_reader import WMDataPackage
    from .policy import classify_windows
    from .quality import read_bindings

    started = time.perf_counter()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    packages = {} if package_cache is None else package_cache
    reports, samples = [], []
    totals = dict(A=0, B=0, C=0, withheld=0, total=0)
    for metadata in plan_index['sequences']:
        source = metadata['quality_root']
        if source not in packages:
            packages[source] = WMDataPackage(Path(source))
        package = packages[source]
        with np.load(metadata['timeline_path']) as archive:
            model_times = archive['model_timestamps_ns']
            source_times = archive['source_timestamps_ns']
        trajectory = metadata['trajectory_index']
        rgb_sid = metadata['rgb_stream_id']
        rgb = next(s for s in package.streams if s['stream_id'] == rgb_sid)
        rgb_times = package.video_descriptor(rgb)['timestamps_ns']
        resolved = resolve_bindings(package, policy['bindings'], trajectory, rgb_sid)
        validate_consumed_bindings(package, resolved, metadata)
        columns = read_bindings(package, resolved, trajectory, rgb_sid)
        scope = {'dataset_id': metadata['dataset_id'], 'dataset_version': metadata['dataset_version'],
                 'trajectory_index': trajectory, 'trajectory_id': metadata['trajectory_id'],
                 'rgb_stream_id': rgb_sid, 'segment_id': metadata['sequence_id'],
                 'start_ns': int(source_times[0]), 'end_ns': int(source_times[-1]) + 1}
        windows = []
        for clip in range((metadata['model_frame_count'] - 1) // SECTION_STEP):
            frames = target_frame_indices(clip)
            # Later target clips also depend on the previous three source frames
            # through the original VAE anchor convention.
            begin, end = min(frames[0], clip * SECTION_STEP), (clip + 1) * SECTION_STEP
            windows.append({'id': sample_id(metadata['sequence_id'], clip),
                'start_ns': int(source_times[begin]), 'end_ns': int(source_times[end]) + 1,
                'context_before_ns': int(source_times[frames[0]]), 'clip_index': clip})
        effective_policy = {**policy, 'bindings': resolved}
        report = classify_windows(rgb_times, columns, windows, effective_policy, scope=scope)
        report['policy_template'] = policy
        report['quality_root'] = source
        report_index = len(reports)
        reports.append(report)
        for key in totals:
            totals[key] += report['counts'][key]
        width, height = metadata['output_resolution']
        bank_path = Path(cache_root).resolve() / f'{width}x{height}' / 'samples' / (metadata['sequence_id'] + '.pt')
        for window in report['windows']:
            if window['class'] == 'C':
                samples.append({'bank_path': str(bank_path), 'sample_index': window['clip_index'],
                    'report_index': report_index, 'window_id': window['id'],
                    'quality_refs': {'root': source, 'timeline': metadata['timeline_path'],
                                     'bindings': resolved}})
    view = {'format': 'wmtrain_policy_view_v1', 'policy_version': policy['version'],
            'policy': policy, 'context_config': context_config, 'reports': reports,
            'samples': samples, 'natural_window_counts': totals,
            'latent_cache_root': str(Path(cache_root).resolve()), 'vae_calls': 0,
            'elapsed_seconds': time.perf_counter() - started,
            'note': 'C candidates only; PolicyDataset additionally withholds fixed Context budget shortfalls.'}
    write_json(destination / 'view.json', view)
    for category in ('A', 'B', 'C'):
        write_json(destination / (category + '.json'), [
            {'report_index': position, 'scope': report['scope'], **window}
            for position, report in enumerate(reports) for window in report['windows']
            if window['class'] == category])
    write_json(destination / 'review.json', [
        {'report_index': position, 'scope': report['scope'], **window}
        for position, report in enumerate(reports) for window in report['windows']
        if window['class'] is None])
    write_json(destination / 'summary.json', {key: view[key] for key in
        ('policy_version', 'natural_window_counts', 'elapsed_seconds', 'vae_calls')})
    return view
