"""Causal fixed-quota or natural Context sampling over immutable latent caches."""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np


def _vector(values, name, *, strict=True):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in 'iu':
        raise ValueError(name + ' must be an integer vector')
    values = values.astype(np.int64, copy=False)
    differences = np.diff(values)
    if np.any(differences <= 0 if strict else differences < 0):
        raise ValueError(name + ' must increase')
    return values


def _coverage(timestamps, intervals):
    difference = np.zeros(len(timestamps) + 1, dtype=np.int32)
    if intervals:
        bounds = np.asarray(intervals, dtype=np.int64)
        left = np.searchsorted(timestamps, bounds[:, 0], side='left')
        right = np.searchsorted(timestamps, bounds[:, 1], side='left')
        np.add.at(difference, left, 1)
        np.add.at(difference, right, -1)
    return np.cumsum(difference[:-1]) > 0


def _uniform_time_rows(rows, timestamps, count):
    if count == 0:
        return rows[:0]
    times = timestamps[rows]
    if count == 1:
        return rows[len(rows) // 2:len(rows) // 2 + 1]
    queries = np.linspace(times[0], times[-1], count)
    right = np.clip(np.searchsorted(times, queries), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(queries - times[left] <= times[right] - queries, left, right)
    # Keep nearest-time selection ordered and unique when irregular times cluster.
    steps = np.arange(count)
    positions = np.maximum.accumulate(nearest - steps) + steps
    positions = np.minimum(positions, len(rows) - count + steps)
    return rows[positions]


def select_context(report, memory_timestamps_ns, memory_frame_indices, target_id, config):
    """Select fixed B/C quotas or a recent natural mixture without tensor reads.

    Times use the same canonical source clock as the quality windows. The
    optional context_before_ns can precede the window start for a VAE anchor.
    Context windows must finish by that cutoff; A/review overlap always blocks.
    Fixed-quota shortages withhold Targets; natural mode keeps short histories.
    """
    return ContextIndex(report, memory_timestamps_ns, memory_frame_indices).select(target_id, config)


class ContextIndex:
    """Precompute window-to-memory eligibility once per sequence and Policy."""

    def __init__(self, report, memory_timestamps_ns, memory_frame_indices):
        self.timestamps = _vector(memory_timestamps_ns, 'memory timestamps', strict=False)
        self.frames = _vector(memory_frame_indices, 'memory frame indices')
        if len(self.timestamps) != len(self.frames):
            raise ValueError('memory timestamps and frame indices differ in length')
        self.scope = report['scope']
        self.windows = {window['id']: window for window in report['windows']}
        if len(self.windows) != len(report['windows']):
            raise ValueError('Target ID must identify exactly one policy window')
        self.b_ready = np.full(len(self.timestamps), np.iinfo(np.int64).max, dtype=np.int64)
        self.c_ready = self.b_ready.copy()
        forbidden = []
        for window in report['windows']:
            start, end = window['start_ns'], window['end_ns']
            if start < self.scope['start_ns'] or end > self.scope['end_ns'] or start >= end:
                raise ValueError('policy window escapes its continuous segment')
            category = window['class']
            if category in ('A', None) or not window['context_eligible']:
                forbidden.append((start, end))
            elif category in ('B', 'C'):
                left, right = np.searchsorted(self.timestamps, [start, end], side='left')
                readiness = self.b_ready if category == 'B' else self.c_ready
                np.minimum(readiness[left:right], end, out=readiness[left:right])
            else:
                raise ValueError('unknown window class')
        self.blocked = _coverage(self.timestamps, forbidden)

    def select(self, target_id, config):
        if target_id not in self.windows:
            raise ValueError('Target ID must identify exactly one policy window')
        return _select_index(self, self.windows[target_id], config)


def _select_index(index, target, config):
    timestamps, frames, scope = index.timestamps, index.frames, index.scope
    target_id = target['id']
    mode = config['mode'] if 'mode' in config else 'fixed'
    if mode not in ('fixed', 'natural'):
        raise ValueError('Context mode must be fixed or natural')
    count, span = config['context_frames'], config['history_span_ns']
    if type(count) is not int or count < 0 or type(span) is not int or span <= 0:
        raise ValueError('context_frames must be nonnegative and history_span_ns positive')
    if mode == 'fixed':
        fraction = config['b_fraction']
        if isinstance(fraction, bool) or not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('b_fraction must be finite and between zero and one')
    elif 'b_fraction' in config:
        raise ValueError('natural Context mode has no B fraction quota')
    if mode == 'natural' and config['selection'] != 'recent':
        raise ValueError('natural Context selection must be recent')
    if target['class'] != 'C' or not target['target_eligible']:
        raise ValueError('only C windows can be Targets')
    cutoff = target['context_before_ns'] if 'context_before_ns' in target else target['start_ns']
    if type(cutoff) is not int or cutoff > target['start_ns']:
        raise ValueError('context cutoff must not follow the Target window start')
    if target['start_ns'] < scope['start_ns'] or target['end_ns'] > scope['end_ns']:
        raise ValueError('Target window escapes its continuous segment')
    lower = max(cutoff - span, scope['start_ns'])
    left, right = np.searchsorted(timestamps, [lower, cutoff], side='left')
    allowed = ~index.blocked[left:right]
    in_b = (index.b_ready[left:right] <= cutoff) & allowed
    # B wins B/C overlap: a downgraded observation is not silently treated as C.
    in_c = (index.c_ready[left:right] <= cutoff) & allowed & ~in_b
    candidates_b, candidates_c = np.flatnonzero(in_b) + left, np.flatnonzero(in_c) + left
    if mode == 'natural':
        candidates = np.flatnonzero(in_b | in_c) + left
        chosen = candidates[len(candidates) - min(count, len(candidates)):]
        selected_b = in_b[chosen - left]
        return {'status': 'ready', 'reason_codes': [], 'sampling_mode': 'natural',
                'target_id': target_id, 'cutoff_ns': cutoff, 'history_start_ns': lower,
                'requested_context_frames': count, 'requested_b_count': None,
                'requested_c_count': None, 'available_b_count': len(candidates_b),
                'available_c_count': len(candidates_c), 'memory_row_indices': chosen.tolist(),
                'frame_indices': frames[chosen].tolist(), 'timestamps_ns': timestamps[chosen].tolist(),
                'classes': np.where(selected_b, 'B', 'C').tolist(),
                'selected_b_count': int(np.count_nonzero(selected_b)),
                'selected_c_count': int(np.count_nonzero(~selected_b))}
    requested_b = int(round(count * fraction))
    requested_c = count - requested_b
    reasons = []
    if len(candidates_b) < requested_b:
        reasons.append('insufficient_B_context')
    if len(candidates_c) < requested_c:
        reasons.append('insufficient_C_context')
    result = {'status': 'withheld' if reasons else 'ready', 'reason_codes': reasons,
              'target_id': target_id, 'cutoff_ns': cutoff, 'history_start_ns': lower,
              'requested_context_frames': count, 'requested_b_count': requested_b,
              'requested_c_count': requested_c, 'available_b_count': len(candidates_b),
              'available_c_count': len(candidates_c), 'memory_row_indices': [],
              'frame_indices': [], 'timestamps_ns': [], 'classes': [],
              'selected_b_count': 0, 'selected_c_count': 0}
    if reasons:
        return result
    chosen_b = _uniform_time_rows(candidates_b, timestamps, requested_b)
    chosen_c = _uniform_time_rows(candidates_c, timestamps, requested_c)
    chosen = np.sort(np.concatenate((chosen_b, chosen_c)))
    result.update(memory_row_indices=chosen.tolist(), frame_indices=frames[chosen].tolist(),
                  timestamps_ns=timestamps[chosen].tolist(),
                  classes=np.where(in_b[chosen - left], 'B', 'C').tolist(),
                  selected_b_count=len(chosen_b), selected_c_count=len(chosen_c))
    return result


def load_policy_view(view, path_map=None):
    """Resolve only declared view/consumer mappings, including one mount hop.

    A saved view can map its original RAM cache to BOS. A consumer can then
    map that BOS mount to the current node. Compose destinations before the
    single prefix-remap pass so immutable bank paths resolve all the way there.
    """
    from .common import remap_paths

    supplied = {} if path_map is None else dict(path_map)
    if isinstance(view, (str, Path)):
        path = Path(remap_paths(str(view), supplied)).resolve()
        source = json.loads(path.read_text())
        view_path = str(path)
    else:
        source, view_path = view, None
    declared = source['path_map'] if 'path_map' in source else {}
    combined = {prefix: remap_paths(destination, supplied)
                for prefix, destination in declared.items()}
    combined.update(supplied)
    mapped = remap_paths(source, combined)
    if combined:
        mapped['path_map'] = combined
    return mapped, combined, view_path


class PolicyDataset:
    """Map-style training Dataset; a Policy view reuses the original cache.

    View samples name bank_path, sample_index, report_index, window_id and
    quality_refs. Source bank/tables use bounded per-process LRU caches.
    PyTorch imports are lazy so selecting indices does not require a GPU env.
    Standalone reads preselect all ready Targets. Collections defer natural
    selection, or reuse fixed-quota eligible positions from an earlier read.
    """

    def __init__(self, view, *, bank_cache_size=16, table_cache_size=16, path_map=None,
                 defer_selection=False, sample_indices=None):
        self.view, self.path_map, self.view_path = load_policy_view(view, path_map)
        if self.view['format'] != 'wmtrain_policy_view_v1':
            raise ValueError('unsupported policy view format')
        if bank_cache_size < 1 or table_cache_size < 1:
            raise ValueError('cache sizes must be positive')
        self._banks, self._tables, self._contexts = OrderedDict(), OrderedDict(), OrderedDict()
        self._bank_limit, self._table_limit = bank_cache_size, table_cache_size
        self.records, self.withheld, self.sample_indices = [], [], []
        config = self.view['context_config']
        natural = 'mode' in config and config['mode'] == 'natural'
        if sample_indices is not None or (defer_selection and natural):
            self.sample_indices = range(len(self.view['samples'])) if sample_indices is None else sample_indices
            self.records = None
            return
        for position, entry in enumerate(self.view['samples']):
            selected = self._select_sample(entry)
            if selected['status'] == 'ready':
                self.sample_indices.append(position)
                self.records.append((entry, selected))
            else:
                self.withheld.append({'window_id': entry['window_id'], **selected})

    def _select_sample(self, entry):
        sample = self._base_sample(entry)
        report = self.view['reports'][entry['report_index']]
        if (sample['video_name'] != report['scope']['segment_id']
                or sample['rgb_stream_id'] != report['scope']['rgb_stream_id']):
            raise ValueError('sample and Policy Dataset/camera/continuous segment differ')
        if 'trajectory_id' in report['scope'] and sample['trajectory_id'] != report['scope']['trajectory_id']:
            raise ValueError('sample and Policy trajectory differ')
        table = self._load(self._tables, sample['memory_table_cache_path'], self._table_limit)
        key = (entry['report_index'], sample['memory_table_cache_path'])
        if key not in self._contexts:
            self._contexts[key] = ContextIndex(report, table['source_timestamps_ns'], table['frame_indices'])
            if len(self._contexts) > self._table_limit:
                self._contexts.popitem(last=False)
        self._contexts.move_to_end(key)
        selected = self._contexts[key].select(entry['window_id'], self.view['context_config'])
        if (selected['status'] == 'ready'
                and any(frame >= sample['target_frame_indices'][0] for frame in selected['frame_indices'])):
            raise ValueError('Context frame must precede the actual VAE Target anchor')
        return selected

    def sample_record(self, index):
        if self.records is not None:
            return self.records[index]
        entry = self.view['samples'][self.sample_indices[index]]
        selected = self._select_sample(entry)
        if selected['status'] != 'ready':
            raise ValueError('Previously eligible Policy Context is no longer ready')
        return entry, selected

    @staticmethod
    def _load(cache, path, limit):
        import torch
        key = str(Path(path).resolve())
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = torch.load(key, map_location='cpu', weights_only=False)
        cache[key] = value
        if len(cache) > limit:
            cache.popitem(last=False)
        return value

    def _base_sample(self, entry):
        from .common import remap_paths
        bank = self._load(self._banks, entry['bank_path'], self._bank_limit)
        sample = bank[entry['sample_index']]
        return remap_paths(sample, self.path_map) if self.path_map else sample

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, index):
        import torch
        from wmtrain.model.dataset.sample_dataset import _materialize_indexed_latents, validate_chronological_frame_indices

        entry, selected = self.sample_record(index)
        sample = dict(self._base_sample(entry))
        if 'context_memory_prefix_end' in sample:
            del sample['context_memory_prefix_end']
        table = self._load(self._tables, sample['memory_table_cache_path'], self._table_limit)
        rows = torch.tensor(selected['memory_row_indices'], dtype=torch.int64)
        c2ws = torch.as_tensor(table['c2ws'], dtype=torch.float32).index_select(0, rows)
        anchor = torch.as_tensor(sample['anchor_c2w'], dtype=torch.float32)
        relative = torch.matmul(torch.linalg.inv(anchor).unsqueeze(0), c2ws)
        frames = selected['frame_indices']
        count = len(frames)
        sample.update(memory_storage='indices', context_latent_frame_indices=frames,
            context_keypoint_latent_frame_indices=frames, context_frame_indices=frames,
            context_pose=relative[:, :3, :].reshape(count, 12),
            context_valid_mask=torch.ones(count, dtype=torch.bool),
            memory_bin=count, memory_selected_count=count, memory_real_count=count,
            window_class='C', context_window_classes=selected['classes'],
            context_timestamps_ns=selected['timestamps_ns'], quality_refs=entry['quality_refs'],
            policy_version=self.view['policy_version'], policy_window_id=entry['window_id'])
        if self.view_path is not None:
            sample['policy_view_path'] = self.view_path
        sample = _materialize_indexed_latents(sample, entry['bank_path'])
        return validate_chronological_frame_indices(sample, entry['bank_path'],
            expected_slots=count, enforce_temporal_layout=True)
