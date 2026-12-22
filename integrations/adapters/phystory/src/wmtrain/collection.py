"""Lazy collections of Policy views; latent caches never bypass their Policy."""
from bisect import bisect_right
from collections import OrderedDict
import operator

from .sampler import PolicyDataset, load_policy_view


class PolicyCollectionDataset:
    """Read an explicit collection index with at most two resident Policy views.

    The manifest seed is metadata for the training sampler, not an implicit
    shuffle. Partial collections require explicit opt-in for validation reads.
    Natural histories select only the requested sample. Fixed-quota views
    retain their compact eligible positions across view-cache eviction.
    """

    def __init__(self, index, *, path_map=None, allow_partial=False):
        self.index, self.path_map, self.index_path = load_policy_view(index, path_map)
        if self.index['format'] != 'wmtrain_policy_collection_v1':
            raise ValueError('unsupported Policy collection format')
        if ('training_ready' in self.index and not self.index['training_ready']
                and not allow_partial):
            raise ValueError('Policy collection is incomplete; allow_partial=True is for validation reads only')
        self.experiment_id = self.index['experiment_id']
        self.shuffle_seed = self.index['shuffle_seed']
        self.split = self.index['split']
        self.records = self.index['records']
        self._ends, self._views = [], OrderedDict()
        self._sample_indices = {}
        total = 0
        for record in self.records:
            count = record['sample_count']
            if type(count) is not int or count < 0:
                raise ValueError('collection sample_count must be a nonnegative integer')
            total += count
            self._ends.append(total)
        self._length = total

    def __len__(self):
        return self._length

    def _dataset(self, record):
        path = record['view_path']
        if path not in self._views:
            indices = self._sample_indices[path] if path in self._sample_indices else None
            dataset = PolicyDataset(path, path_map=self.path_map,
                                    defer_selection=True, sample_indices=indices)
            if len(dataset) != record['sample_count']:
                raise ValueError('Policy view sample_count differs for job ' + record['job_id'])
            self._sample_indices[path] = dataset.sample_indices
            self._views[path] = dataset
            if len(self._views) > 2:
                self._views.popitem(last=False)
        self._views.move_to_end(path)
        return self._views[path]

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError('Policy collection sample index out of range')
        position = bisect_right(self._ends, index)
        start = self._ends[position - 1] if position else 0
        return self._dataset(self.records[position])[index - start]
