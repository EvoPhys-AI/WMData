"""Prefix lookup, bounded lazy views, and actual Policy-preserving reads."""
from copy import deepcopy

import pytest

from wmtrain.collection import PolicyCollectionDataset
from wmtrain.common import remap_paths, write_json
from test_sampler import latent_view


def collection(records, **fields):
    return {'format': 'wmtrain_policy_collection_v1', 'experiment_id': 'policy_group_2',
            'shuffle_seed': 20260913, 'split': 'train', 'records': records, **fields}


def record(name, count):
    return {'job_id': name, 'family': 'xr_headset', 'view_path': '/views/' + name,
            'sample_count': count}


@pytest.fixture
def fake_views(monkeypatch):
    counts, calls = {'a': 2, 'b': 1, 'c': 1}, []

    class View:
        def __init__(self, path, *, path_map, defer_selection, sample_indices):
            self.path, self.path_map = path, path_map
            self.sample_indices = range(counts[path.rsplit('/', 1)[-1]])
            calls.append(path)

        def __len__(self):
            return counts[self.path.rsplit('/', 1)[-1]]

        def __getitem__(self, index):
            return self.path, index, self.path_map

    monkeypatch.setattr('wmtrain.collection.PolicyDataset', View)
    return calls


def test_collection_prefix_lookup_skips_zero_counts_and_supports_negative_indices(fake_views):
    supplied = collection([record('empty-first', 0), record('a', 2), record('empty-middle', 0),
                           record('b', 1), record('empty-last', 0)])
    dataset = PolicyCollectionDataset(supplied)
    assert len(dataset) == 3 and fake_views == []
    assert dataset[0][:2] == ('/views/a', 0)
    assert dataset[1][:2] == ('/views/a', 1)
    assert dataset[2][:2] == dataset[-1][:2] == ('/views/b', 0)
    assert dataset[-3][:2] == ('/views/a', 0)
    assert fake_views == ['/views/a', '/views/b']
    for index in (-4, 3):
        with pytest.raises(IndexError):
            dataset[index]


def test_collection_keeps_only_two_LRU_views(fake_views):
    dataset = PolicyCollectionDataset(collection([record('a', 2), record('b', 1), record('c', 1)]))
    for index in (0, 2, 0, 3, 2):
        dataset[index]
    assert fake_views == ['/views/a', '/views/b', '/views/c', '/views/b']
    assert list(dataset._views) == ['/views/c', '/views/b']


def test_collection_checks_declared_count_when_view_first_loads(fake_views):
    dataset = PolicyCollectionDataset(collection([record('a', 1)]))
    assert len(dataset) == 1 and fake_views == []
    with pytest.raises(ValueError, match='sample_count differs'):
        dataset[0]
    assert fake_views == ['/views/a'] and dataset._views == {}


def test_empty_collection_does_not_open_any_view(fake_views):
    for records in ([], [record('empty', 0)]):
        dataset = PolicyCollectionDataset(collection(records))
        assert len(dataset) == 0
        with pytest.raises(IndexError):
            dataset[-1]
    assert fake_views == []


@pytest.mark.parametrize('count', [-1, 0.5, True])
def test_invalid_declared_counts_fail_without_loading_views(fake_views, count):
    with pytest.raises(ValueError, match='sample_count'):
        PolicyCollectionDataset(collection([record('a', count)]))
    assert fake_views == []


def test_partial_collections_require_explicit_validation_opt_in(fake_views):
    supplied = collection([record('a', 2)], training_ready=False, validation_pending=True)
    with pytest.raises(ValueError, match='incomplete'):
        PolicyCollectionDataset(supplied)
    dataset = PolicyCollectionDataset(supplied, allow_partial=True)
    assert dataset[0][:2] == ('/views/a', 0)
    ready = PolicyCollectionDataset(collection([record('a', 2)], training_ready=True,
                                               validation_pending=True))
    assert len(ready) == 2


def test_collection_format_is_explicit(fake_views):
    supplied = collection([])
    supplied['format'] = 'latent_index'
    with pytest.raises(ValueError, match='format'):
        PolicyCollectionDataset(supplied)


def test_collection_preserves_metadata_without_implicitly_shuffling(fake_views):
    supplied = collection([record('a', 2)], experiment_id='policy_group_8',
                          shuffle_seed=20261024, split='validation')
    before = deepcopy(supplied)
    dataset = PolicyCollectionDataset(supplied)
    assert dataset.experiment_id == 'policy_group_8'
    assert dataset.shuffle_seed == 20261024 and dataset.split == 'validation'
    assert dataset[0][1] == 0 and dataset[1][1] == 1
    assert supplied == before


def test_actual_collection_uses_Policy_filter_and_DataLoader(latent_view, tmp_path):
    from torch.utils.data import DataLoader

    view, bank, _ = latent_view
    original = bank.read_bytes()
    view_path = tmp_path / 'view.json'
    write_json(view_path, view)
    supplied = collection([{**record('actual', 1), 'view_path': str(view_path)}], training_ready=True)
    index_path = tmp_path / 'collection.json'
    write_json(index_path, supplied)
    dataset = PolicyCollectionDataset(index_path)
    sample = next(iter(DataLoader(dataset, batch_size=None)))
    assert sample['context_frame_indices'] == [0, 35, 40, 75]
    assert sample['context_window_classes'] == ['B', 'B', 'C', 'C']
    assert sample['quality_refs'] == view['samples'][0]['quality_refs']
    assert sample['window_class'] == 'C'
    assert bank.read_bytes() == original


def test_collection_path_map_reaches_view_files_and_immutable_bank(latent_view, tmp_path):
    import torch

    view, bank, _ = latent_view
    logical = '/logical-training-root'
    runtime = str(tmp_path)
    torch.save(remap_paths(torch.load(bank, map_location='cpu', weights_only=False),
                          {runtime: logical}), bank)
    view_path = tmp_path / 'view.json'
    write_json(view_path, remap_paths(view, {runtime: logical}))
    index_path = tmp_path / 'collection.json'
    write_json(index_path, collection([{**record('actual', 1), 'view_path': logical + '/view.json'}]))
    dataset = PolicyCollectionDataset(logical + '/collection.json', path_map={logical: runtime})
    assert dataset[0]['context_frame_indices'] == [0, 35, 40, 75]


def test_saved_collection_mapping_is_forwarded_to_Policy_bank(latent_view, tmp_path):
    import torch

    view, bank, _ = latent_view
    logical = '/saved-logical-root'
    runtime = str(tmp_path)
    torch.save(remap_paths(torch.load(bank, map_location='cpu', weights_only=False),
                          {runtime: logical}), bank)
    view_path = tmp_path / 'view.json'
    write_json(view_path, remap_paths(view, {runtime: logical}))
    supplied = collection([{**record('actual', 1), 'view_path': logical + '/view.json'}],
                          path_map={logical: runtime})
    dataset = PolicyCollectionDataset(supplied)
    assert dataset[0]['context_latents'].reshape(-1).tolist() == [0, 35, 40, 75]
