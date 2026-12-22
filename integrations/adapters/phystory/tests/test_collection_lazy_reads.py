"""Collection eviction must not repeat whole-view Context selection."""
from copy import deepcopy

import pytest
torch = pytest.importorskip("torch")

from wmtrain.collection import PolicyCollectionDataset
from wmtrain.common import write_json
from wmtrain.sampler import ContextIndex, PolicyDataset
from test_sampler import latent_view


def multi_target_view(source, count=7):
    supplied = deepcopy(source)
    supplied['context_config'] = {'mode': 'natural', 'selection': 'recent',
                                  'context_frames': 512, 'history_span_ns': 1000}
    original = supplied['samples'][0]
    target = supplied['reports'][0]['windows'][-1]
    supplied['samples'] = []
    for position in range(count):
        name = 'target-' + str(position)
        supplied['reports'][0]['windows'].append({**target, 'id': name})
        supplied['samples'].append({**original, 'window_id': name,
            'quality_refs': {'manifest': 'quality/manifest.json', 'target': position}})
    return supplied


def collection(tmp_path, views, counts=None):
    records = []
    for position, view in enumerate(views):
        path = tmp_path / ('view-' + str(position) + '.json')
        write_json(path, view)
        records.append({'job_id': 'job-' + str(position), 'family': 'xr_headset',
                        'view_path': str(path),
                        'sample_count': len(view['samples']) if counts is None else counts[position]})
    path = tmp_path / 'index.json'
    write_json(path, {'format': 'wmtrain_policy_collection_v1',
        'experiment_id': 'lazy-regression', 'split': 'train', 'shuffle_seed': 20260913,
        'training_ready': True, 'records': records})
    return PolicyCollectionDataset(path)


def count_selections(monkeypatch):
    selected = []
    original = ContextIndex.select

    def counted(self, target, config):
        selected.append(target)
        return original(self, target, config)

    monkeypatch.setattr(ContextIndex, 'select', counted)
    return selected


def assert_sample_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        left, right = actual[name], expected[name]
        if isinstance(left, torch.Tensor):
            assert torch.equal(left, right), name
        elif isinstance(left, dict):
            assert_sample_equal(left, right)
        else:
            assert left == right, name


def test_natural_collection_selects_only_the_requested_target(latent_view, tmp_path, monkeypatch):
    source, _, _ = latent_view
    view = multi_target_view(source)
    dataset = collection(tmp_path, [view])
    calls = count_selections(monkeypatch)
    reader = dataset._dataset(dataset.records[0])
    assert len(reader) == 7 and calls == []
    assert isinstance(reader.sample_indices, range)
    supplied = dataset[4]
    assert calls == ['target-4']
    assert supplied['policy_window_id'] == 'target-4'
    assert supplied['quality_refs']['target'] == 4
    assert not torch.cuda.is_initialized()


def test_natural_eviction_selection_cost_tracks_requests_not_view_size(
    latent_view, tmp_path, monkeypatch,
):
    source, _, _ = latent_view
    views = [multi_target_view(source, count=9) for _ in range(4)]
    dataset = collection(tmp_path, views)
    calls = count_selections(monkeypatch)
    requested = [0, 10, 20, 30, 4, 14, 24, 34, 0]
    for count, index in enumerate(requested, start=1):
        supplied = dataset[index]
        assert supplied['policy_window_id'] == 'target-' + str(index % 9)
        assert len(calls) == count
        assert len(dataset._views) <= 2
    assert calls == ['target-' + str(index % 9) for index in requested]


def test_lazy_natural_materialization_matches_eager_reader(latent_view, tmp_path):
    source, _, _ = latent_view
    view = multi_target_view(source, count=5)
    dataset = collection(tmp_path, [view])
    eager = PolicyDataset(dataset.records[0]['view_path'])
    assert len(eager.records) == 5 and eager.withheld == []
    for index in [4, 0, 2, 1, 3]:
        assert_sample_equal(dataset[index], eager[index])


def test_fixed_withheld_positions_survive_view_eviction(latent_view, tmp_path, monkeypatch):
    source, _, _ = latent_view
    view = deepcopy(source)
    first = {**view['reports'][0]['windows'][-1], 'id': 'too-early',
             'start_ns': 0, 'end_ns': 1, 'context_before_ns': 0}
    view['reports'][0]['windows'].append(first)
    original = view['samples'][0]
    view['samples'].insert(0, {**original, 'window_id': 'too-early'})
    dataset = collection(tmp_path, [view, view, view], counts=[1, 1, 1])
    eager = PolicyDataset(dataset.records[0]['view_path'])
    assert eager.sample_indices == [1]
    assert eager.withheld[0]['window_id'] == 'too-early'
    expected = eager[0]
    calls = count_selections(monkeypatch)
    assert_sample_equal(dataset[0], expected)
    assert calls == ['too-early', 'target']
    dataset[1]
    dataset[2]
    assert dataset.records[0]['view_path'] not in dataset._views
    calls.clear()
    assert_sample_equal(dataset[0], expected)
    assert calls == ['target']
    reader = dataset._dataset(dataset.records[0])
    assert reader.sample_indices == [1]
    assert len(dataset) == 3 and len(reader) == 1


@pytest.mark.parametrize('mode', ['natural', 'fixed'])
def test_collection_preserves_declared_sample_count_check(latent_view, tmp_path, mode):
    source, _, _ = latent_view
    view = multi_target_view(source, count=3) if mode == 'natural' else source
    actual = len(view['samples'])
    dataset = collection(tmp_path, [view], counts=[actual + 1])
    with pytest.raises(ValueError, match='sample_count differs for job job-0'):
        dataset[0]
