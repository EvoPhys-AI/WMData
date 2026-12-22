"""Fixed-use classes, causal Context budgets and actual indexed loader gates."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from wmtrain.sampler import ContextIndex, PolicyDataset, select_context


TASK = Path(__file__).resolve().parents[1]


def window(identifier, start, end, category):
    return {'id': identifier, 'start_ns': start, 'end_ns': end, 'class': category,
            'context_eligible': category in ('B', 'C'), 'target_eligible': category == 'C'}


def report():
    return {'scope': {'dataset_id': 'fixture', 'dataset_version': 'quality-v1',
                     'trajectory_index': 0, 'trajectory_id': 'recording',
                     'rgb_stream_id': 'rgb', 'segment_id': 'sequence',
                     'start_ns': 0, 'end_ns': 160},
            'windows': [window('B', 0, 40, 'B'), window('bad', 12, 18, 'A'),
                        window('review', 20, 24, None), window('C', 40, 80, 'C'),
                        window('not-yet-complete', 80, 110, 'C'),
                        window('target', 100, 133, 'C')]}


def configuration(**changes):
    return {'context_frames': 4, 'history_span_ns': 100, 'b_fraction': 0.5, **changes}


def test_context_is_past_B_and_C_and_A_review_overlaps_are_excluded():
    times = np.arange(0, 160, 5)
    selected = select_context(report(), times, times, 'target', configuration())
    assert selected['status'] == 'ready'
    assert selected['frame_indices'] == [0, 35, 40, 75]
    assert selected['classes'] == ['B', 'B', 'C', 'C']
    assert selected['selected_b_count'] == selected['selected_c_count'] == 2
    assert all(time < 100 for time in selected['timestamps_ns'])
    assert 15 not in selected['frame_indices'] and 20 not in selected['frame_indices']
    assert not any(80 <= time < 100 for time in selected['timestamps_ns'])


@pytest.mark.parametrize('target', ['B', 'bad', 'review'])
def test_non_C_never_becomes_Target(target):
    with pytest.raises(ValueError, match='only C'):
        select_context(report(), np.arange(160), np.arange(160), target, configuration())


def test_quotas_are_fixed_and_shortage_does_not_fill_B_from_C_or_pad():
    selected = select_context(report(), np.arange(0, 160, 5), np.arange(0, 160, 5),
                              'target', configuration(context_frames=16, b_fraction=0.75))
    assert selected['status'] == 'withheld'
    assert selected['reason_codes'] == ['insufficient_B_context']
    assert selected['requested_b_count'] == 12
    assert selected['frame_indices'] == selected['classes'] == []


def test_history_span_and_actual_VAE_anchor_are_both_respected():
    supplied = report()
    supplied['windows'][-1]['context_before_ns'] = 70
    selected = select_context(supplied, np.arange(160), np.arange(160), 'target',
                              configuration(history_span_ns=40, context_frames=2))
    assert selected['cutoff_ns'] == 70 and selected['history_start_ns'] == 30
    assert selected['status'] == 'withheld'
    assert selected['available_c_count'] == 0  # C window ends at80, afteranchor70.
    supplied['windows'][3]['end_ns'] = 65
    selected = select_context(supplied, np.arange(160), np.arange(160), 'target',
                              configuration(history_span_ns=40, context_frames=2))
    assert selected['status'] == 'ready'
    assert 30 <= selected['timestamps_ns'][0] < selected['timestamps_ns'][1] < 70


def test_half_open_A_and_B_over_C_overlap_have_deterministic_precedence():
    supplied = report()
    supplied['windows'] = [window('old-C', 0, 40, 'C'), window('B', 0, 20, 'B'),
                           window('A', 10, 20, 'A'), window('target', 100, 133, 'C')]
    selected = select_context(supplied, np.arange(0, 160, 10), np.arange(0, 160, 10),
                              'target', configuration(context_frames=2))
    assert selected['frame_indices'][0] == 0
    assert selected['classes'] == ['B', 'C']
    assert selected['frame_indices'][1] in (20, 30)


def test_precomputed_context_index_matches_stateless_for_multiple_targets():
    supplied = report()
    supplied['windows'].append(window('target-later', 135, 160, 'C'))
    times = np.arange(0, 160, 5)
    indexed = ContextIndex(supplied, times, times)
    for identifier in ('target', 'target-later'):
        assert indexed.select(identifier, configuration()) == select_context(
            supplied, times, times, identifier, configuration())


def test_indexed_eligibility_matches_independent_scalar_window_oracle():
    random = np.random.default_rng(20261023)
    times = np.arange(160)
    for case in range(80):
        supplied = report()
        supplied['windows'] = [window('target', 120, 150, 'C')]
        for index in range(20):
            start = int(random.integers(0, 119))
            end = min(start + int(random.integers(1, 35)), 160)
            category = ('A', 'B', 'C', None)[int(random.integers(4))]
            supplied['windows'].append(window('w' + str(index), start, end, category))
        config = configuration(context_frames=4, history_span_ns=90)
        selected = select_context(supplied, times, times, 'target', config)
        expected = {'B': [], 'C': []}
        for time in range(30, 120):
            containing = [w for w in supplied['windows'] if w['start_ns'] <= time < w['end_ns']]
            if any(w['class'] in ('A', None) or not w['context_eligible'] for w in containing):
                continue
            eligible = {w['class'] for w in containing
                        if w['end_ns'] <= 120 and w['context_eligible']}
            category = 'B' if 'B' in eligible else 'C' if 'C' in eligible else None
            if category is not None:
                expected[category].append(time)
        assert selected['available_b_count'] == len(expected['B']), case
        assert selected['available_c_count'] == len(expected['C']), case
        if selected['status'] == 'ready':
            assert len(selected['frame_indices']) == 4
            for time, category in zip(selected['timestamps_ns'], selected['classes'], strict=True):
                assert time in expected[category], case


def test_low_fps_repeated_source_timestamps_preserve_unique_model_frames():
    times = np.repeat(np.arange(0, 160, 10), 2)
    selected = select_context(report(), times, np.arange(len(times)), 'target', configuration())
    assert selected['status'] == 'ready'
    assert len(set(selected['frame_indices'])) == 4


@pytest.mark.parametrize('change', [{'b_fraction': -0.1}, {'b_fraction': 1.1},
                                  {'b_fraction': float('nan')}, {'history_span_ns': 0},
                                  {'context_frames': -1}])
def test_invalid_sampling_budgets_fail(change):
    with pytest.raises(ValueError):
        select_context(report(), np.arange(160), np.arange(160), 'target', configuration(**change))


def test_cross_segment_windows_and_duplicate_frame_indices_fail():
    supplied = report()
    supplied['windows'][0]['start_ns'] = -1
    with pytest.raises(ValueError, match='segment'):
        select_context(supplied, np.arange(160), np.arange(160), 'target', configuration())
    with pytest.raises(ValueError, match='increase'):
        select_context(report(), np.arange(3), np.array([0, 0, 1]), 'target', configuration())


@pytest.fixture
def latent_view(tmp_path):
    import torch
    from wmtrain.model.dataset.latent_storage import save_latent_shard

    root = tmp_path / 'cache'
    trajectory = root / 'sequence'
    trajectory.mkdir(parents=True)
    frames = list(range(0, 160, 5))
    targets = [100] + list(range(101, 130, 4))
    kinds = {}
    for kind in ('rgb', 'keypoint', 'target_rgb', 'target_keypoint'):
        selected = targets if kind.startswith('target_') else frames
        latents = torch.tensor(selected, dtype=torch.bfloat16).reshape(-1, 1, 1, 1, 1)
        path = trajectory / 'shards' / (kind + '.zst')
        save_latent_shard({'format': 'evophys_indexed_latent_shard_v2', 'kind': kind,
                           'frames': selected, 'latents': latents}, path)
        kinds[kind] = [{'path': str(path.relative_to(trajectory)), 'frames': selected,
                        'shape': list(latents.shape), 'dtype': str(latents.dtype)}]
    c2ws = torch.eye(4).repeat(len(frames), 1, 1)
    c2ws[:, 0, 3] = torch.tensor(frames)
    table = trajectory / 'memory_table.pt'
    torch.save({'format': 'evophys_trajectory_memory_table_v2',
                'frame_indices': torch.tensor(frames), 'timestamps_ns': torch.tensor(frames),
                'source_timestamps_ns': torch.tensor(frames), 'c2ws': c2ws}, table)
    prompt = tmp_path / 'prompt_emb.pt'
    torch.save({'context': torch.zeros(1, 2, 3)}, prompt)
    (trajectory / 'manifest.json').write_text(json.dumps({
        'format': 'evophys_indexed_latent_cache_v2', 'video_name': 'sequence',
        'model_fps': 30, 'memory_fps': 2, 'model_frame_count': 160,
        'memory_frame_count': len(frames), 'memory_table': 'memory_table.pt',
        'prompt_emb_path': str(prompt), 'kinds': kinds}))
    base = {'format': 'sample_pt_v2', 'sample_id': 'target', 'video_name': 'sequence',
        'trajectory_id': 'recording', 'rgb_stream_id': 'rgb',
        'memory_storage': 'trajectory_prefix_indices', 'target_storage': 'indices',
        'indexed_cache_root': str(root), 'memory_table_cache_path': str(table),
        'context_memory_prefix_end': len(frames), 'memory_real_count': len(frames),
        'default_memory_bins': [4, 32], 'anchor_c2w': torch.eye(4),
        'target_frame_indices': targets, 'target_latent_frame_indices': targets,
        'target_keypoint_latent_frame_indices': targets,
        'target_pose': torch.eye(4)[:3].reshape(1, 12).repeat(9, 1),
        'prompt_emb_cache_path': str(prompt)}
    base['anchor_c2w'][0, 3] = 100
    bank = tmp_path / 'bank.pt'
    torch.save([base], bank)
    supplied = report()
    view = {'format': 'wmtrain_policy_view_v1', 'policy_version': 'E2-explicit',
            'context_config': configuration(), 'reports': [supplied],
            'samples': [{'bank_path': str(bank), 'sample_index': 0, 'report_index': 0,
                         'window_id': 'target', 'quality_refs': {'manifest': 'quality/manifest.json'}}]}
    return view, bank, trajectory


def test_actual_materializer_uses_only_selected_Context_and_keeps_quality(latent_view):
    import torch
    from torch.utils.data import DataLoader

    view, bank, _ = latent_view
    original = bank.read_bytes()
    dataset = PolicyDataset(view)
    assert len(dataset) == 1 and dataset.withheld == []
    sample = dataset[0]
    assert sample['window_class'] == 'C'
    assert sample['context_frame_indices'] == [0, 35, 40, 75]
    assert sample['context_window_classes'] == ['B', 'B', 'C', 'C']
    assert sample['context_latents'].reshape(-1).tolist() == [0, 35, 40, 75]
    assert sample['target_latents'].reshape(-1).tolist() == [100] + list(range(101, 130, 4))
    assert sample['context_pose'][:, 3].tolist() == [-100, -65, -60, -25]
    assert sample['quality_refs'] == view['samples'][0]['quality_refs']
    assert sample['policy_version'] == 'E2-explicit'
    assert sample['memory_storage'] == 'indices' and sample['memory_real_count'] == 4
    assert 'context_memory_prefix_end' not in sample
    assert sample['context_valid_mask'].tolist() == [True] * 4
    assert torch.equal(next(iter(DataLoader(dataset, batch_size=1)))['context_latents'][0], sample['context_latents'])
    assert bank.read_bytes() == original


def test_explicit_mount_mapping_resolves_view_and_bank_references(latent_view, tmp_path):
    import torch
    from wmtrain.common import remap_paths

    view, bank, _ = latent_view
    source_prefix = str(tmp_path)
    logical_prefix = '/explicit-other-mount'
    original_bank = torch.load(bank, map_location='cpu', weights_only=False)
    torch.save(remap_paths(original_bank, {source_prefix: logical_prefix}), bank)
    mapped_view = remap_paths(view, {source_prefix: logical_prefix})
    path = tmp_path / 'view.json'
    path.write_text(json.dumps(mapped_view))
    logical_view_path = logical_prefix + '/view.json'
    before = bank.read_bytes()
    dataset = PolicyDataset(logical_view_path, path_map={logical_prefix: source_prefix})
    assert len(dataset) == 1
    assert dataset[0]['context_latents'].reshape(-1).tolist() == [0, 35, 40, 75]
    assert dataset[0]['target_latents'].reshape(-1).tolist() == original_bank[0]['target_latent_frame_indices']
    assert bank.read_bytes() == before


def test_actual_dataset_withholds_shortfall_and_never_promotes_B_target(latent_view):
    view, _, _ = latent_view
    view['context_config'] = configuration(context_frames=32)
    dataset = PolicyDataset(view)
    assert len(dataset) == 0 and len(dataset.withheld) == 1
    changed = deepcopy(view)
    changed['samples'][0]['window_id'] = 'B'
    with pytest.raises(ValueError, match='only C'):
        PolicyDataset(changed)


@pytest.mark.parametrize('field,value', [('segment_id', 'other'), ('rgb_stream_id', 'other'),
                                       ('trajectory_id', 'other')])
def test_actual_dataset_rejects_cross_scope_bank(latent_view, field, value):
    view, _, _ = latent_view
    view['reports'][0]['scope'][field] = value
    with pytest.raises(ValueError, match='differ'):
        PolicyDataset(view)


def test_bounded_bank_cache_reuses_single_read_and_view_does_not_reencode(latent_view, monkeypatch):
    import torch

    view, bank, _ = latent_view
    original_load = torch.load
    bank_loads = []

    def counted(path, **kwargs):
        if Path(path) == bank:
            bank_loads.append(path)
        return original_load(path, **kwargs)

    monkeypatch.setattr(torch, 'load', counted)
    dataset = PolicyDataset(view)
    dataset[0]
    dataset[0]
    assert len(bank_loads) == 1
