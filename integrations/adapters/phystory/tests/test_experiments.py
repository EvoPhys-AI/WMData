from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from wmtrain.experiments import freeze_targets
from wmtrain import sampler
from wmtrain.policy import classify_windows


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def view(cache, policy, identifiers, *, unavailable=()):
    return {'format': 'wmtrain_policy_view_v1', 'latent_cache_root': str(cache), 'policy_version': policy,
            'context_config': {'context_frames': 8, 'history_span_ns': 60000000000, 'b_fraction': .25},
            'natural_window_counts': {'A': 2, 'B': 3, 'C': len(identifiers), 'withheld': 1, 'total': 6 + len(identifiers)},
            'reports': [], 'vae_calls': 0, 'unavailable': list(unavailable),
            'samples': [{'window_id': identifier, 'bank_path': str(cache / (identifier + '.pt')),
                         'sample_index': 0, 'report_index': 0, 'quality_refs': {'source': 'immutable'}}
                        for identifier in identifiers]}


@pytest.fixture
def fake_dataset(monkeypatch):
    class Dataset:
        def __init__(self, path):
            source = path if isinstance(path, dict) else json.loads(Path(path).read_text())
            unavailable = set(source['unavailable'])
            self.records = [(entry, {'status': 'ready'}) for entry in source['samples']
                            if entry['window_id'] not in unavailable]
            self.withheld = [entry for entry in source['samples'] if entry['window_id'] in unavailable]

        def __getitem__(self, position):
            raise AssertionError('fixed cohort must not materialize latent tensors')

    monkeypatch.setattr(sampler, 'PolicyDataset', Dataset)


def test_freeze_uses_ready_intersection_not_natural_C_and_preserves_sources(fake_dataset, tmp_path):
    cache = tmp_path / 'cache'
    first = save(tmp_path / 'E1.json', view(cache, 'E1', ['a', 'b', 'c', 'd'], unavailable=['b']))
    second = save(tmp_path / 'E2.json', view(cache, 'E2', ['a', 'b', 'c', 'e'], unavailable=['c']))
    original = {path: path.read_bytes() for path in (first, second)}
    result = freeze_targets([first, second], 1, 20261023, tmp_path / 'experiment')
    assert result['common_available'] == 1 and result['chosen_ids'] == ['a']
    assert result['target_count'] == 1 and result['vae_calls'] == 0
    for record, source_path in zip(result['views'], (first, second)):
        assert record['natural_C_candidates'] == 4 and record['ready_target_count'] == 3
        assert record['withheld_context_shortfalls'] == 1
        restricted = json.loads(Path(record['output_view']).read_text())
        assert [entry['window_id'] for entry in restricted['samples']] == ['a']
        assert restricted['natural_window_counts'] == json.loads(source_path.read_text())['natural_window_counts']
        assert restricted['samples'][0]['quality_refs'] == {'source': 'immutable'}
    assert original == {path: path.read_bytes() for path in (first, second)}
    assert json.loads((tmp_path / 'experiment/manifest.json').read_text()) == result


def test_insufficient_ready_common_count_fails_before_creating_output(fake_dataset, tmp_path):
    cache = tmp_path / 'cache'
    a = save(tmp_path / 'a.json', view(cache, 'E1', ['a', 'b'], unavailable=['b']))
    b = save(tmp_path / 'b.json', view(cache, 'E2', ['a', 'b']))
    output = tmp_path / 'experiment'
    with pytest.raises(ValueError, match='common_available=1, requested=2'):
        freeze_targets([a, b], 2, 123, output)
    assert not output.exists()


@pytest.mark.parametrize('field', ['latent_cache_root', 'context_config'])
def test_different_cache_or_context_budget_cannot_claim_matched_comparison(fake_dataset, tmp_path, field):
    supplied = view(tmp_path / 'cache', 'E1', ['a'])
    other = deepcopy(supplied)
    if field == 'latent_cache_root':
        other[field] = str(tmp_path / 'other-cache')
    else:
        other[field]['b_fraction'] = .5
    a, b = save(tmp_path / 'a.json', supplied), save(tmp_path / 'b.json', other)
    with pytest.raises(ValueError, match='same latent cache and Context'):
        freeze_targets([a, b], 1, 1, tmp_path / 'output')


def test_seed_is_reproducible_independent_of_input_sample_order(fake_dataset, tmp_path):
    cache = tmp_path / 'cache'
    identifiers = [str(i) for i in range(20)]
    a = save(tmp_path / 'a.json', view(cache, 'E1', identifiers))
    b = save(tmp_path / 'b.json', view(cache, 'E2', identifiers[::-1]))
    first = freeze_targets([a, b], 8, 17, tmp_path / 'one')
    second = freeze_targets([b, a], 8, 17, tmp_path / 'two')
    assert first['chosen_ids'] == second['chosen_ids']
    assert len(first['chosen_ids']) == len(set(first['chosen_ids'])) == 8
    for record in first['views']:
        restricted = json.loads(Path(record['output_view']).read_text())
        assert [entry['window_id'] for entry in restricted['samples']] == first['chosen_ids']


def test_same_id_must_reference_same_actual_cache_sample(fake_dataset, tmp_path):
    cache = tmp_path / 'cache'
    supplied = view(cache, 'E1', ['a'])
    other = deepcopy(supplied)
    other['samples'][0]['sample_index'] = 1
    a, b = save(tmp_path / 'a.json', supplied), save(tmp_path / 'b.json', other)
    with pytest.raises(ValueError, match='different latent-cache samples'):
        freeze_targets([a, b], 1, 1, tmp_path / 'output')


def test_output_is_create_only_and_duplicate_ready_ids_fail(fake_dataset, tmp_path):
    cache = tmp_path / 'cache'
    supplied = view(cache, 'E1', ['a'])
    a, b = save(tmp_path / 'a.json', supplied), save(tmp_path / 'b.json', supplied)
    output = tmp_path / 'output'
    output.mkdir()
    (output / 'keep').write_text('unchanged')
    with pytest.raises(FileExistsError):
        freeze_targets([a, b], 1, 1, output)
    assert (output / 'keep').read_text() == 'unchanged'
    supplied['samples'] *= 2
    save(a, supplied)
    with pytest.raises(ValueError, match='unique within each view'):
        freeze_targets([a, b], 1, 1, tmp_path / 'new')


def test_b_fraction_is_an_explicit_separate_factor(fake_dataset, tmp_path):
    first = view(tmp_path / 'cache', 'same-policy', ['a', 'b'])
    first['policy'] = {'version': 'same-policy', 'rules': []}
    second = deepcopy(first)
    second['context_config']['b_fraction'] = .5
    a, b = save(tmp_path / 'a.json', first), save(tmp_path / 'b.json', second)
    result = freeze_targets([a, b], 1, 13, tmp_path / 'b-ratio', comparison_factor='b_fraction')
    assert result['comparison_factor'] == 'b_fraction'
    assert [v['context_config']['b_fraction'] for v in result['views']] == [.25, .5]
    assert result['target_count'] == 1 and result['common_available'] == 2


@pytest.mark.parametrize('change', ['policy', 'history', 'slots'])
def test_b_fraction_factor_does_not_hide_other_changes(fake_dataset, tmp_path, change):
    first = view(tmp_path / 'cache', 'same-policy', ['a'])
    first['policy'] = {'version': 'same-policy', 'rules': []}
    second = deepcopy(first)
    if change == 'policy':
        second['policy']['version'] = 'changed-policy'
    else:
        second['context_config']['history_span_ns' if change == 'history' else 'context_frames'] += 1
    a, b = save(tmp_path / 'a.json', first), save(tmp_path / 'b.json', second)
    with pytest.raises(ValueError, match='same Policy, history span and Context slots'):
        freeze_targets([a, b], 1, 1, tmp_path / 'invalid', comparison_factor='b_fraction')


@pytest.mark.parametrize('count,seed', [(0, 1), (-1, 1), (True, 1), (1, True), (1, '1')])
def test_invalid_count_seed_fail(count, seed, tmp_path):
    with pytest.raises(ValueError, match='positive integer'):
        freeze_targets([], count, seed, tmp_path / 'output')


def test_actual_policy_dataset_excludes_context_shortfalls_without_reading_latents(tmp_path, monkeypatch):
    import torch

    cache = tmp_path / 'cache'
    cache.mkdir()
    table = cache / 'memory.pt'
    torch.save({'source_timestamps_ns': torch.tensor([0, 10, 20, 30]),
                'frame_indices': torch.tensor([0, 10, 20, 30])}, table)
    bank = cache / 'bank.pt'
    base = {'video_name': 'sequence', 'trajectory_id': 'recording', 'rgb_stream_id': 'rgb',
            'memory_table_cache_path': str(table), 'target_frame_indices': [100]}
    torch.save([base, {**base, 'target_frame_indices': [10]}], bank)
    windows = [
        {'id': 'history', 'start_ns': 0, 'end_ns': 40, 'class': 'C', 'context_eligible': True, 'target_eligible': True},
        {'id': 'target', 'start_ns': 100, 'end_ns': 133, 'class': 'C', 'context_eligible': True, 'target_eligible': True},
        {'id': 'early', 'start_ns': 10, 'end_ns': 43, 'class': 'C', 'context_eligible': True, 'target_eligible': True}]
    report = {'scope': {'dataset_id': 'fixture', 'dataset_version': 'v1', 'trajectory_index': 0,
                       'trajectory_id': 'recording', 'rgb_stream_id': 'rgb', 'segment_id': 'sequence',
                       'start_ns': 0, 'end_ns': 160}, 'windows': windows}
    supplied = {'format': 'wmtrain_policy_view_v1', 'latent_cache_root': str(cache), 'policy_version': 'E1',
        'context_config': {'context_frames': 2, 'history_span_ns': 100, 'b_fraction': 0.0},
        'natural_window_counts': {'A': 0, 'B': 0, 'C': 3, 'withheld': 0, 'total': 3}, 'reports': [report],
        'samples': [{'bank_path': str(bank), 'sample_index': i, 'report_index': 0, 'window_id': name,
                     'quality_refs': {}} for i, name in enumerate(['target', 'early'])]}
    a = save(tmp_path / 'a.json', supplied)
    b = save(tmp_path / 'b.json', {**supplied, 'policy_version': 'E2'})

    def forbidden(*args):
        raise AssertionError('comparison must never materialize GPU/latent data')

    monkeypatch.setattr(sampler.PolicyDataset, '__getitem__', forbidden)
    result = freeze_targets([a, b], 1, 1, tmp_path / 'experiment')
    assert result['chosen_ids'] == ['target']
    assert all(v['ready_target_count'] == 1 and v['withheld_context_shortfalls'] == 1 for v in result['views'])


@pytest.fixture
def actual_context_eligibility_pair(tmp_path):
    """One shared real BF16 bank/cache, E1 excludes blur and E2 permits it as B."""
    import numpy as np
    import torch
    from wmtrain.model.dataset.latent_storage import save_latent_shard

    source = tmp_path / 'ram-source'
    source.mkdir()
    cache = source / 'cache'
    trajectory = cache / 'sequence'
    trajectory.mkdir(parents=True)
    memory_frames = list(range(0, 100, 10))
    targets = [100] + list(range(101, 130, 4))
    kinds = {}
    for kind in ('rgb', 'keypoint', 'target_rgb', 'target_keypoint'):
        frames = targets if kind.startswith('target_') else memory_frames
        values = torch.tensor(frames, dtype=torch.bfloat16).reshape(-1, 1, 1, 1, 1)
        path = trajectory / (kind + '.zst')
        save_latent_shard({'format': 'evophys_indexed_latent_shard_v2', 'kind': kind,
                           'frames': frames, 'latents': values}, path)
        kinds[kind] = [{'path': path.name, 'frames': frames, 'shape': list(values.shape),
                        'dtype': str(values.dtype)}]
    table = trajectory / 'memory.pt'
    poses = torch.eye(4).repeat(len(memory_frames), 1, 1)
    poses[:, 0, 3] = torch.tensor(memory_frames)
    torch.save({'frame_indices': torch.tensor(memory_frames),
                'source_timestamps_ns': torch.tensor(memory_frames), 'c2ws': poses}, table)
    prompt = trajectory / 'prompt.pt'
    torch.save({'context': torch.zeros(1, 2, 3)}, prompt)
    save(trajectory / 'manifest.json', {'format': 'evophys_indexed_latent_cache_v2',
        'video_name': 'sequence', 'model_fps': 30, 'memory_fps': 2,
        'model_frame_count': 160, 'memory_frame_count': len(memory_frames),
        'memory_table': table.name, 'prompt_emb_path': str(prompt), 'kinds': kinds})
    bank = cache / 'bank.pt'
    torch.save([{'format': 'sample_pt_v2', 'sample_id': 'target', 'video_name': 'sequence',
        'trajectory_id': 'recording', 'rgb_stream_id': 'rgb', 'indexed_cache_root': str(cache),
        'memory_table_cache_path': str(table), 'prompt_emb_cache_path': str(prompt),
        'memory_storage': 'trajectory_prefix_indices', 'context_memory_prefix_end': 10,
        'target_storage': 'indices', 'target_frame_indices': targets,
        'target_latent_frame_indices': targets, 'target_keypoint_latent_frame_indices': targets,
        'anchor_c2w': torch.eye(4), 'target_pose': torch.eye(4)[:3].reshape(1, 12).repeat(9, 1)}], bank)
    times = np.arange(160, dtype=np.int64)
    policy = {'version': 'E1', 'bindings': {'blur': {}, 'readable': {}, 'target': {}},
        'rules': [{'id': name, 'expression': {'equals': {'binding': name, 'value': 'true'}},
                  'aggregation': {'method': 'any' if name == 'blur' else 'all'}}
                 for name in ('blur', 'readable', 'target')],
        'hard': ['blur'], 'soft': [], 'context_required': ['readable'],
        'target_required': ['target'], 'unknown_target': 'withhold'}
    columns = {name: {'timestamps_ns': times, 'labels': values, 'alignment': {'method': 'exact'}}
               for name, values in [('blur', (times < 40).astype(np.int8)),
                                    ('readable', np.ones(160, dtype=np.int8)),
                                    ('target', np.ones(160, dtype=np.int8))]}
    windows = [{'id': 'blur-history', 'start_ns': 0, 'end_ns': 40},
               {'id': 'clean-history', 'start_ns': 40, 'end_ns': 80},
               {'id': 'target', 'start_ns': 100, 'end_ns': 133}]
    scope = {'dataset_id': 'fixture', 'dataset_version': 'v1', 'trajectory_index': 0,
             'trajectory_id': 'recording', 'rgb_stream_id': 'rgb', 'segment_id': 'sequence',
             'start_ns': 0, 'end_ns': 160}
    views = []
    save(source / 'quality/manifest.json', {'status': 'original-quality-retained'})
    for version, hard, soft, fraction in [('E1', ['blur'], [], 0.), ('E2', [], ['blur'], .5)]:
        selected = {**policy, 'version': version, 'hard': hard, 'soft': soft}
        report = classify_windows(times, columns, windows, selected, scope=scope)
        supplied = {'format': 'wmtrain_policy_view_v1', 'latent_cache_root': str(cache),
            'policy_version': version, 'policy': selected,
            'context_config': {'context_frames': 4, 'history_span_ns': 100, 'b_fraction': fraction},
            'natural_window_counts': report['counts'], 'reports': [report],
            'samples': [{'bank_path': str(bank), 'sample_index': 0, 'report_index': 0,
                         'window_id': 'target', 'quality_refs': {'root': str(source / 'quality')}}]}
        views.append(save(source / (version + '.json'), supplied))
    return views, cache


def test_context_eligibility_E1_E2_freezes_same_C_with_fixed_slots_and_real_materialization(actual_context_eligibility_pair, tmp_path):
    import torch

    views, cache = actual_context_eligibility_pair
    original = {path: path.read_bytes() for path in cache.rglob('*') if path.is_file()}
    result = freeze_targets(views, 1, 20261023, tmp_path / 'E1-E2',
                            comparison_factor='context_eligibility')
    assert result['chosen_ids'] == ['target'] and result['vae_calls'] == 0
    assert [v['ready_target_count'] for v in result['views']] == [1, 1]
    assert [v['context_config']['b_fraction'] for v in result['views']] == [0., .5]
    assert result['views'][1]['context_eligibility_change'] == {
        'moved_hard_soft_rules': ['blur'], 'A_B_changed_window_ids': ['blur-history']}
    one, two = [sampler.PolicyDataset(v['output_view'])[0] for v in result['views']]
    assert one['policy_window_id'] == two['policy_window_id'] == 'target'
    assert one['context_latents'].shape == two['context_latents'].shape == (1, 4, 1, 1)
    assert one['context_window_classes'] == ['C'] * 4
    assert two['context_window_classes'] == ['B', 'B', 'C', 'C']
    assert one['context_frame_indices'] == [40, 50, 60, 70]
    assert two['context_frame_indices'] == [0, 30, 40, 70]
    assert torch.equal(one['target_latents'], two['target_latents'])
    assert one['quality_refs'] == two['quality_refs'] == {'root': str(views[0].parent / 'quality')}
    assert original == {path: path.read_bytes() for path in cache.rglob('*') if path.is_file()}


@pytest.mark.parametrize('mutation', ['rules', 'bindings', 'required', 'unknown',
                                     'history', 'slots', 'new-group-rule', 'no-move'])
def test_context_eligibility_rejects_other_policy_or_budget_changes(actual_context_eligibility_pair, tmp_path, mutation):
    paths, _ = actual_context_eligibility_pair
    other = json.loads(paths[1].read_text())
    if mutation == 'rules':
        other['policy']['rules'][0]['aggregation'] = {'method': 'fraction', 'threshold': .2}
    elif mutation == 'bindings':
        other['policy']['bindings']['blur']['stream_id'] = 'different-source'
    elif mutation == 'required':
        other['policy']['target_required'] = []
    elif mutation == 'unknown':
        other['policy']['unknown_target'] = 'context_only'
    elif mutation in ('history', 'slots'):
        other['context_config']['history_span_ns' if mutation == 'history' else 'context_frames'] += 1
    elif mutation == 'new-group-rule':
        other['policy']['soft'].append('target')
    else:
        other['policy']['hard'], other['policy']['soft'] = ['blur'], []
    save(paths[1], other)
    with pytest.raises(ValueError):
        freeze_targets(paths, 1, 1, tmp_path / 'invalid', comparison_factor='context_eligibility')
    assert not (tmp_path / 'invalid').exists()


@pytest.mark.parametrize('mutation', ['C-to-B', 'review-to-B', 'evidence', 'window', 'scope'])
def test_context_eligibility_never_changes_C_review_evidence_or_window_scope(actual_context_eligibility_pair, tmp_path, mutation):
    paths, _ = actual_context_eligibility_pair
    first, second = [json.loads(path.read_text()) for path in paths]
    if mutation == 'C-to-B':
        second['reports'][0]['windows'][1]['class'] = 'B'
    elif mutation == 'review-to-B':
        first['reports'][0]['windows'][0]['class'] = None
    elif mutation == 'evidence':
        second['reports'][0]['windows'][0]['rules']['blur'] = 'unknown'
    elif mutation == 'window':
        second['reports'][0]['windows'][0]['end_ns'] -= 1
    else:
        second['reports'][0]['scope']['rgb_stream_id'] = 'other-rgb'
    save(paths[0], first)
    save(paths[1], second)
    with pytest.raises(ValueError):
        freeze_targets(paths, 1, 1, tmp_path / 'invalid', comparison_factor='context_eligibility')
    assert not (tmp_path / 'invalid').exists()


def test_migrated_freeze_materializes_without_original_RAM_and_preserves_all_bytes(actual_context_eligibility_pair, tmp_path):
    import torch

    views, cache = actual_context_eligibility_pair
    old = views[0].parent
    original = {path.relative_to(old): path.read_bytes() for path in old.rglob('*') if path.is_file()}
    destination = tmp_path / 'bos-published'
    shutil.copytree(old, destination)
    old.rename(tmp_path / 'old-RAM-unavailable')
    assert not old.exists()
    mapping = {str(old): str(destination)}
    result = freeze_targets(views, 1, 20261023, tmp_path / 'frozen-bos',
        comparison_factor='context_eligibility', path_map=mapping)
    assert result['path_map'] == mapping and result['chosen_ids'] == ['target']
    assert result['latent_cache_root'] == str(destination / 'cache')
    samples = []
    for record in result['views']:
        restricted = json.loads(Path(record['output_view']).read_text())
        assert restricted['path_map'] == record['effective_path_map'] == mapping
        assert restricted['samples'][0]['bank_path'] == str(destination / 'cache/bank.pt')
        sample = sampler.PolicyDataset(record['output_view'])[0]
        assert sample['quality_refs']['root'] == str(destination / 'quality')
        assert Path(sample['quality_refs']['root'], 'manifest.json').is_file()
        samples.append(sample)
    assert samples[0]['context_frame_indices'] == [40, 50, 60, 70]
    assert samples[1]['context_frame_indices'] == [0, 30, 40, 70]
    assert torch.equal(samples[0]['target_latents'], samples[1]['target_latents'])
    assert original == {path.relative_to(destination): path.read_bytes()
                        for path in destination.rglob('*') if path.is_file()}


def test_two_hop_RAM_to_BOS_to_R_mount_mapping_composes_for_freeze_and_materializer(actual_context_eligibility_pair, tmp_path):
    import torch

    views, _ = actual_context_eligibility_pair
    old = views[0].parent
    bos, mounted = tmp_path / 'rtx-bos', tmp_path / 'r-bos-mount'
    shutil.copytree(old, bos)
    old.rename(tmp_path / 'RAM-unavailable')
    first = freeze_targets(views, 1, 13, tmp_path / 'first',
        comparison_factor='context_eligibility', path_map={str(old): str(bos)})
    first_paths = [record['output_view'] for record in first['views']]
    bos.rename(mounted)
    assert not old.exists() and not bos.exists()
    before = {path.relative_to(mounted): path.read_bytes()
              for path in mounted.rglob('*') if path.is_file()}
    extra = {str(bos): str(mounted)}
    once = [sampler.PolicyDataset(path, path_map=extra)[0] for path in first_paths]
    second = freeze_targets(first_paths, 1, 13, tmp_path / 'second',
        comparison_factor='context_eligibility', path_map=extra)
    composed = {str(old): str(mounted), str(bos): str(mounted)}
    assert second['chosen_ids'] == first['chosen_ids'] == ['target']
    assert second['latent_cache_root'] == str(mounted / 'cache')
    for position, record in enumerate(second['views']):
        assert record['effective_path_map'] == composed
        restricted = json.loads(Path(record['output_view']).read_text())
        assert restricted['path_map'] == composed
        # Persisted declaration alone resolves old RAM paths inside immutable PT banks.
        sample = sampler.PolicyDataset(record['output_view'])[0]
        assert sample['indexed_cache_root'] == str(mounted / 'cache')
        assert sample['quality_refs']['root'] == str(mounted / 'quality')
        assert torch.equal(sample['target_latents'], once[position]['target_latents'])
        assert sample['context_frame_indices'] == once[position]['context_frame_indices']
    assert before == {path.relative_to(mounted): path.read_bytes()
                      for path in mounted.rglob('*') if path.is_file()}
