import json

from wmtrain.common import mapped_plan_index, remap_paths


def test_worker_cpu_pools_are_explicitly_bounded(monkeypatch):
    import os
    import torch
    from wmtrain.common import configure_worker_cpu
    previous = torch.get_num_threads()
    monkeypatch.setenv('OMP_NUM_THREADS', '128')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '128')
    configure_worker_cpu()
    assert torch.get_num_threads() == 1
    assert os.environ['OMP_NUM_THREADS'] == os.environ['OPENBLAS_NUM_THREADS'] == '1'
    torch.set_num_threads(previous)


def test_mapping_is_explicit_prefix_and_longest_first():
    mapping = {'/old': '/current', '/old/special': '/fast'}
    value = {'a': '/old/special/file', 'b': ['/old/data', '/older/data']}
    assert remap_paths(value, mapping) == {'a': '/fast/file', 'b': ['/current/data', '/older/data']}
    assert value['a'] == '/old/special/file'


def test_mapped_plans_do_not_mutate_original_files(tmp_path):
    root = tmp_path / 'mounted'
    root.mkdir()
    original = {'sequence_id': 'sequence', 'timeline_path': '/old-mount/timeline.npz',
                'video_path': '/old-bos/video.mp4'}
    (root / 'plan.json').write_text(json.dumps(original))
    index = {'sequences': [original]}
    result = mapped_plan_index(index, {'/old-mount': str(root), '/old-bos': '/new-bos'}, tmp_path / 'views')
    mapped = json.loads(open(result['sequences'][0]['plan_path']).read())
    assert mapped['timeline_path'] == str(root / 'timeline.npz')
    assert mapped['video_path'] == '/new-bos/video.mp4'
    assert json.loads((root / 'plan.json').read_text()) == original
    assert index['sequences'][0]['timeline_path'] == '/old-mount/timeline.npz'
