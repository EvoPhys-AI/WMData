"""CPU-only regression for explicit Hand Core backend selection."""
import ast
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_operator_support import deep_validation
from wmdata_operator_support import nvdec
from wmdata_standard import validator


@pytest.fixture
def mocked_evidence(monkeypatch):
    events = []

    class Evidence:
        def __init__(self, device):
            events.append(('device', device))
            self.root = None
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            events.append('close')

        def begin_package(self):
            events.append('begin')

        def register_package(self, root):
            self.root = Path(root)
            events.append(('register', self.root))

        def probe(self, path):
            self.calls += 1
            events.append(('probe', path))
            diagnostics = validator.ValidationReport(str(self.root), 'probe')
            result = validator._ffprobe_video('ffprobe', path, 1, diagnostics, 600.0)
            assert not diagnostics.errors
            return result

        def end_package(self):
            events.append('end')
            return {'fresh_video_decodes': self.calls, 'snapshot_bytes': 0}

    monkeypatch.setattr(deep_validation, 'find_spec', lambda name: object())
    monkeypatch.setattr(nvdec, 'VideoEvidence', Evidence)
    return events, Evidence


def test_default_call_shape_is_stock_cpu_without_optional_dependency_probe(quality_source, monkeypatch):
    source, _ = quality_source
    expected = validator.validate_dataset(source, deep=True).to_dict()
    calls = []

    def stock(root, *, deep):
        calls.append((root, deep))
        return validator.validate_dataset(root, deep=deep)

    monkeypatch.setattr('wmdata_standard.validate_dataset', stock)
    monkeypatch.setattr(deep_validation, 'find_spec', lambda name: pytest.fail('CPU must not inspect CUDA dependencies'))
    actual, stats = deep_validation.validate_deep(source)
    assert actual.to_dict() == expected and stats is None
    assert calls == [(source, True)]


def test_explicit_nvdec_lifecycle_preserves_complete_core_report(quality_source, mocked_evidence):
    source, _ = quality_source
    events, _ = mocked_evidence
    expected = validator.validate_dataset(source, deep=True).to_dict()
    actual, stats = deep_validation.validate_deep(source, video_backend='nvdec', device=3)
    assert actual.to_dict() == expected
    assert stats == {'fresh_video_decodes': 1, 'snapshot_bytes': 0}
    assert events == [('device', 3), 'begin', ('register', source),
                      ('probe', source / 'data/rgb/video.mp4'), 'end', 'close']


@pytest.mark.parametrize('invalid_value', [float('nan'), float('inf')], ids=['nan', 'infinity'])
def test_video_hook_does_not_skip_bad_numeric_payloads(quality_source, mocked_evidence, invalid_value):
    source, fixture = quality_source
    path = source / 'data/hand/landmarks.parquet'
    table = pq.read_table(path)
    values = table['positions_ref'].to_pylist()
    # Keep fixed-size lists readable by Arrow; only the numeric payload is invalid.
    values[0][0][0] = invalid_value
    table = table.set_column(table.schema.get_field_index('positions_ref'), 'positions_ref',
                             pa.array(values, type=table['positions_ref'].type))
    pq.write_table(table, path)
    metadata = source / 'meta/files.parquet'
    rows = pq.read_table(metadata).to_pylist()
    file_id = next(row['file_id'] for row in rows
                   if row['relative_path'] == path.relative_to(source).as_posix())
    fixture._refresh_file_metadata(source, file_id, path)
    expected = validator.validate_dataset(source, deep=True).to_dict()
    actual, stats = deep_validation.validate_deep(source, video_backend='nvdec')
    assert not actual.ok and actual.to_dict() == expected
    assert any('valid hand payload is malformed' in error for error in actual.errors)
    assert stats['fresh_video_decodes'] == 1


def test_cuda_error_propagates_without_fallback_and_closes_child(quality_source, mocked_evidence, monkeypatch):
    source, _ = quality_source
    events, Evidence = mocked_evidence
    error = RuntimeError('original CUDA fatal')

    def fatal(self, path):
        raise error

    monkeypatch.setattr(Evidence, 'probe', fatal)
    with pytest.raises(RuntimeError) as caught:
        deep_validation.validate_deep(source, video_backend='nvdec')
    assert caught.value is error
    assert events == [('device', 0), 'begin', ('register', source), 'close']


@pytest.mark.parametrize('missing', ['av', 'cupy'])
def test_missing_dependency_fails_clearly_before_worker(missing, monkeypatch):
    monkeypatch.setattr(deep_validation, 'find_spec', lambda name: None if name == missing else object())
    monkeypatch.setattr(nvdec, 'VideoEvidence', lambda device: pytest.fail('must not start without dependency'))
    with pytest.raises(ModuleNotFoundError, match=f'requires {missing}; install wmdata-operator-support'):
        deep_validation.validate_deep('unused', video_backend='nvdec')


def test_invalid_backend_has_no_fallback():
    with pytest.raises(ValueError, match='ffprobe or nvdec'):
        deep_validation.validate_deep('unused', video_backend='software')


def test_module_cli_default_writes_full_cpu_report(quality_source, tmp_path):
    source, _ = quality_source
    output = tmp_path / 'report.json'
    assert deep_validation.main(['--root', str(source), '--output', str(output)]) == 0
    result = json.loads(output.read_text())
    assert result == {'video_backend': 'ffprobe', 'core': validator.validate_dataset(source, deep=True).to_dict(),
                      'video_evidence': None}


def test_public_nvdec_module_has_only_standard_library_top_level_imports():
    tree = ast.parse(Path(nvdec.__file__).read_text())
    imports = {node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
               for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))}
    assert imports == {'io', 'multiprocessing', 'os', 'pathlib', 'traceback'}
