import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_checks.catalog import CHECKS, describe
from wmdata_checks.publication import produce, validate
from wmdata_operator_support.package import digest, rows_for
from wmdata_qc_review.common import PackageReader


def test_catalog_contracts_and_backend_identity():
    assert len(describe()) == 15
    assert 'motion_blur' not in CHECKS
    assert not CHECKS['wrist_consistency'].default
    for spec in CHECKS.values():
        assert spec.contract()['label_fields'] == [spec.field]
        assert spec.contract()['schema_id'] == spec.schema_id


def test_many_checks_one_version_source_preserved_and_sides_split(quality_source, tmp_path):
    source, _ = quality_source
    base = PackageReader(source)
    before = {f['file_id']: digest(source / f['relative_path']) for f in base.files}
    output = tmp_path / 'out'
    ids = ['overexposure', 'image_static', 'image_pose_conflict', 'hand_unavailable', 'hand_out_of_frame']
    receipt = produce(source, output, 'atomic-v1', tmp_path / 'work', {'operators': ids})
    reader = PackageReader(output)
    assert reader.dataset['dataset_version'] == 'atomic-v1'
    assert {r['operator_id'] for r in receipt['results']} == set(ids)
    new = [s for s in reader.streams if s['stream_id'] not in base.streams_by_id]
    assert len(new) == len(receipt['results'])
    visibility = [r for r in receipt['results'] if r['operator_id'] == 'hand_out_of_frame']
    rgb = [s for s in base.streams if s['schema_id'] == 'rgb/frames@v1']
    assert len(visibility) == 2 * len(rgb)
    assert len({r['stream_id'] for r in visibility}) == len(visibility)
    for result in receipt['results']:
        stream = reader.streams_by_id[result['stream_id']]
        field = CHECKS[result['operator_id']].field
        assert stream['side'] is None
        assert all(set(row) == {'timestamp_ns', field} for row in rows_for(reader, stream))
    assert {f['file_id']: digest(output / f['relative_path']) for f in reader.files if f['file_id'] in before} == before
    assert validate(source, output)['semantic_recomputed']
    assert not any(s['schema_id'] in ('evophys/quality/vision_quality@v2', 'evophys/quality/hand_quality@v2') for s in new)


def test_semantic_tampering_rejected_even_with_updated_file_hash(quality_source, tmp_path):
    source, fixture = quality_source
    output = tmp_path / 'out'
    result = produce(source, output, 'atomic-v1', tmp_path / 'work', {'operators': ['overexposure']})['results'][0]
    reader = PackageReader(output)
    extent = next(e for e in reader.extents if e['stream_id'] == result['stream_id'])
    file = reader.files_by_id[str(extent['file_id'])]
    path = output / file['relative_path']
    table = pq.read_table(path)
    field = result['label_field']
    values = table[field].to_pylist()
    values[0] = 'false' if values[0] == 'true' else 'true'
    pq.write_table(table.set_column(1, field, pa.array(values)), path)
    fixture._refresh_file_metadata(output, file['file_id'], path)
    with pytest.raises(ValueError, match='semantic recomputation'):
        validate(source, output)


def test_motion_blur_selection_is_rejected(quality_source, tmp_path):
    source, _ = quality_source
    with pytest.raises(ValueError, match='operators must contain unique catalog IDs'):
        produce(source, tmp_path / 'out', 'atomic-v1', tmp_path / 'work', {'operators': ['motion_blur']})
    assert not (tmp_path / 'out').exists()
    assert not (tmp_path / 'out.incomplete').exists()


@pytest.mark.parametrize('config', [
    {'operators': ['motion_blur']},
    {'operators': ['rgb_near_black', 'motion_blur']},
    {'operators': ['rgb_near_black'], 'motion_blur': {}},
    {'operators': ['hand_unavailable'], 'motion_blur': {'bindings': {}}},
])
def test_motion_blur_selection_and_configuration_are_rejected(config):
    from wmdata_checks.runtime import parameters
    with pytest.raises(ValueError):
        parameters(config)


def test_cli_list_contains_only_the_catalog_checks(capsys):
    from wmdata_checks.cli import main
    assert main(['list']) == 0
    entries = json.loads(capsys.readouterr().out)
    assert len(entries) == 15
    assert {entry['operator_id'] for entry in entries} == set(CHECKS)
    assert 'motion_blur' not in {entry['operator_id'] for entry in entries}


def test_cli_rejects_motion_blur_selection(tmp_path, capsys):
    from wmdata_checks.cli import main
    with pytest.raises(SystemExit) as exit_info:
        main(['run', '--input', str(tmp_path / 'source'), '--output', str(tmp_path / 'out'),
              '--dataset-version', 'selected-v1', '--work-dir', str(tmp_path / 'work'),
              '--operator', 'motion_blur'])
    assert exit_info.value.code == 1
    assert 'operators must contain unique catalog IDs' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()
    assert not (tmp_path / 'out.incomplete').exists()


@pytest.mark.parametrize('ids', [
    ['rgb_near_black'], ['hand_unavailable'], ['rgb_near_black', 'hand_unavailable'],
])
def test_cli_runs_individual_checks_and_multiple_selection(quality_source, tmp_path, capsys, ids):
    from wmdata_checks.cli import main
    source, _ = quality_source
    argv = ['run', '--input', str(source), '--output', str(tmp_path / 'out'),
            '--dataset-version', 'selected-v1', '--work-dir', str(tmp_path / 'work')]
    for operator_id in ids:
        argv.extend(['--operator', operator_id])
    assert main(argv) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert {result['operator_id'] for result in receipt['results']} == set(ids)
    assert receipt['references'] == []
    assert receipt['validation']['semantic_recomputed']


def test_validation_failure_never_publishes_output_name(quality_source, tmp_path, monkeypatch):
    source, _ = quality_source
    import wmdata_checks.publication as publication
    def fail(*args, **kwargs):
        raise ValueError('verification failed')
    monkeypatch.setattr(publication, 'validate', fail)
    with pytest.raises(ValueError, match='verification failed'):
        produce(source, tmp_path / 'out', 'atomic-v1', tmp_path / 'work', {'operators': ['overexposure']})
    assert not (tmp_path / 'out').exists()
    assert (tmp_path / 'out.incomplete').exists()
    assert (tmp_path / 'work/diagnostics.json').exists()


def test_existing_blur_is_preserved_as_ordinary_input(quality_source, tmp_path):
    pytest.importorskip("wmdata_motion_blur")
    from wmdata_motion_blur.run import prepare, integrate
    source, _ = quality_source
    # The fixture has static valid pose: preparation does not require neural inference.
    work = tmp_path / 'candidates.json'
    prepare(source, work)
    blurred = tmp_path / 'blurred'
    integrate(source, work, None, blurred, 'with-blur', tmp_path / 'blur-publish')
    before = PackageReader(blurred)
    existing = [s for s in before.streams if s['schema_id'] == 'quality/motion_blur@v2']
    assert existing
    output = tmp_path / 'out'
    receipt = produce(blurred, output, 'atomic-v1', tmp_path / 'work', {'operators': ['overexposure']})
    after = PackageReader(output)
    assert receipt['references'] == []
    assert receipt['validation']['referenced_streams'] == 0
    assert {r['operator_id'] for r in receipt['results']} == {'overexposure'}
    assert [s for s in after.streams if s['schema_id'] == 'quality/motion_blur@v2'] == existing


def test_input_metadata_and_instance_config_tampering_rejected(quality_source, tmp_path):
    source, _ = quality_source
    out = tmp_path / 'out'
    produce(source, out, 'atomic-v1', tmp_path / 'work', {'operators': ['hand_out_of_frame']})
    config = next((out / 'extensions/checks/configs').glob('*.json'))
    content = json.loads(config.read_text())
    content['binding']['instance_id'] = 'other-side'
    config.write_text(json.dumps(content))
    with pytest.raises(ValueError, match='instance configuration changed'):
        validate(source, out)


def test_batch_index_schema_and_field_tampering_rejected(quality_source, tmp_path):
    source, _ = quality_source
    out = tmp_path / 'out'
    produce(source, out, 'atomic-v1', tmp_path / 'work', {'operators': ['overexposure']})
    path = next((out / 'extensions/checks/batches').glob('*.json'))
    manifest = json.loads(path.read_text())
    manifest['results'][0]['schema_id'] = 'wrong/schema@v1'
    manifest['results'][0]['label_field'] = 'nonexistent_label'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='batch schema or label field'):
        validate(source, out)


def test_zero_observation_hand_stream_has_contract_but_no_payload(quality_source, tmp_path):
    source, _ = quality_source
    streams_path = source / 'meta/streams.parquet'
    streams = pq.read_table(streams_path)
    rows = streams.to_pylist()
    hands = {s['stream_id'] for s in rows if s['modality'] == 'hand'}
    assert hands
    for stream in rows:
        if stream['stream_id'] in hands:
            stream['sample_count'] = 0
    pq.write_table(pa.Table.from_pylist(rows, schema=streams.schema), streams_path)
    extents_path = source / 'meta/extents.parquet'
    extents = pq.read_table(extents_path)
    hand_files = {e['file_id'] for e in extents.to_pylist() if e['stream_id'] in hands}
    pq.write_table(pa.Table.from_pylist([e for e in extents.to_pylist() if e['stream_id'] not in hands], schema=extents.schema), extents_path)
    files_path = source / 'meta/files.parquet'
    files = pq.read_table(files_path)
    for file in files.to_pylist():
        if file['file_id'] in hand_files:
            (source / file['relative_path']).unlink()
    pq.write_table(pa.Table.from_pylist([f for f in files.to_pylist() if f['file_id'] not in hand_files], schema=files.schema), files_path)
    output = tmp_path / 'out'
    receipt = produce(source, output, 'atomic-empty', tmp_path / 'work', {'operators': ['hand_unavailable']})
    reader = PackageReader(output)
    assert len(receipt['results']) == len(hands)
    ids = {r['stream_id'] for r in receipt['results']}
    assert not any(e['stream_id'] in ids for e in reader.extents)
    assert all(reader.streams_by_id[s]['sample_count'] == 0 for s in ids)
