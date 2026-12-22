from types import SimpleNamespace

import pytest

from wmtrain.bindings import resolve_bindings


def package():
    return SimpleNamespace(streams=[
        {'stream_id': 'native-left', 'trajectory_index': 0, 'modality': 'hand',
         'schema_id': 'hand/landmarks21@v1', 'side': 'left', 'provenance_id': 'native'},
        {'stream_id': 'predicted-left', 'trajectory_index': 0, 'modality': 'hand',
         'schema_id': 'hand/landmarks21@v1', 'side': 'left', 'provenance_id': 'predicted'},
        {'stream_id': 'q-native', 'trajectory_index': 0, 'modality': 'test.quality', 'schema_id': 'test/quality/hand@v1', 'provenance_id': 'qn'},
        {'stream_id': 'q-predicted', 'trajectory_index': 0, 'modality': 'test.quality', 'schema_id': 'test/quality/hand@v1', 'provenance_id': 'qp'}],
        provenance=[{'provenance_id': 'native', 'origin': 'native'},
                    {'provenance_id': 'predicted', 'origin': 'derived', 'method_id': 'test/pose@v1'},
                    {'provenance_id': 'qn', 'method_id': 'test/check@v1', 'source_refs':
                     [{'kind': 'wmdata_stream', 'object_id': 'native-left'}]},
                    {'provenance_id': 'qp', 'method_id': 'test/check@v1', 'source_refs':
                     [{'kind': 'wmdata_stream', 'object_id': 'predicted-left'}]}])


def configuration():
    return {'motion': {'selector': {'schema_id': 'test/quality/hand@v1',
        'method_id': 'test/check@v1', 'target': {'role': 'hand', 'schema_id': 'hand/landmarks21@v1',
                                            'origin': 'native', 'side': 'left'}},
        'field': 'motion', 'alignment': {'method': 'nearest', 'tolerance_ns': 20}}}


def test_selector_preserves_explicit_native_source_and_side():
    result = resolve_bindings(package(), configuration(), 0, 'rgb')
    assert result['motion']['stream_id'] == 'q-native'
    assert result['motion']['target_stream_id'] == 'native-left'
    assert result['motion']['field'] == 'motion'


def test_ambiguous_or_missing_selection_never_chooses_first():
    p = package()
    p.streams.append({**p.streams[0], 'stream_id': 'another-native'})
    with pytest.raises(ValueError, match='matched 2'):
        resolve_bindings(p, configuration(), 0, 'rgb')
    c = configuration()
    c['motion']['selector']['target']['side'] = 'right'
    with pytest.raises(ValueError, match='matched 0'):
        resolve_bindings(package(), c, 0, 'rgb')


def test_exact_binding_is_preserved_for_reader_validation():
    explicit = {'x': {'stream_id': 'quality', 'target_stream_id': 'rgb', 'field': 'blur',
                       'alignment': {'method': 'exact'}}}
    assert resolve_bindings(package(), explicit, 0, 'rgb') == explicit


def test_quality_cannot_gate_another_model_hand_source():
    from wmtrain.views import validate_consumed_bindings
    p = package()
    p.streams_by_id = {stream['stream_id']: stream for stream in p.streams}
    resolved = resolve_bindings(p, configuration(), 0, 'rgb')
    with pytest.raises(ValueError, match='not a selected model Hand'):
        validate_consumed_bindings(p, resolved, {'hand_stream_ids': ['predicted-left']})
    validate_consumed_bindings(p, resolved, {'hand_stream_ids': ['native-left']})
