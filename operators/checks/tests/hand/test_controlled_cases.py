import copy
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).with_name('build_hand_examples.py')
spec = importlib.util.spec_from_file_location('hand_v2_controls', SCRIPT)
examples = importlib.util.module_from_spec(spec)
spec.loader.exec_module(examples)


@pytest.mark.parametrize('case', examples.make_cases(), ids=lambda c: c['case_id'])
def test_declared_controls_use_real_predicates_without_mutating_inputs(case):
    before = copy.deepcopy(case)
    out = examples.evaluate_case(case)
    assert out['expectation_met'], out['actual_hit_timestamps_ns']
    assert case == before
    json.dumps(out, allow_nan=False)
    if case['case_id'] == 'thumb_flick':
        assert all(r['label'] != 'true' for r in out['frame_results'])
        motion = next(r for r in out['frame_results'] if r['category'] == 'motion_continuity'
                      and r['timestamp_ns'] == 240_000_000)
        assert motion['metrics']['fingertip_speeds_mps'][0] > 4.
    if case['case_id'] == 'missing_run':
        assert len(out['event_results']) == 1
        assert out['event_results'][0]['missing_observation_count'] == 2


def test_example_script_saves_reproducible_files_and_refuses_overwrite(tmp_path):
    destination = tmp_path/'controls'
    assert examples.main(['--output', str(destination)]) == 0
    inputs = json.loads((destination/'inputs.json').read_text())
    results = json.loads((destination/'results.json').read_text())
    config = json.loads((destination/'config.json').read_text())
    summary = json.loads((destination/'summary.json').read_text())
    assert summary['cases'] == summary['expectations_met'] == 12
    assert summary['calibrates_real_thresholds'] is False
    for source, result in zip(inputs, results):
        assert examples.evaluate_case(source, config) == result
    with pytest.raises(FileExistsError):
        examples.main(['--output', str(destination)])
