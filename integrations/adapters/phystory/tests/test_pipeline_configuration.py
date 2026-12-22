"""Portable execution presets and CPU-only pipeline configuration."""
from pathlib import Path
import subprocess
import sys

import pytest

from wmtrain.cli import main
from wmtrain.common import read_json, write_json
from wmtrain.pipeline import validate_execution


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def test_presets_keep_the_qualified_encoding_contract():
    baseline = read_json(EXAMPLES / 'encoding.json')
    fast = read_json(EXAMPLES / 'encoding_fast.json')
    pipelined = read_json(EXAMPLES / 'encoding_pipelined.json')
    assert baseline['backend'] == 'baseline' and baseline['vae_fusion'] == 'none'
    assert fast == {**baseline, 'backend': 'exact_u8', 'channels_last': True,
                    'vae_fusion': 'memory_image_encoder_norm_spatial',
                    'target_cudnn_benchmark': True}
    assert pipelined == {**fast, 'frame_prefetch': 64}
    assert all(value['target_batch_size'] == 1 and value['memory_batch_size'] == 8
               for value in (baseline, fast, pipelined))
    validate_execution({'execution': 'pipelined', 'encoding': pipelined, 'readback_samples': 2})


@pytest.mark.parametrize('field,value', [
    ('backend', 'baseline'), ('vae_fusion', 'none'), ('frame_prefetch', 16),
    ('target_batch_size', 2),
])
def test_pipelined_rejects_unsupported_configuration_before_loading_a_model(field, value):
    encoding = read_json(EXAMPLES / 'encoding_pipelined.json')
    with pytest.raises(ValueError, match='Pipelined execution requires'):
        validate_execution({'execution': 'pipelined', 'encoding': {**encoding, field: value},
                            'readback_samples': 2})


def test_configure_pipeline_preserves_explicit_jobs_and_has_no_runtime_imports(tmp_path):
    template = read_json(EXAMPLES / 'pipeline.json')
    # The source intentionally does not exist: configuration must not inspect data.
    template['jobs'][0]['package_root'] = str(tmp_path / 'not-mounted-source')
    jobs = tmp_path / 'jobs.json'
    write_json(jobs, template['jobs'])
    output = tmp_path / 'pipeline.json'
    arguments = ['configure-pipeline', '--jobs', str(jobs),
        '--encoding', str(EXAMPLES / 'encoding_pipelined.json'),
        '--prepare-options', str(EXAMPLES / 'prepare.json'),
        '--context-config', str(EXAMPLES / 'context.json'),
        '--execution', 'pipelined', '--device', '3', '--publish-workers', '16',
        '--output-root', str(tmp_path / 'output'), '--scratch-root', str(tmp_path / 'scratch'),
        '--state-root', str(tmp_path / 'state'), '--output-config', str(output)]
    subprocess.run([sys.executable, '-c',
        'import sys; from wmtrain.cli import main; main(sys.argv[1:]); '
        'assert "torch" not in sys.modules; assert "diffsynth" not in sys.modules',
        *arguments], check=True, capture_output=True, text=True)
    config = read_json(output)
    assert config['jobs'] == template['jobs']
    assert config['encoding'] == read_json(EXAMPLES / 'encoding_pipelined.json')
    assert config['prepare_options'] == read_json(EXAMPLES / 'prepare.json')
    assert config['device'] == 3 and config['execution'] == 'pipelined'
    assert config['publish_workers'] == 16 and config['readback_samples'] == 2
    with pytest.raises(FileExistsError):
        main(arguments)


def test_configure_pipeline_does_not_write_an_invalid_pipelined_config(tmp_path):
    output = tmp_path / 'invalid.json'
    with pytest.raises(ValueError, match='Pipelined execution requires'):
        main(['configure-pipeline', '--jobs', str(EXAMPLES / 'pipeline.json'),
              '--encoding', str(EXAMPLES / 'encoding_fast.json'),
              '--prepare-options', str(EXAMPLES / 'prepare.json'),
              '--context-config', str(EXAMPLES / 'context.json'), '--execution', 'pipelined',
              '--device', '0', '--output-root', str(tmp_path / 'output'),
              '--scratch-root', str(tmp_path / 'scratch'), '--state-root', str(tmp_path / 'state'),
              '--output-config', str(output)])
    assert not output.exists()
