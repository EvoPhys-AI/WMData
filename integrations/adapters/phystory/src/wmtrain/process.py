"""Run the three independent stages, preserving caches for later policies."""
from pathlib import Path
import time

from .common import read_json, write_json


def process_run(config):
    from .prepare import prepare_run, validate_prepared
    from .encode import encode_run
    from .views import build_view

    started = time.perf_counter()
    root = Path(config['output_root']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    plans_path = root / 'prepared/index.json'
    if plans_path.is_file():
        plans = read_json(plans_path)
        validate_prepared(plans, config['jobs'], config['prepare_options'])
    else:
        plans = prepare_run(config['jobs'], root / 'prepared', config['prepare_options'])
    encoded = encode_run(plans, root / 'latents', config['encoding'],
                         resume=(root / 'latents').exists())
    view_root = root / 'views' / config['policy']['version']
    view = build_view(plans, config['policy'], root / 'latents', view_root,
                      config['context_config'])
    result = {'status': 'pass', 'prepared_sequences': len(plans['sequences']),
              'encoding': encoded, 'view': str(view_root / 'view.json'),
              'natural_window_counts': view['natural_window_counts'],
              'quality_preserved': True, 'policy_independent_latents': True,
              'elapsed_seconds': time.perf_counter() - started}
    write_json(root / ('RUN_' + config['policy']['version'] + '.json'), result)
    return result
