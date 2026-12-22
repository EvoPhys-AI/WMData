"""Freeze an equal, actually trainable Target cohort across Policy views."""
import json
from pathlib import Path
import random


def _context_eligibility_policy(reference, candidate):
    fixed = lambda policy: {key: value for key, value in policy.items()
                            if key not in ('version', 'hard', 'soft')}
    if fixed(reference) != fixed(candidate):
        raise ValueError('Context-eligibility comparison fixes bindings, rule expressions, required labels and unknown handling')
    old_hard, old_soft = set(reference['hard']), set(reference['soft'])
    new_hard, new_soft = set(candidate['hard']), set(candidate['soft'])
    if old_hard | old_soft != new_hard | new_soft:
        raise ValueError('Context-eligibility comparison only moves existing hard/soft rules')
    moved = []
    for name in sorted(old_hard | old_soft):
        before = (name in old_hard, name in old_soft)
        after = (name in new_hard, name in new_soft)
        if before == after:
            continue
        if {before, after} != {(True, False), (False, True)}:
            raise ValueError('Context-eligibility rule changes must be hard-to-soft or soft-to-hard')
        moved.append(name)
    if not moved:
        raise ValueError('Use the b_fraction comparison for unchanged Policy eligibility')
    return moved


def _natural_windows(view):
    result = {}
    for report in view['reports']:
        scope = report['scope']
        identity = tuple(scope[key] for key in
            ('dataset_id', 'dataset_version', 'trajectory_index', 'rgb_stream_id',
             'segment_id', 'start_ns', 'end_ns'))
        for window in report['windows']:
            identifier = window['id']
            if identifier in result:
                raise ValueError('Natural window IDs must be unique within a Policy view')
            cutoff = window['context_before_ns'] if 'context_before_ns' in window else window['start_ns']
            result[identifier] = {'identity': (identity, window['start_ns'], window['end_ns'], cutoff),
                                  'class': window['class'], 'rules': window['rules']}
    return result


def _context_eligibility_windows(reference, candidate):
    old, new = _natural_windows(reference), _natural_windows(candidate)
    if old.keys() != new.keys():
        raise ValueError('Context-eligibility comparison fixes all natural candidate windows')
    changes = []
    for identifier, before in old.items():
        after = new[identifier]
        if before['identity'] != after['identity'] or before['rules'] != after['rules']:
            raise ValueError('Context-eligibility comparison cannot change window scopes or frozen rule evidence')
        if before['class'] != after['class']:
            if {before['class'], after['class']} != {'A', 'B'}:
                raise ValueError('Context-eligibility comparison may change A/B only; C and review must stay fixed')
            changes.append(identifier)
    return changes


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def freeze_targets(view_paths, count, seed, output, *, comparison_factor='policy', path_map=None):
    """Restrict views to common ready C Targets without loading VAE or latents.

    PolicyDataset initialization reads CPU bank metadata and memory tables to
    enforce the exact causal Context quotas. Natural C candidates that lack
    Context are not counted as available Targets. Original views stay intact.
    """
    from .common import remap_paths
    from .sampler import PolicyDataset, load_policy_view

    if type(count) is not int or count <= 0 or type(seed) is not int:
        raise ValueError('count must be a positive integer and seed an integer')
    if comparison_factor not in ('policy', 'b_fraction', 'context_eligibility'):
        raise ValueError('comparison_factor must be policy, b_fraction or context_eligibility')
    mapping = {} if path_map is None else dict(path_map)
    paths = [Path(remap_paths(str(path), mapping)).resolve() for path in view_paths]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('compare at least two distinct Policy view paths')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    views, ready_maps, summaries = [], [], []
    cache_root, context_config = None, None
    for path in paths:
        view, effective_mapping, _ = load_policy_view(path, mapping)
        current_cache = str(Path(view['latent_cache_root']).resolve())
        eligibility = None
        if cache_root is None:
            cache_root, context_config = current_cache, view['context_config']
        elif current_cache != cache_root:
            raise ValueError('fixed-Target comparison requires the same latent cache and Context configuration')
        elif comparison_factor == 'policy' and view['context_config'] != context_config:
            raise ValueError('fixed-Target comparison requires the same latent cache and Context configuration')
        elif comparison_factor == 'b_fraction':
            current_budget = {key: value for key, value in view['context_config'].items() if key != 'b_fraction'}
            original_budget = {key: value for key, value in context_config.items() if key != 'b_fraction'}
            if current_budget != original_budget or view['policy'] != views[0]['policy']:
                raise ValueError('B-fraction comparison requires the same Policy, history span and Context slots')
        elif comparison_factor == 'context_eligibility':
            current_budget = {key: value for key, value in view['context_config'].items() if key != 'b_fraction'}
            original_budget = {key: value for key, value in context_config.items() if key != 'b_fraction'}
            if current_budget != original_budget:
                raise ValueError('Context-eligibility comparison fixes history span and Context slots')
            moved = _context_eligibility_policy(views[0]['policy'], view['policy'])
            changed = _context_eligibility_windows(views[0], view)
            eligibility = {'moved_hard_soft_rules': moved, 'A_B_changed_window_ids': changed}
        dataset = PolicyDataset(view)
        ready = {}
        for entry, selected in dataset.records:
            identifier = entry['window_id']
            if identifier in ready:
                raise ValueError('ready Target IDs must be unique within each view: ' + identifier)
            ready[identifier] = entry
        ready_maps.append(ready)
        views.append(view)
        summary = {'source_view': str(path), 'policy_version': view['policy_version'],
            'effective_path_map': effective_mapping,
            'context_config': view['context_config'],
            'natural_window_counts': view['natural_window_counts'],
            'natural_C_candidates': len(view['samples']), 'ready_target_count': len(ready),
            'withheld_context_shortfalls': len(dataset.withheld)}
        if eligibility is not None:
            summary['context_eligibility_change'] = eligibility
        summaries.append(summary)
    common = set(ready_maps[0]).intersection(*(set(ready) for ready in ready_maps[1:]))
    if len(common) < count:
        raise ValueError(f'insufficient common ready C Targets: common_available={len(common)}, requested={count}')
    ordered_common = sorted(common)
    for identifier in ordered_common:
        reference = ready_maps[0][identifier]
        identity = (Path(reference['bank_path']).resolve(), reference['sample_index'])
        if any((Path(ready[identifier]['bank_path']).resolve(), ready[identifier]['sample_index']) != identity
               for ready in ready_maps[1:]):
            raise ValueError('common Target ID names different latent-cache samples: ' + identifier)
    chosen = random.Random(seed).sample(ordered_common, count)
    output.mkdir(parents=True, exist_ok=False)
    for position, (view, ready, summary) in enumerate(zip(views, ready_maps, summaries)):
        destination = output / f'view_{position:02d}' / 'restricted_view.json'
        restricted = {**view, 'samples': [ready[identifier] for identifier in chosen],
            'path_map': summary['effective_path_map'],
            'restriction': {'format': 'wmtrain_fixed_target_restriction_v1', 'seed': seed,
                            'target_count': count, 'common_available': len(common),
                            'chosen_ids': chosen, 'source_view': summary['source_view']}}
        _write_json(destination, restricted)
        summary['output_view'] = str(destination)
    manifest = {'format': 'wmtrain_fixed_target_experiment_v1', 'status': 'ready',
        'comparison_factor': comparison_factor,
        'path_map': mapping,
        'seed': seed, 'target_count': count, 'common_available': len(common),
        'chosen_ids': chosen, 'latent_cache_root': cache_root, 'context_config': context_config,
        'views': summaries, 'vae_calls': 0,
        'scope': 'Equal ready C Target IDs and count, same latent cache and fixed history span/Context slots; the explicitly named comparison factor is recorded. No training run or quality-gain claim.'}
    _write_json(output / 'manifest.json', manifest)
    return manifest
