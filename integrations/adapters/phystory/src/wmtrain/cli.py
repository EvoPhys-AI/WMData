"""Prepare, encode once, and select A/B/C training views from immutable labels."""
import argparse
import os
from pathlib import Path

from .common import jobs_from_manifest, read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pipeline = sub.add_parser('pipeline', help='Local staging, persistent VAE, six policy groups, durable publication')
    pipeline.add_argument('--config', required=True)
    pipeline.add_argument('--resume', action='store_true')
    configure_pipeline = sub.add_parser('configure-pipeline', help='Write a single-device pipeline config without launching GPU work')
    for name in ('jobs', 'encoding', 'prepare-options', 'context-config', 'output-root',
                 'scratch-root', 'state-root', 'output-config'):
        configure_pipeline.add_argument('--' + name, required=True)
    configure_pipeline.add_argument('--device', type=int, required=True)
    configure_pipeline.add_argument('--execution', choices=('standard', 'pipelined'), default='standard')
    configure_pipeline.add_argument('--composition-version', default='adapter-work-v1')
    configure_pipeline.add_argument('--publish-workers', type=int, default=4)
    configure_pipeline.add_argument('--readback-samples', type=int, default=2)
    compose = sub.add_parser('compose', help='Assemble explicit committed annotation deltas without changing the source')
    compose.add_argument('--source', required=True)
    compose.add_argument('--deltas', required=True, help='JSON object mapping branch names to COMMITTED.json paths')
    compose.add_argument('--work', required=True)
    compose.add_argument('--version', required=True)
    status = sub.add_parser('status', help='Read the most recent pipeline attempt receipt')
    status.add_argument('--state', required=True)
    drain = sub.add_parser('drain', help='Request source-boundary drain; does not signal a process')
    drain.add_argument('--state', required=True)
    configure = sub.add_parser('configure')
    for name in ('jobs', 'encoding', 'policy', 'context-config', 'output-root', 'output-config'):
        configure.add_argument('--' + name, required=True)
    configure.add_argument('--devices', nargs='+', type=int, required=True)
    configure.add_argument('--prepare-workers', type=int, default=2)
    configure.add_argument('--prefetch-packages', type=int, default=4)
    configure.add_argument('--max-model-frames', type=int)
    configure.add_argument('--max-pose-gap-ms', type=float)
    configure.add_argument('--max-hand-distance-ms', type=float, default=100.)
    configure.add_argument('--missing-hand-policy', choices=('allow', 'reject'), default='allow')
    configure.add_argument('--split-bindings')
    configure.add_argument('--target-cudnn-benchmark', action=argparse.BooleanOptionalAction,
                           default=None, help='Opt-in T33 search flags; cuDNN may reuse plans for matching '
                                              'T1 shapes, so all four latent streams require validation')
    configure.add_argument('--target-cudnn-benchmark-limit', type=int,
                           help='Bound cuDNN search candidates; the supplied encoding JSON is retained if absent')
    configure.add_argument('--vae-fusion', choices=('none', 'memory_image', 'encoder_norm', 'memory_image_encoder_norm',
                                                   'memory_image_encoder_norm_spatial'),
                           help='encoder_norm passed the full eighteen-package total 0.5%% relative-L2 gate; '
                                'memory_image_encoder_norm and its spatial-padding mode passed 1%% gates. '
                                'Fast configs select spatial padding and scoped T33 cuDNN search. '
                                'memory_image alone remains experimental; larger target batches and blank '
                                'packing are not promoted. '
                                'Absent keeps the encoding JSON value.')
    run = sub.add_parser('run')
    run.add_argument('--config', required=True)
    run.add_argument('--device', type=int, required=True)
    batch = sub.add_parser('batch')
    batch.add_argument('--config', required=True)
    batch.add_argument('--resume', action='store_true')
    batch_select = sub.add_parser('batch-select')
    batch_select.add_argument('--config', required=True, help='Original batch configuration')
    batch_select.add_argument('--policy', required=True)
    batch_select.add_argument('--context-config', required=True)
    batch_select.add_argument('--output', required=True)
    freeze = sub.add_parser('freeze-targets')
    freeze.add_argument('--view', action='append', required=True)
    freeze.add_argument('--count', type=int, required=True)
    freeze.add_argument('--seed', type=int, required=True)
    freeze.add_argument('--output', required=True)
    freeze.add_argument('--comparison-factor', choices=('policy', 'b_fraction', 'context_eligibility'), default='policy')
    freeze.add_argument('--path-map', help='Explicit mounted-path mapping for view, bank and quality references')
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--jobs', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--max-model-frames', type=int)
    prepare.add_argument('--max-pose-gap-ms', type=float)
    prepare.add_argument('--max-hand-distance-ms', type=float, default=100.)
    prepare.add_argument('--missing-hand-policy', choices=('allow', 'reject'), default='allow')
    prepare.add_argument('--split-bindings', help='Explicit RGB capture-gap bindings; true starts a new segment')
    encode = sub.add_parser('encode')
    encode.add_argument('--plans', required=True)
    encode.add_argument('--cache', required=True)
    encode.add_argument('--config', required=True)
    encode.add_argument('--device', type=int, required=True)
    encode.add_argument('--resume', action='store_true')
    encode.add_argument('--path-map', help='Explicit mounted-path prefix mapping JSON')
    select = sub.add_parser('select')
    select.add_argument('--plans', required=True)
    select.add_argument('--cache', required=True)
    select.add_argument('--policy', required=True)
    select.add_argument('--context-config', required=True)
    select.add_argument('--output', required=True)
    select.add_argument('--path-map', help='Explicit mounted-path prefix mapping JSON')
    validate = sub.add_parser('validate-view')
    validate.add_argument('--view', required=True)
    validate.add_argument('--output', required=True)
    validate.add_argument('--samples', type=int, default=8)
    validate.add_argument('--path-map', help='Explicit mounted-path mapping for view, bank and quality references')
    args = parser.parse_args(argv)
    if args.command == 'pipeline':
        from .pipeline import pipeline_run
        result = pipeline_run(read_json(args.config), resume=args.resume)
        print(result)
        return 0 if result['status'] == 'complete' else 2
    elif args.command == 'configure-pipeline':
        from .pipeline import validate_execution
        if Path(args.output_config).exists():
            raise FileExistsError(args.output_config)
        config = {name: vars(args)[name] for name in ('device', 'execution', 'output_root',
            'scratch_root', 'state_root', 'composition_version', 'publish_workers', 'readback_samples')}
        config.update(jobs=jobs_from_manifest(args.jobs), encoding=read_json(args.encoding),
                      prepare_options=read_json(args.prepare_options),
                      context_config=read_json(args.context_config))
        validate_execution(config)
        write_json(args.output_config, config)
        print({'config': args.output_config, 'jobs': len(config['jobs']), 'gpu_work_launched': False})
    elif args.command == 'compose':
        from .compose import compose
        root, selected = compose(args.source, read_json(args.deltas), args.work, args.version)
        print({'package_root': str(root), 'added_streams': selected})
    elif args.command == 'status':
        attempt = Path(read_json(Path(args.state) / 'LATEST_ATTEMPT.json')['path'])
        path = attempt / 'summary.json'
        print(read_json(path if path.exists() else attempt / 'status.json'))
    elif args.command == 'drain':
        state = Path(args.state)
        if not (state / 'LATEST_ATTEMPT.json').is_file():
            raise ValueError('No pipeline attempt in ' + str(state))
        (state / 'DRAIN').touch()
        print({'requested': 'drain', 'state': str(state)})
    elif args.command == 'configure':
        if Path(args.output_config).exists():
            raise FileExistsError(args.output_config)
        config = {'jobs': jobs_from_manifest(args.jobs), 'encoding': read_json(args.encoding),
            'policy': read_json(args.policy), 'context_config': read_json(args.context_config),
            'output_root': args.output_root, 'devices': args.devices,
            'prepare_workers': args.prepare_workers, 'prefetch_packages': args.prefetch_packages,
            'prepare_options': {name: vars(args)[name] for name in ('max_model_frames',
                'max_pose_gap_ms', 'max_hand_distance_ms', 'missing_hand_policy')}}
        config['prepare_options']['split_bindings'] = {} if args.split_bindings is None else read_json(args.split_bindings)
        if args.vae_fusion is not None:
            config['encoding']['vae_fusion'] = args.vae_fusion
        if args.target_cudnn_benchmark is not None:
            config['encoding']['target_cudnn_benchmark'] = args.target_cudnn_benchmark
        if args.target_cudnn_benchmark_limit is not None:
            config['encoding']['target_cudnn_benchmark_limit'] = args.target_cudnn_benchmark_limit
        if config['encoding']['vae_fusion'] not in ('none', 'memory_image', 'encoder_norm', 'memory_image_encoder_norm',
                                                   'memory_image_encoder_norm_spatial'):
            raise ValueError('Unsupported encode-only VAE fusion mode')
        write_json(args.output_config, config)
        print({'config': args.output_config, 'jobs': len(config['jobs']), 'gpu_work_launched': False})
    elif args.command == 'freeze-targets':
        from .common import bootstrap_model
        bootstrap_model()
        from .experiments import freeze_targets
        result = freeze_targets(args.view, args.count, args.seed, args.output,
                                comparison_factor=args.comparison_factor,
                                path_map={} if args.path_map is None else read_json(args.path_map))
        print({key: result[key] for key in ('status', 'target_count', 'common_available')})
    elif args.command == 'batch':
        from .batch import batch_run
        result = batch_run(read_json(args.config), resume=args.resume)
        print({key: result[key] for key in ('status', 'successful_jobs', 'elapsed_seconds')})
    elif args.command == 'batch-select':
        from .views import build_view
        config = read_json(args.config)
        policy, context = read_json(args.policy), read_json(args.context_config)
        reports = []
        for job in config['jobs']:
            root = Path(config['output_root']) / 'jobs' / job['id']
            view = build_view(read_json(root / 'prepared/index.json'), policy, root / 'latents',
                              Path(args.output) / job['id'], context)
            reports.append({'id': job['id'], 'counts': view['natural_window_counts']})
        write_json(Path(args.output) / 'summary.json', {'jobs': reports, 'vae_calls': 0})
        print({'jobs': len(reports), 'vae_calls': 0})
    elif args.command == 'run':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device)
        from .common import configure_worker_cpu
        configure_worker_cpu()
        from .process import process_run
        result = process_run(read_json(args.config))
        print({key: result[key] for key in ('status', 'natural_window_counts', 'elapsed_seconds')})
    elif args.command == 'prepare':
        from .prepare import prepare_run
        options = {name: vars(args)[name] for name in ('max_model_frames', 'max_pose_gap_ms',
                                                'max_hand_distance_ms', 'missing_hand_policy')}
        options['split_bindings'] = {} if args.split_bindings is None else read_json(args.split_bindings)
        result = prepare_run(jobs_from_manifest(args.jobs), args.output, options)
        print({'sequences': len(result['sequences']), 'rejected': len(result['rejected'])})
    elif args.command == 'encode':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device)
        from .common import configure_worker_cpu
        configure_worker_cpu()
        from .encode import encode_run
        from .common import mapped_plan_index
        mapping = {} if args.path_map is None else read_json(args.path_map)
        plans = mapped_plan_index(read_json(args.plans), mapping, args.cache + '.mapped-plans')
        result = encode_run(plans, args.cache, read_json(args.config), resume=args.resume)
        print({key: result[key] for key in ('status', 'encoded_sequences', 'reused_sequences', 'elapsed_seconds')})
    elif args.command == 'select':
        from .views import build_view
        from .common import remap_paths
        mapping = {} if args.path_map is None else read_json(args.path_map)
        result = build_view(remap_paths(read_json(args.plans), mapping), read_json(args.policy), args.cache,
                            args.output, read_json(args.context_config))
        print(result['natural_window_counts'])
    else:
        from .common import bootstrap_model
        bootstrap_model()
        import torch
        from .sampler import PolicyDataset
        mapping = {} if args.path_map is None else read_json(args.path_map)
        dataset = PolicyDataset(args.view, path_map=mapping)
        records = []
        for position in range(min(args.samples, len(dataset))):
            sample = dataset[position]
            assert all(torch.isfinite(sample[name]).all() for name in
                       ('target_latents', 'target_keypoint_latents', 'context_latents', 'context_keypoint_latents'))
            records.append({'sample_id': sample['sample_id'],
                            'context_frame_indices': sample['context_frame_indices']})
        result = {'status': 'pass', 'training_samples': len(dataset),
                  'checked_samples': len(records), 'withheld_context_shortfalls': len(dataset.withheld),
                  'samples': records}
        write_json(args.output, result)
        print(result)


if __name__ == '__main__':
    raise SystemExit(main())
