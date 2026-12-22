"""Persistent VAE encoding of generic plans, independent from selection Policy."""
from pathlib import Path
import time
from types import SimpleNamespace

from .common import RGB_FRAME_LOCATOR, bootstrap_model, read_json, write_json


def signature(plan, config):
    if plan.get('rgb_frame_locator') != RGB_FRAME_LOCATOR:
        raise ValueError('Prepared RGB locator is legacy or unverified; regenerate preparation in a new output root')
    # Dataset versions freeze source payloads; selectors and alignment options
    # also determine pixels, skeletons and frame indices within that version.
    fields = ('dataset_id', 'dataset_version', 'trajectory_index', 'trajectory_id',
              'sequence_id', 'segment_index', 'segment_model_frame_offset',
              'rgb_stream_id', 'camera_pose_stream_id', 'camera_calibration_stream_id',
              'hand_stream_ids', 'camera_frame_id', 'pixel_domain_id',
              'video_filter', 'video_stream_index', 'rgb_frame_locator', 'model_frame_count',
              'source_resolution', 'output_resolution', 'spatial_transform',
              'calibration_schema', 'training_contract', 'pose_gap_policy_ms',
              'missing_hand_policy', 'prepare_options')
    execution_only = {'build_directory', 'profile_cuda', 'frame_prefetch'}
    return {'format': 'wmtrain_latent_identity_v3',
            'plan': {name: plan[name] for name in fields},
            'encoding': {name: value for name, value in config.items()
                         if name not in execution_only}}


def verified_sequence(plan, cache_root, config):
    width, height = plan['output_resolution']
    marker = Path(cache_root) / f'{width}x{height}' / 'complete' / (plan['sequence_id'] + '.json')
    if not marker.is_file():
        return False
    receipt = read_json(marker)
    if receipt['identity'] != signature(plan, config):
        raise ValueError('Existing latent cache configuration differs: ' + str(marker))
    for member in receipt['members']:
        path = Path(cache_root) / member['path']
        if path.stat().st_size != member['size']:
            raise ValueError('Existing latent member is incomplete: ' + str(path))
    return True


class PersistentEncoder:
    """Own one worker's VAE/backend and reuse them across independent jobs."""

    def __init__(self, config):
        self.config = dict(config)
        self.pipe = None
        self.backend = None
        self.jobs_encoded = 0
        self.model_load_count = 0

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if self.backend is not None:
            self.backend.__exit__(error_type, error, traceback)
        self.backend = None
        self.pipe = None
        return False

    def _load(self):
        if self.pipe is not None:
            return 0.0
        import torch
        from wmtrain.model.preprocess import encode_wmdata as encoder
        from .gpu import install_encoder

        started = time.perf_counter()
        torch.cuda.set_device(0)
        self.pipe = encoder.build_memory_pipeline(model_dir=Path(self.config['model_dir']),
            include_dit=False, include_text_encoder=False, include_vae=True, device='cuda')
        self.backend = install_encoder(self.pipe, mode=self.config['backend'],
            channels_last=self.config['channels_last'],
            build_directory=self.config['build_directory'], profile_cuda=self.config['profile_cuda'],
            encoder=encoder, vae_fusion=self.config['vae_fusion'],
            memory_batch_size=self.config['memory_batch_size'],
            target_cudnn_benchmark=self.config['target_cudnn_benchmark'],
            target_cudnn_benchmark_limit=self.config['target_cudnn_benchmark_limit'])
        self.backend.__enter__()
        self.model_load_count += 1
        return time.perf_counter() - started

    def encode(self, index, cache_root, *, resume=False):
        bootstrap_model()
        import torch
        from wmtrain.model.preprocess import encode_wmdata as encoder
        from wmtrain.model.preprocess.finalize_wmdata import finalize_variant

        started = time.perf_counter()
        config = self.config
        for plan in index['sequences']:
            signature(plan, config)
        cache_root = Path(cache_root).resolve()
        if cache_root.exists() and not resume:
            raise FileExistsError('Latent cache exists; explicitly resume it: ' + str(cache_root))
        cache_root.mkdir(parents=True, exist_ok=True)
        pending = [plan for plan in index['sequences'] if not verified_sequence(plan, cache_root, config)]
        if not pending:
            return {'status': 'pass', 'encoded_sequences': 0, 'reused_sequences': len(index['sequences']),
                    'vae_calls': 0, 'model_load_seconds': 0.0,
                    'elapsed_seconds': time.perf_counter() - started}
        for plan in pending:
            width, height = plan['output_resolution']
            sequence_root = cache_root / f'{width}x{height}' / 'cache/trajectories' / plan['sequence_id']
            if sequence_root.exists():
                raise ValueError('Uncommitted latent output retained; use a fresh cache after inspection: ' + str(sequence_root))
        args = SimpleNamespace(output_root=cache_root, model_dir=Path(config['model_dir']),
            prompt_emb_source=Path(config['prompt_emb_source']), prompt_text='', device='cuda',
            memory_batch_size=config['memory_batch_size'], target_batch_size=config['target_batch_size'],
            shard_size=config['shard_size'], tiled=False, vectorized_vae=True,
            tile_size_h=34, tile_size_w=34, tile_stride_h=18, tile_stride_w=16,
            frame_prefetch=config['frame_prefetch'], pinned_vae_input=True,
            prefetch_clips=True, vae_channels_last=False, cache_blank_keypoints=False,
            blank_target_latent=None)
        prompt_path = encoder.prepare_prompt_cache(args)
        load_seconds = self._load()
        before = self.backend.statistics()
        encoded = []
        for position, plan in enumerate(pending):
            plan_path = (Path(plan['plan_path']) if 'plan_path' in plan
                         else Path(plan['timeline_path']).with_name('plan.json'))
            timing = encoder.encode_plan(args, plan_path, self.pipe, prompt_path,
                                         load_seconds if position == 0 else 0.)
            width, height = plan['output_resolution']
            variant = cache_root / f'{width}x{height}'
            sequence_root = variant / 'cache/trajectories' / plan['sequence_id']
            paths = [p for p in sequence_root.rglob('*') if p.is_file()]
            paths.extend([variant / 'samples' / (plan['sequence_id'] + '.pt'),
                          variant / 'fragments' / (plan['sequence_id'] + '.json'), prompt_path])
            receipt = {'status': 'complete', 'identity': signature(plan, config),
                'quality_root': plan['quality_root'], 'timing': timing,
                'members': [{'path': str(p.relative_to(cache_root)), 'size': p.stat().st_size} for p in paths]}
            write_json(variant / 'complete' / (plan['sequence_id'] + '.json'), receipt)
            encoded.append(timing)
        after = self.backend.statistics()
        statistics = {key: after[key] - before[key]
                      if isinstance(after[key], (int, float)) and not isinstance(after[key], bool)
                      else after[key] for key in after}
        variants = [finalize_variant(p) for p in sorted(cache_root.glob('*x*')) if (p / 'fragments').is_dir()]
        self.jobs_encoded += 1
        result = {'status': 'pass', 'encoded_sequences': len(pending),
                  'reused_sequences': len(index['sequences']) - len(pending),
                  'vae_calls': sum(t['memory_vae_calls'] + t['target_vae_calls'] for t in encoded),
                  'model_load_seconds': load_seconds, 'backend': statistics, 'sequences': encoded,
                  'variants': variants, 'policy_independent': True,
                  'worker_model_load_count': self.model_load_count,
                  'worker_jobs_encoded': self.jobs_encoded,
                  'cpu_torch_threads': torch.get_num_threads(),
                  'elapsed_seconds': time.perf_counter() - started}
        write_json(cache_root / 'ENCODE_COMPLETE.json', result)
        return result


def encode_run(index, cache_root, config, *, resume=False):
    with PersistentEncoder(config) as encoder:
        return encoder.encode(index, cache_root, resume=resume)
