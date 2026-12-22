#!/usr/bin/env python3
"""VAE-encode one prepared WMData sequence into indexed training assets."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from wmtrain.model.preprocess.wmdata_common import (
    DEFAULT_MEMORY_BINS,
    FRAMES_PER_CLIP,
    MEMORY_FPS,
    memory_frame_indices,
    MODEL_FPS,
    SECTION_STEP,
    apply_letterbox,
    atomic_json_dump,
    atomic_torch_save,
    project_camera_points,
    relative_pose12,
    sample_id,
    target_frame_indices,
)
from wmtrain.model.dataset.latent_storage import save_latent_shard


def build_memory_pipeline(**kwargs):
    from wmtrain.model.utils.model_loading import build_memory_pipeline as build
    return build(**kwargs)


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)
HAND_COLORS = ((255, 80, 80), (80, 140, 255))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument("--plan-list", type=Path)
    parser.add_argument("--plan-index", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-batch-size", type=int, default=16)
    parser.add_argument("--target-batch-size", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--tiled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--vectorized-vae", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tile-size-h", type=int, default=34)
    parser.add_argument("--tile-size-w", type=int, default=34)
    parser.add_argument("--tile-stride-h", type=int, default=18)
    parser.add_argument("--tile-stride-w", type=int, default=16)
    parser.add_argument("--prompt-text", default="")
    parser.add_argument("--prompt-emb-source", type=Path)
    parser.add_argument("--frame-prefetch", type=int, default=0)
    parser.add_argument("--pinned-vae-input", action="store_true")
    parser.add_argument("--prefetch-clips", action="store_true")
    parser.add_argument("--vae-channels-last", action="store_true")
    parser.add_argument("--cache-blank-keypoints", action="store_true")
    args = parser.parse_args()
    args.blank_target_latent = None
    if args.plan_list is not None:
        args.plan.extend(
            Path(line.strip())
            for line in args.plan_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if args.plan_index is not None:
        plan_index = json.loads(args.plan_index.read_text(encoding="utf-8"))
        if plan_index["format"] != "evophys_wmdata_training_plan_index_v2":
            raise ValueError(f"Unsupported plan index format: {plan_index['format']}")
        args.plan.extend(
            Path(sequence["timeline_path"]).with_name("plan.json")
            for sequence in plan_index["sequences"]
        )
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    args.plan = args.plan[args.shard_index::args.num_shards]
    if not args.plan:
        parser.error("this shard contains no plans")
    return args


class SequentialVideoReader:
    def __init__(self, path: str | Path, video_filter: str | None = None, video_stream_index: int | None = None):
        # Preparation records source PTS. The RGB pipe needs one frame per source frame, in order.
        self.reader = imageio.get_reader(
            str(path), format="ffmpeg",
            output_params=(["-map", f"0:{video_stream_index}"] if video_stream_index is not None else [])
            + (["-vf", video_filter] if video_filter is not None else [])
            + ["-fps_mode", "passthrough"],
        )
        self.position = -1
        self.frame = None

    def get(self, position: int) -> np.ndarray:
        position = int(position)
        if position < self.position:
            raise ValueError(f"Video frame requests must be nondecreasing: {position} < {self.position}")
        while self.position < position:
            self.frame = np.asarray(self.reader.get_next_data())
            self.position += 1
        return self.frame

    def close(self) -> None:
        self.reader.close()


class LatentShardWriter:
    def __init__(self, sequence_root: Path, kind: str, shard_size: int):
        self.sequence_root = sequence_root
        self.kind = kind
        self.shard_size = int(shard_size)
        self.frames = []
        self.latents = []
        self.shards = []

    def add(self, frame_indices: list[int], latents: torch.Tensor) -> None:
        if len(frame_indices) != int(latents.shape[0]):
            raise ValueError(f"{self.kind} received {len(frame_indices)} frames for {latents.shape[0]} latents")
        for frame_index, latent in zip(frame_indices, latents):
            if self.frames and int(frame_index) <= self.frames[-1]:
                raise ValueError(f"{self.kind} frame indices must be strictly increasing")
            if self.shards and int(frame_index) <= self.shards[-1]["frames"][-1]:
                raise ValueError(f"{self.kind} frame indices must be globally increasing")
            self.frames.append(int(frame_index))
            self.latents.append(latent.detach().cpu().contiguous())
            if len(self.frames) == self.shard_size:
                self.flush()

    def flush(self) -> None:
        if not self.frames:
            return
        shard_index = len(self.shards)
        relative_path = Path("shards") / f"{self.kind}_shard{shard_index:05d}.zst"
        latent_tensor = torch.stack(self.latents, dim=0).contiguous()
        save_latent_shard(
            {
                "format": "evophys_indexed_latent_shard_v2",
                "kind": self.kind,
                "frames": list(self.frames),
                "latents": latent_tensor,
            },
            self.sequence_root / relative_path,
        )
        self.shards.append({
            "path": relative_path.as_posix(),
            "frames": list(self.frames),
            "shape": list(latent_tensor.shape),
            "dtype": str(latent_tensor.dtype),
        })
        self.frames.clear()
        self.latents.clear()

    def finish(self) -> list[dict]:
        self.flush()
        return self.shards


def image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).to(dtype=torch.float32) / 127.5 - 1.0


def project_hand_points(
    points_ref: np.ndarray,
    c2w: np.ndarray,
    calibration: np.ndarray,
    calibration_schema: str,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.asarray(c2w[:3, :3], dtype=np.float64)
    translation = np.asarray(c2w[:3, 3], dtype=np.float64)
    points_camera = (np.asarray(points_ref, dtype=np.float64) - translation) @ rotation
    return project_camera_points(points_camera, calibration, calibration_schema)


def render_keypoints(
    image_size: tuple[int, int],
    landmarks: np.ndarray,
    hand_valid: np.ndarray,
    c2w: np.ndarray,
    calibration: np.ndarray,
    calibration_valid: bool,
    calibration_schema: str | None,
) -> Image.Image:
    canvas = Image.new("RGB", image_size, (0, 0, 0))
    if not calibration_valid or calibration_schema is None:
        return canvas
    draw = ImageDraw.Draw(canvas)
    width, height = image_size
    for side_index in range(2):
        if not bool(hand_valid[side_index]):
            continue
        pixels, valid = project_hand_points(
            landmarks[side_index], c2w, calibration, calibration_schema
        )
        valid &= (
            (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        )
        color = HAND_COLORS[side_index]
        for start, end in HAND_CONNECTIONS:
            if valid[start] and valid[end]:
                draw.line((tuple(pixels[start]), tuple(pixels[end])), fill=color, width=4)
        for point, point_valid in zip(pixels, valid):
            if point_valid:
                x, y = point
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    return canvas


def encode_batch(pipe, videos: list[torch.Tensor], args: argparse.Namespace) -> torch.Tensor:
    if args.pinned_vae_input:
        staging = torch.empty((len(videos), *videos[0].shape), dtype=pipe.torch_dtype, pin_memory=True)
        for target, source in zip(staging, videos):
            target.copy_(source)
        batch = staging.to(device=pipe.device, non_blocking=True)
    else:
        batch = torch.stack(videos, dim=0).to(dtype=pipe.torch_dtype, device=pipe.device)
    with torch.no_grad():
        if args.vectorized_vae:
            if args.tiled:
                raise ValueError("Vectorized VAE encoding requires --no-tiled")
            return pipe.vae.single_encode(batch, pipe.device).detach().cpu()
        return pipe.encode_video(
            batch,
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
        ).detach().cpu()


def tree_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: tree_to_cpu(item) for key, item in value.items()}
    return value


def prepare_prompt_cache(args: argparse.Namespace) -> Path:
    prompt_path = args.output_root / "cache" / "prompts" / "prompt_emb.pt"
    if prompt_path.exists():
        return prompt_path.resolve()
    if args.prompt_emb_source is not None:
        prompt_emb = torch.load(args.prompt_emb_source, map_location="cpu", weights_only=False)
    else:
        text_pipe = build_memory_pipeline(
            model_dir=args.model_dir,
            include_dit=False,
            include_text_encoder=True,
            include_vae=False,
            device=args.device,
        )
        prompt_emb = tree_to_cpu(text_pipe.encode_prompt(args.prompt_text))
        del text_pipe
        if hasattr(torch, "musa"):
            torch.musa.empty_cache()
    atomic_torch_save(prompt_emb, prompt_path)
    return prompt_path.resolve()


def flush_memory_batch(pipe, frame_indices, rgb_videos, keypoint_videos, writers, args) -> tuple[float, float]:
    if not frame_indices:
        return 0.0, 0.0
    batch_size = len(rgb_videos)
    started_at = time.perf_counter()
    encoded = encode_batch(pipe, rgb_videos + keypoint_videos, args)
    vae_seconds = time.perf_counter() - started_at
    started_at = time.perf_counter()
    writers["rgb"].add(frame_indices, encoded[:batch_size])
    writers["keypoint"].add(frame_indices, encoded[batch_size:])
    write_seconds = time.perf_counter() - started_at
    frame_indices.clear()
    rgb_videos.clear()
    keypoint_videos.clear()
    return vae_seconds, write_seconds


def encode_targets_with_blank_cache(pipe, rgb_videos, keypoint_videos, args):
    batch_size = len(rgb_videos)
    videos = rgb_videos + keypoint_videos
    outputs = [None] * len(videos)
    blank = [bool(torch.all(video == (0 if video.dtype == torch.uint8 else -1)))
             for video in keypoint_videos]
    if any(blank) and args.blank_target_latent is None:
        video = keypoint_videos[blank.index(True)]
        first = encode_batch(pipe, [video, video], args)
        assert torch.equal(first[0], first[1])
        args.blank_target_latent = first[0]
    pending = list(range(batch_size))
    for index, is_blank in enumerate(blank):
        if is_blank:
            outputs[batch_size + index] = args.blank_target_latent
        else:
            pending.append(batch_size + index)
    # Preserve the original two-video CUDA shape while packing useful work.
    for start in range(0, len(pending), 2):
        indices = pending[start:start + 2]
        selected = [videos[index] for index in indices]
        if len(selected) == 1:
            selected.append(selected[0])
        result = encode_batch(pipe, selected, args)
        for index, tensor in zip(indices, result):
            outputs[index] = tensor
    return torch.stack(outputs)


def flush_target_batch(pipe, clip_indices, rgb_videos, keypoint_videos, writers, args) -> tuple[float, float]:
    if not clip_indices:
        return 0.0, 0.0
    batch_size = len(rgb_videos)
    started_at = time.perf_counter()
    if args.cache_blank_keypoints:
        encoded = encode_targets_with_blank_cache(pipe, rgb_videos, keypoint_videos, args)
    else:
        encoded = encode_batch(pipe, rgb_videos + keypoint_videos, args)
    vae_seconds = time.perf_counter() - started_at
    started_at = time.perf_counter()
    for batch_position, clip_idx in enumerate(clip_indices):
        frames = target_frame_indices(clip_idx)
        first_new_latent = 0 if clip_idx == 0 else 1
        selected_frames = frames[first_new_latent:]
        rgb_latents = encoded[batch_position, :, first_new_latent:].permute(1, 0, 2, 3).unsqueeze(2)
        keypoint_latents = encoded[batch_size + batch_position, :, first_new_latent:].permute(1, 0, 2, 3).unsqueeze(2)
        writers["target_rgb"].add(selected_frames, rgb_latents)
        writers["target_keypoint"].add(selected_frames, keypoint_latents)
    clip_indices.clear()
    rgb_videos.clear()
    keypoint_videos.clear()
    return vae_seconds, time.perf_counter() - started_at


def build_samples(metadata, arrays, variant_root: Path, sequence_root: Path, prompt_path: Path) -> list[dict]:
    sequence_id = metadata["sequence_id"]
    usable_frames = int(metadata["model_frame_count"])
    memory_frames = memory_frame_indices(usable_frames)
    entries = []
    samples = []
    cache_root = variant_root / "cache" / "trajectories"
    clip_count = (usable_frames - 1) // SECTION_STEP
    for clip_idx in range(clip_count):
        target_frames = target_frame_indices(clip_idx)
        anchor_frame = target_frames[0]
        prefix_end = int(np.searchsorted(memory_frames, anchor_frame, side="left"))
        target_c2ws = arrays["c2ws"][target_frames]
        identifier = sample_id(sequence_id, clip_idx)
        sample = {
            "format": "sample_pt_v2",
            "sample_id": identifier,
            "video_name": sequence_id,
            "clip_idx": clip_idx,
            "memory_storage": "trajectory_prefix_indices",
            "target_storage": "indices",
            "indexed_cache_root": str(cache_root.resolve()),
            "memory_table_cache_path": str((sequence_root / "memory_table.pt").resolve()),
            "context_memory_prefix_end": prefix_end,
            "memory_real_count": prefix_end,
            "default_memory_bins": list(DEFAULT_MEMORY_BINS),
            "anchor_c2w": torch.tensor(arrays["c2ws"][anchor_frame], dtype=torch.float32),
            "target_frame_indices": target_frames,
            "target_latent_frame_indices": target_frames,
            "target_keypoint_latent_frame_indices": target_frames,
            "target_pose": relative_pose12(target_c2ws[0], target_c2ws),
            "prompt_emb_cache_path": str(prompt_path),
            "resolution": metadata["output_resolution"],
            "wmdata_root": metadata["wmdata_root"],
            "trajectory_id": metadata["trajectory_id"],
            "rgb_stream_id": metadata["rgb_stream_id"],
        }
        relative_path = Path("samples") / f"{sequence_id}.pt"
        samples.append(sample)
        entries.append({
            "sample_id": identifier,
            "video_name": sequence_id,
            "clip_idx": clip_idx,
            "memory_real_count": prefix_end,
            "resolution": metadata["output_resolution"],
            "path": relative_path.as_posix(),
            "sample_index": clip_idx,
            "logical_path": (Path("samples") / sequence_id / f"{identifier}.pt").as_posix(),
        })
    atomic_torch_save(samples, variant_root / relative_path)
    return entries


def prefetch_map(function, source, depth):
    source = iter(source)
    if depth == 0:
        yield from map(function, source)
        return

    def produce():
        item = next(source, None)
        return None if item is None else function(item)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = deque(executor.submit(produce) for _ in range(depth))
        while pending:
            result = pending.popleft().result()
            if result is None:
                break
            pending.append(executor.submit(produce))
            yield result


def prepared_frames(metadata, arrays, usable_frames, prefetch, pack_clips=False):
    reader = SequentialVideoReader(metadata["video_path"],
        metadata["video_filter"] if "video_filter" in metadata else None,
        metadata["video_stream_index"])
    clip_rgb, clip_keypoints = [], []

    def prepare(model_frame):
        started = time.perf_counter()
        source_frame = int(arrays["source_frame_indices"][model_frame])
        source_image = Image.fromarray(reader.get(source_frame)).convert("RGB")
        keypoint_image = render_keypoints(
            source_image.size, arrays["hand_landmarks_ref"][model_frame],
            arrays["hand_valid"][model_frame], arrays["c2ws"][model_frame],
            arrays["calibration_values"][model_frame], bool(arrays["calibration_valid"][model_frame]),
            metadata["calibration_schema"],
        )
        rgb = image_tensor(apply_letterbox(source_image, metadata["spatial_transform"]))
        keypoint = image_tensor(apply_letterbox(keypoint_image, metadata["spatial_transform"]))
        return model_frame, rgb, keypoint, time.perf_counter() - started

    def pack(frame):
        nonlocal clip_rgb, clip_keypoints
        _, rgb, keypoint, _ = frame
        clip_rgb.append(rgb)
        clip_keypoints.append(keypoint)
        video, keypoint_video, seconds = None, None, 0.
        if len(clip_rgb) == FRAMES_PER_CLIP:
            started = time.perf_counter()
            video = torch.stack(clip_rgb, dim=1)
            keypoint_video = torch.stack(clip_keypoints, dim=1)
            seconds = time.perf_counter() - started
            clip_rgb, clip_keypoints = [clip_rgb[-1]], [clip_keypoints[-1]]
        return (*frame, video, keypoint_video, seconds)

    frames = prefetch_map(prepare, range(usable_frames), prefetch)
    try:
        if pack_clips:
            # Keep clip stacking separate from the sequential decode/render worker.
            yield from prefetch_map(pack, frames, prefetch)
        else:
            for frame in frames:
                yield (*frame, None, None, 0.)
    finally:
        frames.close()
        reader.close()


def encode_plan(
    args: argparse.Namespace,
    plan_path: Path,
    pipe,
    prompt_path: Path,
    model_load_seconds: float,
) -> dict:
    started_at = time.perf_counter()
    metadata = json.loads(plan_path.read_text(encoding="utf-8"))
    # Cached latents depend on sequence resolution and letterboxing.
    args.blank_target_latent = None
    if metadata["format"] != "evophys_wmdata_training_sequence_plan_v2":
        raise ValueError(f"Unsupported plan format: {metadata['format']}")
    # NPZ members are loaded again on each keyed access; mmap_mode does not
    # map the arrays inside the archive. Keep each timeline array once.
    with np.load(metadata["timeline_path"]) as archive:
        arrays = {name: archive[name] for name in archive.files}
    calibration = arrays["calibration_values"]
    if (metadata["calibration_schema"] is None or not arrays["calibration_valid"].all()
            or not np.isfinite(calibration).all() or not (calibration[:, :2] > 0).all()):
        raise ValueError(f"{plan_path} requires valid camera calibration for hand rendering")
    output_width, output_height = metadata["output_resolution"]
    variant_root = args.output_root / f"{output_width}x{output_height}"
    sequence_id = metadata["sequence_id"]
    sequence_root = variant_root / "cache" / "trajectories" / sequence_id
    writers = {
        kind: LatentShardWriter(sequence_root, kind, args.shard_size)
        for kind in ("rgb", "keypoint", "target_rgb", "target_keypoint")
    }
    usable_frames = int(metadata["model_frame_count"])
    memory_frames = set(memory_frame_indices(usable_frames).tolist())
    memory_indices = []
    memory_rgb = []
    memory_keypoints = []
    target_clip_indices = []
    target_rgb = []
    target_keypoints = []
    clip_rgb = []
    clip_keypoints = []
    timing = {
        "model_frame_count": usable_frames,
        "model_load_seconds": model_load_seconds,
        "decode_render_resize_seconds": 0.0,
        "clip_pack_seconds": 0.0,
        "memory_vae_seconds": 0.0,
        "target_vae_seconds": 0.0,
        "latent_index_seconds": 0.0,
        "memory_vae_calls": 0,
        "target_vae_calls": 0,
        "memory_vae_call_seconds": [],
        "target_vae_call_seconds": [],
    }

    frames = prepared_frames(metadata, arrays, usable_frames, args.frame_prefetch, args.prefetch_clips)
    try:
        for model_frame, rgb_tensor, keypoint_tensor, cpu_seconds, video, keypoint_video, pack_seconds in tqdm(frames, total=usable_frames, desc=f"encode {sequence_id}"):
            timing["decode_render_resize_seconds"] += cpu_seconds
            timing["clip_pack_seconds"] += pack_seconds
            if model_frame in memory_frames:
                memory_indices.append(model_frame)
                memory_rgb.append(rgb_tensor.unsqueeze(1))
                memory_keypoints.append(keypoint_tensor.unsqueeze(1))
                if len(memory_indices) == args.memory_batch_size:
                    vae_seconds, index_seconds = flush_memory_batch(
                        pipe, memory_indices, memory_rgb, memory_keypoints, writers, args
                    )
                    timing["memory_vae_seconds"] += vae_seconds
                    timing["memory_vae_call_seconds"].append(vae_seconds)
                    timing["latent_index_seconds"] += index_seconds
                    timing["memory_vae_calls"] += 1

            if not args.prefetch_clips:
                clip_rgb.append(rgb_tensor)
                clip_keypoints.append(keypoint_tensor)
                if len(clip_rgb) == FRAMES_PER_CLIP:
                    started = time.perf_counter()
                    video = torch.stack(clip_rgb, dim=1)
                    keypoint_video = torch.stack(clip_keypoints, dim=1)
                    timing["clip_pack_seconds"] += time.perf_counter() - started
                    clip_rgb, clip_keypoints = [clip_rgb[-1]], [clip_keypoints[-1]]
            if video is not None:
                clip_idx = (model_frame - (FRAMES_PER_CLIP - 1)) // SECTION_STEP
                target_clip_indices.append(clip_idx)
                target_rgb.append(video)
                target_keypoints.append(keypoint_video)
                if len(target_clip_indices) == args.target_batch_size:
                    vae_seconds, index_seconds = flush_target_batch(
                        pipe, target_clip_indices, target_rgb, target_keypoints, writers, args
                    )
                    timing["target_vae_seconds"] += vae_seconds
                    timing["target_vae_call_seconds"].append(vae_seconds)
                    timing["latent_index_seconds"] += index_seconds
                    timing["target_vae_calls"] += 1
    finally:
        frames.close()

    if memory_indices:
        vae_seconds, index_seconds = flush_memory_batch(
            pipe, memory_indices, memory_rgb, memory_keypoints, writers, args
        )
        timing["memory_vae_seconds"] += vae_seconds
        timing["memory_vae_call_seconds"].append(vae_seconds)
        timing["latent_index_seconds"] += index_seconds
        timing["memory_vae_calls"] += 1
    if target_clip_indices:
        vae_seconds, index_seconds = flush_target_batch(
            pipe, target_clip_indices, target_rgb, target_keypoints, writers, args
        )
        timing["target_vae_seconds"] += vae_seconds
        timing["target_vae_call_seconds"].append(vae_seconds)
        timing["latent_index_seconds"] += index_seconds
        timing["target_vae_calls"] += 1
    finalize_started_at = time.perf_counter()
    shard_manifest = {kind: writer.finish() for kind, writer in writers.items()}
    memory_indices_array = memory_frame_indices(usable_frames)
    atomic_torch_save(
        {
            "format": "evophys_trajectory_memory_table_v2",
            "frame_indices": torch.from_numpy(memory_indices_array.copy()),
            "timestamps_ns": torch.from_numpy(arrays["model_timestamps_ns"][memory_indices_array].copy()),
            "source_timestamps_ns": torch.from_numpy(arrays["source_timestamps_ns"][memory_indices_array].copy()),
            "c2ws": torch.from_numpy(arrays["c2ws"][memory_indices_array].copy()),
        },
        sequence_root / "memory_table.pt",
    )
    manifest = {
        "format": "evophys_indexed_latent_cache_v2",
        "video_name": sequence_id,
        "model_fps": MODEL_FPS,
        "memory_fps": MEMORY_FPS,
        "model_frame_count": usable_frames,
        "memory_frame_count": len(memory_indices_array),
        "complete_history_retained": True,
        "resolution": metadata["output_resolution"],
        "spatial_transform": metadata["spatial_transform"],
        "memory_table": "memory_table.pt",
        "prompt_emb_path": str(prompt_path),
        "kinds": shard_manifest,
    }
    atomic_json_dump(manifest, sequence_root / "manifest.json")
    entries = build_samples(metadata, arrays, variant_root, sequence_root, prompt_path)
    timing["finalize_seconds"] = time.perf_counter() - finalize_started_at
    timing["processing_seconds_excluding_model_load"] = time.perf_counter() - started_at
    timing["total_seconds"] = (
        timing["model_load_seconds"] + timing["processing_seconds_excluding_model_load"]
    )
    timing["model_frames_per_second_excluding_model_load"] = (
        usable_frames / timing["processing_seconds_excluding_model_load"]
    )
    atomic_json_dump(
        {
            "format": "evophys_training_sequence_fragment_v2",
            "sequence_id": sequence_id,
            "trajectory_id": metadata["trajectory_id"],
            "rgb_stream_id": metadata["rgb_stream_id"],
            "sample_count": len(entries),
            "model_frame_count": usable_frames,
            "memory_frame_count": len(memory_indices_array),
            "complete_history_retained": True,
            "resolution": metadata["output_resolution"],
            "elapsed_seconds": timing["total_seconds"],
            "timing": timing,
            "samples": entries,
        },
        variant_root / "fragments" / f"{sequence_id}.json",
    )
    print(json.dumps(timing, indent=2))
    print(f"Encoded {sequence_id}: samples={len(entries)} resolution={output_width}x{output_height}")
    return timing


def main() -> None:
    args = parse_args()
    process_started_at = time.perf_counter()
    prompt_path = prepare_prompt_cache(args)
    model_load_started_at = time.perf_counter()
    pipe = build_memory_pipeline(
        model_dir=args.model_dir,
        include_dit=False,
        include_text_encoder=False,
        include_vae=True,
        device=args.device,
    )
    if args.vae_channels_last:
        for module in pipe.vae.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.to(memory_format=torch.channels_last_3d)
            elif isinstance(module, torch.nn.Conv2d):
                module.to(memory_format=torch.channels_last)
    model_load_seconds = time.perf_counter() - model_load_started_at
    timings = []
    for plan_index, plan_path in enumerate(args.plan):
        timings.append(encode_plan(
            args,
            plan_path,
            pipe,
            prompt_path,
            model_load_seconds if plan_index == 0 else 0.0,
        ))
    process_seconds = time.perf_counter() - process_started_at
    model_frame_count = sum(timing["model_frame_count"] for timing in timings)
    print(json.dumps({
        "process_plan_count": len(args.plan),
        "process_model_frame_count": model_frame_count,
        "process_seconds": process_seconds,
        "process_model_frames_per_second": model_frame_count / process_seconds,
        "model_load_seconds": model_load_seconds,
        "sequence_processing_seconds": sum(
            timing["processing_seconds_excluding_model_load"] for timing in timings
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
