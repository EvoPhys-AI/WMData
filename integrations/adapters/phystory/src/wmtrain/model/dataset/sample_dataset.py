"""PhyStory indexed-data helpers retained without the legacy training Dataset entry point."""
import json
import math
import numbers
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch

from wmtrain.model.dataset.latent_storage import load_latent_shard

from wmtrain.model.utils.memory_context import (
    NEG_INF_FRAME,
    identity_pose_tensor,
    is_padding_frame,
)

def _remap_runtime_path(value):
    path = os.path.abspath(os.path.expanduser(str(value)))
    if 'WMTRAIN_PATH_REMAP_FROM' not in os.environ or 'WMTRAIN_PATH_REMAP_TO' not in os.environ:
        return path
    source_root = os.environ['WMTRAIN_PATH_REMAP_FROM'].strip()
    target_root = os.environ['WMTRAIN_PATH_REMAP_TO'].strip()
    if not source_root or not target_root:
        return path
    source_root = os.path.abspath(os.path.expanduser(source_root))
    target_root = os.path.abspath(os.path.expanduser(target_root))
    try:
        if os.path.commonpath((path, source_root)) != source_root:
            return path
    except ValueError:
        return path
    return os.path.join(target_root, os.path.relpath(path, source_root))

def context_valid_mask_from_frame_indices(frame_indices):
    return torch.tensor(
        [not is_padding_frame(frame_idx) for frame_idx in frame_indices],
        dtype=torch.bool,
    )

INDEXED_LATENT_CACHE_DEFAULT_MAX_VIDEOS = 2

INDEXED_LATENT_CACHE_DEFAULT_MAX_BYTES = 2 * 1024 ** 3

def _tensor_tree_nbytes(value, seen=None):
    seen = set() if seen is None else seen
    object_id = id(value)
    if object_id in seen:
        return 0
    seen.add(object_id)
    if torch.is_tensor(value):
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, dict):
        return sum(_tensor_tree_nbytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_tree_nbytes(item, seen) for item in value)
    return 0

def _frame_positions_nbytes(frame_to_pos):
    return frame_to_pos.__sizeof__() + sum(
        frame.__sizeof__() + position.__sizeof__()
        for frame, position in frame_to_pos.items()
    )

class _IndexedLatentCache:
    def __init__(self, cache_root: str, video_name: str):
        self.cache_root = Path(cache_root)
        self.video_name = video_name
        self.cache_key = (str(self.cache_root), self.video_name)
        self.video_root = self.cache_root / video_name
        self.shard_dir = self.cache_root / video_name / "shards"
        self._latents_by_kind: Dict[str, torch.Tensor] = {}
        self._positions_by_kind: Dict[str, Dict[int, int]] = {}
        self._manifest = None
        self._manifest_locations: Dict[str, Dict[int, tuple[str, int]]] = {}
        self._loaded_shards = OrderedDict()
        self._memory_table = None
        self._prompt_emb_by_path = {}
        self.resident_bytes = 0
        manifest_path = self.video_root / "manifest.json"
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as handle:
                self._manifest = json.load(handle)
            for kind, shards in self._manifest["kinds"].items():
                locations = {}
                for shard in shards:
                    for offset, frame_idx in enumerate(shard["frames"]):
                        locations[int(frame_idx)] = (shard["path"], offset)
                self._manifest_locations[kind] = locations

    def _load_manifest_shard(self, relative_path: str):
        shard_path = self.video_root / relative_path
        key = str(shard_path)
        shard = self._loaded_shards.get(key)
        if shard is None:
            shard = (load_latent_shard(shard_path) if shard_path.suffix == '.zst'
                else torch.load(shard_path, map_location="cpu", weights_only=False))
            self._loaded_shards[key] = shard
            self.resident_bytes += _tensor_tree_nbytes(shard)
            _indexed_cache_did_grow(self)
        else:
            self._loaded_shards.move_to_end(key)
        return shard

    def _select_from_manifest(self, kind: str, frame_indices, field_name: str, sample_path: str):
        if kind not in self._manifest_locations:
            raise FileNotFoundError(f"No {kind} shards declared in {self.video_root / 'manifest.json'}")
        locations = self._manifest_locations[kind]
        rows = []
        zero_row = None
        for frame_idx in frame_indices:
            if is_padding_frame(frame_idx):
                rows.append(None)
                continue
            frame_int = int(frame_idx)
            if frame_int not in locations:
                raise KeyError(
                    f"{sample_path} references missing {field_name} frame {frame_int} "
                    f"in {self.video_root / 'manifest.json'}"
                )
            relative_path, offset = locations[frame_int]
            shard = self._load_manifest_shard(relative_path)
            row = shard["latents"][offset]
            zero_row = torch.zeros_like(row) if zero_row is None else zero_row
            rows.append(row)
        if zero_row is None:
            first_shard = self._manifest["kinds"][kind][0]
            shard = self._load_manifest_shard(first_shard["path"])
            zero_row = torch.zeros_like(shard["latents"][0])
        selected = (torch.stack([zero_row if row is None else row for row in rows], dim=0)
                    if rows else zero_row.new_empty((0, *zero_row.shape)))
        if selected.dim() != 5 or selected.shape[2] != 1:
            raise ValueError(
                f"{kind} cache for {sample_path} has selected shape {tuple(selected.shape)}, "
                "expected (T,C,1,H,W)."
            )
        return selected.squeeze(2).permute(1, 0, 2, 3).contiguous()

    def _load_kind(self, kind: str):
        if kind in self._latents_by_kind:
            return
        shard_paths = sorted(self.shard_dir.glob(f"{kind}_shard*.pt"))
        if not shard_paths:
            raise FileNotFoundError(f"No {kind}_shard*.pt files found in {self.shard_dir}")

        latents = []
        frame_to_pos = {}
        next_pos = 1  # 0 is the synthetic padding row.
        zero_row = None
        for shard_path in shard_paths:
            shard = torch.load(shard_path, map_location="cpu", weights_only=False)
            shard_latents = shard["latents"]
            if zero_row is None:
                zero_row = torch.zeros_like(shard_latents[:1])
                latents.append(zero_row)
            frames = shard.get("frames")
            if frames is None or len(frames) != shard_latents.shape[0]:
                raise ValueError(
                    f"{shard_path} has {0 if frames is None else len(frames)} frames "
                    f"for {shard_latents.shape[0]} latent rows."
                )
            latents.append(shard_latents)
            for offset, frame_idx in enumerate(frames):
                frame_to_pos.setdefault(int(frame_idx), next_pos + offset)
            next_pos += shard_latents.shape[0]

        packed = torch.cat(latents, dim=0)
        self._latents_by_kind[kind] = packed
        self._positions_by_kind[kind] = frame_to_pos
        self.resident_bytes += _tensor_tree_nbytes(packed) + _frame_positions_nbytes(frame_to_pos)
        _indexed_cache_did_grow(self)

    def select(self, kind: str, frame_indices, field_name: str, sample_path: str):
        if self._manifest is not None:
            return self._select_from_manifest(kind, frame_indices, field_name, sample_path)
        self._load_kind(kind)
        packed = self._latents_by_kind[kind]
        frame_to_pos = self._positions_by_kind[kind]
        positions = []
        for frame_idx in frame_indices:
            if is_padding_frame(frame_idx):
                positions.append(0)
                continue
            frame_int = int(frame_idx)
            try:
                positions.append(frame_to_pos[frame_int])
            except KeyError as exc:
                raise KeyError(f"{sample_path} references missing {field_name} frame {frame_int} in {self.shard_dir}") from exc
        index = torch.tensor(positions, dtype=torch.long)
        selected = packed.index_select(0, index)
        if selected.dim() != 5 or selected.shape[2] != 1:
            raise ValueError(f"{kind} cache for {sample_path} has selected shape {tuple(selected.shape)}, expected (T,C,1,H,W).")
        return selected.squeeze(2).permute(1, 0, 2, 3).contiguous()

    def memory_table(self):
        if self._manifest is None:
            raise ValueError(f"{self.video_root} has no indexed-cache manifest")
        if self._memory_table is None:
            memory_path = self.video_root / self._manifest["memory_table"]
            self._memory_table = torch.load(memory_path, map_location="cpu", weights_only=False)
            self.resident_bytes += _tensor_tree_nbytes(self._memory_table)
            _indexed_cache_did_grow(self)
        return self._memory_table

    def prompt_emb(self, prompt_path=None):
        if prompt_path is None:
            prompt_path = self.cache_root / self.video_name / "prompt" / "prompt_emb.pt"
        prompt_path = str(_remap_runtime_path(prompt_path))
        if prompt_path not in self._prompt_emb_by_path:
            prompt_obj = torch.load(prompt_path, map_location="cpu", weights_only=False)
            prompt_emb = prompt_obj["prompt_emb"] if isinstance(prompt_obj, dict) and "prompt_emb" in prompt_obj else prompt_obj
            self._prompt_emb_by_path[prompt_path] = prompt_emb
            self.resident_bytes += _tensor_tree_nbytes(prompt_emb)
            _indexed_cache_did_grow(self)
        return self._prompt_emb_by_path[prompt_path]

_INDEXED_LATENT_CACHES = OrderedDict()

def _indexed_cache_limit(name: str, default: int):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return int(default)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value}")
    return value

def _indexed_cache_limits():
    return (
        _indexed_cache_limit(
            "WMTRAIN_INDEXED_LATENT_CACHE_MAX_VIDEOS",
            INDEXED_LATENT_CACHE_DEFAULT_MAX_VIDEOS,
        ),
        _indexed_cache_limit(
            "WMTRAIN_INDEXED_LATENT_CACHE_MAX_BYTES",
            INDEXED_LATENT_CACHE_DEFAULT_MAX_BYTES,
        ),
    )

def _enforce_indexed_cache_limits():
    max_videos, max_bytes = _indexed_cache_limits()
    while _INDEXED_LATENT_CACHES:
        total_bytes = sum(cache.resident_bytes for cache in _INDEXED_LATENT_CACHES.values())
        if len(_INDEXED_LATENT_CACHES) <= max_videos and total_bytes <= max_bytes:
            break
        _INDEXED_LATENT_CACHES.popitem(last=False)

def _indexed_cache_did_grow(cache):
    if _INDEXED_LATENT_CACHES.get(cache.cache_key) is not cache:
        return
    _INDEXED_LATENT_CACHES.move_to_end(cache.cache_key)
    _enforce_indexed_cache_limits()

def _infer_cache_root_from_sample(sample, sample_path: str):
    if "indexed_cache_root" in sample:
        return _remap_runtime_path(sample["indexed_cache_root"])
    prompt_cache_path = sample.get("prompt_emb_cache_path")
    if prompt_cache_path:
        path = Path(_remap_runtime_path(prompt_cache_path))
        if path.name == "prompt_emb.pt":
            return str(path.parents[2])
        if path.name == "prompt":
            return str(path.parents[1])
        if path.name == sample.get("video_name"):
            return str(path.parent)
    raise ValueError(f"{sample_path} stores latent indices but has no usable prompt_emb_cache_path.")

def _indexed_cache_for_sample(sample, sample_path: str):
    video_name = sample.get("video_name")
    if not video_name:
        raise ValueError(f"{sample_path} stores latent indices but is missing video_name.")
    cache_root = os.path.abspath(_infer_cache_root_from_sample(sample, sample_path))
    key = (cache_root, video_name)
    cache = _INDEXED_LATENT_CACHES.get(key)
    if cache is None:
        cache = _IndexedLatentCache(cache_root, video_name)
        _INDEXED_LATENT_CACHES[key] = cache
    else:
        _INDEXED_LATENT_CACHES.move_to_end(key)
    _enforce_indexed_cache_limits()
    return cache

def _normalized_memory_bins(memory_bins, sample, sample_path: str):
    if memory_bins is None:
        if "default_memory_bins" not in sample:
            raise ValueError(f"{sample_path} trajectory-prefix sample has no runtime memory bins.")
        memory_bins = sample["default_memory_bins"]
    bins = tuple(sorted({int(value) for value in memory_bins}))
    if not bins or bins[0] <= 0:
        raise ValueError(f"{sample_path} has invalid runtime memory bins: {memory_bins}")
    return bins

def _materialize_trajectory_prefix(sample, sample_path: str, memory_bins):
    cache = _indexed_cache_for_sample(sample, sample_path)
    table = cache.memory_table()
    frames = torch.as_tensor(table["frame_indices"], dtype=torch.int64)
    c2ws = torch.as_tensor(table["c2ws"], dtype=torch.float32)
    prefix_end = int(sample["context_memory_prefix_end"])
    if prefix_end < 0 or prefix_end > len(frames):
        raise ValueError(
            f"{sample_path} context_memory_prefix_end={prefix_end} for {len(frames)} memory rows."
        )
    bins = _normalized_memory_bins(memory_bins, sample, sample_path)
    selected_count = min(prefix_end, bins[-1])
    memory_bin = next(bucket for bucket in bins if selected_count <= bucket)
    start = prefix_end - selected_count
    selected_frames = frames[start:prefix_end].tolist()
    padding_count = memory_bin - selected_count
    context_frames = [NEG_INF_FRAME] * padding_count + selected_frames

    anchor_c2w = torch.as_tensor(sample["anchor_c2w"], dtype=torch.float32)
    selected_c2ws = c2ws[start:prefix_end]
    if selected_count:
        anchor_w2c = torch.linalg.inv(anchor_c2w)
        relative = torch.matmul(anchor_w2c.unsqueeze(0), selected_c2ws)
        selected_pose = relative[:, :3, :].reshape(selected_count, 12)
    else:
        selected_pose = torch.empty((0, 12), dtype=torch.float32)
    padding_pose = identity_pose_tensor(padding_count)

    sample["context_latent_frame_indices"] = context_frames
    sample["context_keypoint_latent_frame_indices"] = context_frames
    sample["context_frame_indices"] = context_frames
    sample["context_pose"] = torch.cat((padding_pose, selected_pose), dim=0)
    sample["context_valid_mask"] = context_valid_mask_from_frame_indices(context_frames)
    sample["memory_bin"] = memory_bin
    sample["memory_selected_count"] = selected_count
    sample["memory_real_count"] = prefix_end
    return sample

def _materialize_indexed_latents(sample, sample_path: str, memory_bins=None):
    if sample.get("memory_storage") == "trajectory_prefix_indices":
        sample = _materialize_trajectory_prefix(sample, sample_path, memory_bins)
    if sample.get("memory_storage") != "indices" and "context_latent_frame_indices" not in sample:
        return sample
    cache = _indexed_cache_for_sample(sample, sample_path)
    sample["context_latents"] = cache.select("rgb", sample["context_latent_frame_indices"], "context_latent_frame_indices", sample_path)
    sample["context_keypoint_latents"] = cache.select(
        "keypoint",
        sample["context_keypoint_latent_frame_indices"],
        "context_keypoint_latent_frame_indices",
        sample_path,
    )
    sample["target_latents"] = cache.select("target_rgb", sample["target_latent_frame_indices"], "target_latent_frame_indices", sample_path)
    sample["target_keypoint_latents"] = cache.select(
        "target_keypoint",
        sample["target_keypoint_latent_frame_indices"],
        "target_keypoint_latent_frame_indices",
        sample_path,
    )
    if "prompt_emb" not in sample:
        prompt_path = sample["prompt_emb_cache_path"] if "prompt_emb_cache_path" in sample else None
        sample["prompt_emb"] = cache.prompt_emb(prompt_path)
    if "context_frame_indices" not in sample:
        sample["context_frame_indices"] = list(sample["context_latent_frame_indices"])
    if "target_frame_indices" not in sample:
        sample["target_frame_indices"] = list(sample["target_latent_frame_indices"])
    return sample

def _normalized_frame_indices(value, field_name: str, sample_path: str, *, allow_padding: bool):
    label = f"{sample_path} {field_name}"
    if isinstance(value, torch.Tensor):
        if value.ndim != 1:
            raise ValueError(f"{label} must be one-dimensional, got shape {tuple(value.shape)}.")
        values = value.detach().cpu().tolist()
    elif isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(f"{label} must be one-dimensional, got shape {tuple(value.shape)}.")
        values = value.tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ValueError(f"{label} must be a one-dimensional tensor or sequence.")

    normalized = []
    for index, frame_idx in enumerate(values):
        item_label = f"{label}[{index}]"
        is_negative_infinity = (
            isinstance(frame_idx, numbers.Real)
            and not isinstance(frame_idx, (bool, np.bool_))
            and math.isinf(float(frame_idx))
            and float(frame_idx) < 0
        )
        if frame_idx is None or is_padding_frame(frame_idx) or is_negative_infinity:
            if not allow_padding:
                raise ValueError(f"{item_label} must be a finite non-negative integer.")
            normalized.append(NEG_INF_FRAME)
            continue
        if isinstance(frame_idx, (bool, np.bool_)) or not isinstance(frame_idx, numbers.Real):
            raise ValueError(f"{item_label} must be an integer frame index or -inf padding.")
        numeric = float(frame_idx)
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"{item_label} must be an integer frame index or -inf padding.")
        integer = int(numeric)
        if integer < 0 and not (allow_padding and is_static_memory_frame(integer)):
            raise ValueError(f"{item_label} must be non-negative or the static-memory sentinel.")
        normalized.append(integer)
    return normalized

def _normalized_context_valid_mask(value, sample_path: str, expected_slots: int):
    label = f"{sample_path} context_valid_mask"
    if isinstance(value, torch.Tensor):
        if value.ndim != 1:
            raise ValueError(f"{label} must be one-dimensional, got shape {tuple(value.shape)}.")
        values = value.detach().cpu().tolist()
    elif isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(f"{label} must be one-dimensional, got shape {tuple(value.shape)}.")
        values = value.tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ValueError(f"{label} must be a one-dimensional tensor or sequence.")
    if len(values) != expected_slots:
        raise ValueError(
            f"{label} has {len(values)} slots, expected {expected_slots}."
        )

    parsed = []
    for index, raw_value in enumerate(values):
        if isinstance(raw_value, (bool, np.bool_)):
            parsed.append(bool(raw_value))
            continue
        if (
            isinstance(raw_value, numbers.Real)
            and math.isfinite(float(raw_value))
            and float(raw_value) in (0.0, 1.0)
        ):
            parsed.append(bool(raw_value))
            continue
        raise ValueError(
            f"{label}[{index}] must be bool/0/1, got {raw_value!r}."
        )
    return torch.tensor(parsed, dtype=torch.bool)

def _validate_context_temporal_layout(
    sample,
    context_frame_indices,
    target_frame_indices,
    sample_path: str,
):
    derived_mask = context_valid_mask_from_frame_indices(context_frame_indices)
    raw_mask = sample.get("context_valid_mask")
    if raw_mask is None:
        context_valid_mask = derived_mask
    else:
        context_valid_mask = _normalized_context_valid_mask(
            raw_mask,
            sample_path,
            len(context_frame_indices),
        )
    invalid_valid_slots = [
        index
        for index, (frame_idx, is_valid) in enumerate(
            zip(context_frame_indices, context_valid_mask.tolist())
        )
        if is_valid and is_padding_frame(frame_idx)
    ]
    if invalid_valid_slots:
        raise ValueError(
            f"{sample_path} context_valid_mask marks padding frame indices as valid: "
            f"slots={invalid_valid_slots[:20]}."
        )

    valid_context_frames = [
        int(frame_idx)
        for frame_idx, is_valid in zip(
            context_frame_indices,
            context_valid_mask.tolist(),
        )
        if is_valid
    ]
    if any(
        current <= previous
        for previous, current in zip(valid_context_frames, valid_context_frames[1:])
    ):
        raise ValueError(
            f"{sample_path} valid context_frame_indices must be strictly increasing and unique."
        )
    if any(
        current <= previous
        for previous, current in zip(target_frame_indices, target_frame_indices[1:])
    ):
        raise ValueError(
            f"{sample_path} target_frame_indices must be strictly increasing and unique."
        )
    anchor_frame = target_frame_indices[0]
    if any(frame_idx >= anchor_frame for frame_idx in valid_context_frames):
        raise ValueError(
            f"{sample_path} valid context_frame_indices must be strictly before "
            f"target_frame_indices[0]={anchor_frame}."
        )

    sample["context_valid_mask"] = context_valid_mask

def validate_chronological_frame_indices(
    sample,
    sample_path: str,
    *,
    expected_slots: Optional[int] = None,
    enforce_temporal_layout: bool = False,
):
    context_value = sample.get("context_frame_indices")
    if context_value is None:
        raise ValueError(f"{sample_path} is missing context_frame_indices.")
    target_value = sample.get("target_frame_indices")
    if target_value is None:
        raise ValueError(f"{sample_path} is missing target_frame_indices.")

    context_frame_indices = _normalized_frame_indices(
        context_value,
        "context_frame_indices",
        sample_path,
        allow_padding=True,
    )
    target_frame_indices = _normalized_frame_indices(
        target_value,
        "target_frame_indices",
        sample_path,
        allow_padding=False,
    )
    if not target_frame_indices:
        raise ValueError(f"{sample_path} target_frame_indices must not be empty.")
    if expected_slots is not None and len(context_frame_indices) != int(expected_slots):
        raise ValueError(
            f"{sample_path} has {len(context_frame_indices)} context_frame_indices for "
            f"{int(expected_slots)} context slots."
        )
    if enforce_temporal_layout:
        _validate_context_temporal_layout(
            sample,
            context_frame_indices,
            target_frame_indices,
            sample_path,
        )

    sample["context_frame_indices"] = context_frame_indices
    sample["target_frame_indices"] = target_frame_indices
    sample.pop("context_time_offsets", None)
    return sample
