"""PhyStory indexed-data helpers retained without the legacy training Dataset entry point."""
import math

from typing import Iterable, Sequence

import numpy as np

import torch

TARGET_LENGTH = 9

ANCHOR_LENGTH = 1

PREDICT_LATENT_LENGTH = TARGET_LENGTH - ANCHOR_LENGTH

FRAMES_PER_CLIP = 33

SECTION_STEP = FRAMES_PER_CLIP - 1

SHORT_CONTEXT_STRIDE = 4

NEG_INF_FRAME = float("-inf")

IDENTITY_RELATIVE_POSE = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
]

def is_padding_frame(frame_idx) -> bool:
    if frame_idx is None:
        return True
    return isinstance(frame_idx, float) and math.isinf(frame_idx) and frame_idx < 0

def clip_start_frame(clip_idx: int) -> int:
    return clip_idx * SECTION_STEP

def anchor_layout_for_clip(clip_idx: int) -> tuple[int, list[int]]:
    start = clip_start_frame(clip_idx)
    if clip_idx == 0:
        return start, [start]
    return start - 3, list(range(start - 3, start + 1))

def target_frame_indices_for_clip(clip_idx: int) -> list[int]:
    start = clip_start_frame(clip_idx)
    anchor_pose_frame, _ = anchor_layout_for_clip(clip_idx)
    predict_frames = [start + 1 + SHORT_CONTEXT_STRIDE * idx for idx in range(PREDICT_LATENT_LENGTH)]
    return [anchor_pose_frame] + predict_frames

def identity_pose_tensor(length: int, dtype=torch.float32, device=None) -> torch.Tensor:
    row = torch.tensor(IDENTITY_RELATIVE_POSE, dtype=dtype, device=device)
    return row.unsqueeze(0).repeat(length, 1)
