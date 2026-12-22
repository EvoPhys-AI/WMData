"""Adjacent-image stillness evidence before duration gating."""
import cv2
import numpy as np


def thumbnail(rgb, config):
    scale = min(1.0, config['analysis_max_side']/max(rgb.shape[:2]))
    return cv2.resize(rgb, (max(3, round(rgb.shape[1]*scale)), max(3, round(rgb.shape[0]*scale))), interpolation=cv2.INTER_AREA)


def edge(before, after, config):
    diff = np.abs(after.astype(np.float32)-before.astype(np.float32))
    blocks = [block for row in np.array_split(diff, min(8, diff.shape[0]), axis=0)
              for block in np.array_split(row, min(8, diff.shape[1]), axis=1)]
    mad = float(diff.mean())
    local = max(float(block.mean()) for block in blocks)
    return mad <= config['image_mad_max'] and local <= config['image_block_mad_max'], {'image_mad_before': mad, 'max_block_mad_before': local}
