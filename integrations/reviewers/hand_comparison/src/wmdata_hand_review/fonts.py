"""Bundled Chinese typography shared by plots and video overlays."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wmdata_review_assets import FONT_PATH


def configure_matplotlib_font() -> str:
    """Register the bundled font and return its Matplotlib family name."""

    from matplotlib import font_manager

    path = FONT_PATH.resolve(strict=True)
    font_manager.fontManager.addfont(str(path))
    return font_manager.FontProperties(fname=str(path)).get_name()


@lru_cache(maxsize=32)
def font_for(size: int) -> ImageFont.FreeTypeFont:
    """Return a cached Pillow font at the requested pixel size."""

    return ImageFont.truetype(str(FONT_PATH.resolve(strict=True)), size=max(8, size))


@lru_cache(maxsize=4096)
def text_mask(text: str, size: int) -> np.ndarray:
    """Rasterize text once so repeated overlay labels remain inexpensive."""

    font = font_for(size)
    left, top, right, bottom = font.getbbox(text)
    width, height = max(1, right - left), max(1, bottom - top)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
    return np.asarray(mask)


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    *,
    size: int,
) -> None:
    """Blend UTF-8 text into a BGR image using the bundled font."""

    if not text:
        return
    mask = text_mask(text, size)
    x, y = origin
    x0, y0 = max(0, x), max(0, y)
    x1 = min(image.shape[1], x + mask.shape[1])
    y1 = min(image.shape[0], y + mask.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    alpha = (
        mask[y0 - y : y1 - y, x0 - x : x1 - x]
        .astype(np.float32)[:, :, None]
        / 255.0
    )
    region = image[y0:y1, x0:x1].astype(np.float32)
    foreground = np.asarray(color, dtype=np.float32)[None, None, :]
    image[y0:y1, x0:x1] = np.rint(
        region * (1.0 - alpha) + foreground * alpha
    ).astype(np.uint8)
