"""Diagnostic image decisions must reproduce the actual encoded-video path."""
from pathlib import Path

import av
import numpy as np
import pytest

from . import support as run
from wmdata_checks.vision.pixels import cpu_frames
from wmdata_checks.vision._shared.parameters import parameters


@pytest.mark.parametrize("width,height", [(160, 120), (640, 480), (1920, 1080)])
def test_single_image_matches_detect_after_video_encoding(tmp_path: Path, width: int, height: int):
    # Two-pixel scanlines expose the former nearest-sampling / filtered-resize mismatch.
    scan = np.repeat((255 * ((np.arange(height) // 2) % 2)).astype(np.uint8)[:, None, None], width, axis=1)
    scan = np.repeat(scan, 3, axis=2)
    images = [np.zeros((height, width, 3), np.uint8),
              np.full((height, width, 3), 255, np.uint8), scan,
              np.full((height, width, 3), 128, np.uint8)]
    video = tmp_path / "controls.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream(
            "libx264", rate=4, options={"crf": "18", "preset": "veryfast", "g": "1"}
        )
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        for index, rgb in enumerate(images):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(video)) as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) == 4
    pts = [int(frame.pts) for frame in decoded]
    timestamps = [round(frame.pts * frame.time_base * 1_000_000_000) for frame in decoded]
    assert timestamps == [0, 250_000_000, 500_000_000, 750_000_000]
    class Reader:
        def iter_video_frames(self,sid):
            with av.open(str(video)) as container:
                yield from enumerate(container.decode(video=0))
    rows=list(cpu_frames(Reader(),'rgb-control',parameters({}),{'rgb_near_black','rgb_near_white','rgb_stripe'}))
    assert len(rows)==4
    assert rows[0][1]['near_black_exception']=='true'
    assert rows[1][1]['near_white_exception']=='true'
    for index, frame in enumerate(decoded):
        rgb = frame.to_ndarray(format="rgb24")
        assert rgb.dtype == np.uint8 and rgb.shape == (height, width, 3)
        actual = dict(rows[index][1]); actual["color_stripe_exception"]=actual.pop("color_stripe_candidate")
        flags=run.image_checks(frame,parameters({}))[0]; expected={key:flags[key] for key in actual if key!="color_stripe_exception"}; expected["color_stripe_exception"]=flags["color_stripe_candidate"]; assert expected==actual
        # Array conversion intentionally drops YUV metadata; compare decoded AV frames here.
