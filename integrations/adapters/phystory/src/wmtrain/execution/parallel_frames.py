"""Keep decoding ordered while parallelizing independent per-frame image transforms."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time


def ordered_map(function, source, workers, pending_limit):
    source = iter(source)
    with ThreadPoolExecutor(workers) as pool:
        pending = deque()
        for _ in range(pending_limit):
            item = next(source, None)
            if item is None:
                break
            pending.append(pool.submit(function, item))
        while pending:
            result = pending.popleft().result()
            item = next(source, None)
            if item is not None:
                pending.append(pool.submit(function, item))
            yield result


class ParallelFrames:
    def __init__(self, module, workers):
        self.module, self.workers = module, workers

    def frames(self, metadata, arrays, usable_frames, prefetch, pack_clips=False):
        import torch
        from PIL import Image
        module = self.module
        reader = module.SequentialVideoReader(metadata["video_path"], metadata["video_filter"], metadata["video_stream_index"])

        def decode(frame):
            started = time.perf_counter()
            pixels = reader.get(int(arrays["source_frame_indices"][frame]))
            return frame, pixels, time.perf_counter() - started

        def transform(item):
            frame, pixels, decode_seconds = item
            started = time.perf_counter()
            image = Image.fromarray(pixels).convert("RGB")
            keypoints = module.render_keypoints(image.size, arrays["hand_landmarks_ref"][frame],
                arrays["hand_valid"][frame], arrays["c2ws"][frame], arrays["calibration_values"][frame],
                bool(arrays["calibration_valid"][frame]), metadata["calibration_schema"])
            rgb = module.image_tensor(module.apply_letterbox(image, metadata["spatial_transform"]))
            hand = module.image_tensor(module.apply_letterbox(keypoints, metadata["spatial_transform"]))
            return frame, rgb, hand, decode_seconds + time.perf_counter() - started

        clip_rgb, clip_hand = [], []
        def pack(frame):
            nonlocal clip_rgb, clip_hand
            clip_rgb.append(frame[1])
            clip_hand.append(frame[2])
            video = hand_video = None
            seconds = 0.
            if len(clip_rgb) == module.FRAMES_PER_CLIP:
                started = time.perf_counter()
                video, hand_video = torch.stack(clip_rgb, dim=1), torch.stack(clip_hand, dim=1)
                seconds = time.perf_counter() - started
                clip_rgb, clip_hand = [clip_rgb[-1]], [clip_hand[-1]]
            return (*frame, video, hand_video, seconds)

        decoded = module.prefetch_map(decode, range(usable_frames), prefetch)
        frames = ordered_map(transform, decoded, self.workers, self.workers * 2)
        try:
            if pack_clips:
                yield from module.prefetch_map(pack, frames, prefetch)
            else:
                for frame in frames:
                    yield (*frame, None, None, 0.)
        finally:
            frames.close()
            decoded.close()
            reader.close()

    def __enter__(self):
        self.original = self.module.prepared_frames
        self.module.prepared_frames = self.frames
        return self

    def __exit__(self, *error):
        self.module.prepared_frames = self.original
        return False
