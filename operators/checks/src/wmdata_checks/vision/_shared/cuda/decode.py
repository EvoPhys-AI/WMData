from collections import defaultdict
import time
import av
import cupy as cp
import numpy as np
import PyNvVideoCodec as nvc
from wmdata_qc_review.common import safe_package_path
from .batch_graph import BatchImageGraph

class CudaFrames:

    def __init__(self, image_backend='graph_batch', frame_batch_size=8):
        if cp.cuda.runtime.getDevice() != 0:
            raise ValueError('Vision v1 GPU requires logical cuda:0; select one GPU with CUDA_VISIBLE_DEVICES')
        if image_backend not in ('eager', 'graph', 'graph_batch'):
            raise ValueError('image_backend must be eager, graph or graph_batch')
        if frame_batch_size not in (1, 2, 4, 8):
            raise ValueError('frame_batch_size must be 1, 2, 4 or 8')
        self.decoder = None
        self.timings = defaultdict(float)
        self.frames = 0
        self.image_backend = image_backend
        self.engine = None
        self.graphs = {}
        self.frame_batch_size = frame_batch_size

    def video_batches(self, reader, stream_id):
        by_file = {}
        for extent in reader.video_extents(stream_id):
            by_file.setdefault(str(extent['file_id']), []).append(extent)
        files = sorted(by_file.items(), key=lambda item: min((e['logical_sample_start'] for e in item[1])))
        expected = 0
        for _, extents in files:
            for extent in sorted(extents, key=lambda value: value['logical_sample_start']):
                if extent['logical_sample_start'] != expected:
                    raise ValueError('GPU decode requires video file groups to preserve logical frame order')
                expected += extent['logical_sample_count']
        for file_id, extents in files:
            file_row = reader.files_by_id[file_id]
            path = safe_package_path(reader.root, file_row['relative_path'])
            reader.files_read.add(file_row['relative_path'])
            logical_by_pts = {}
            for extent in sorted(extents, key=lambda value: value['logical_sample_start']):
                assert len(extent['video_frame_pts']) == extent['logical_sample_count']
                for offset, pts in enumerate(extent['video_frame_pts']):
                    assert pts not in logical_by_pts
                    logical_by_pts[pts] = extent['logical_sample_start'] + offset
            with av.open(str(path)) as header:
                if len(header.streams.video) != 1:
                    raise ValueError('GPU decode requires exactly one video stream per file')
                context = header.streams.video[0].codec_context
                width, height = (context.width, context.height)
                if context.format.name != 'yuv420p':
                    raise ValueError('GPU decode requires 8-bit yuv420p video')
                if width % 2 or height % 2 or min(width, height) < 8:
                    raise ValueError('GPU decode requires even width and height, each at least 8 pixels')
                if context.colorspace not in (2, 5, 6) or context.color_range not in (0, 1):
                    raise ValueError('GPU decode requires BT.601 or unspecified colorspace with limited or unspecified range')
            started = time.monotonic()
            if self.decoder is None:
                self.decoder = nvc.SimpleDecoder(str(path), use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
            else:
                self.decoder.reconfigure_decoder(str(path))
            self.timings['decoder_open'] += time.monotonic() - started
            frame_count = self.decoder.get_stream_metadata().num_frames
            for start in range(0, frame_count, 8):
                started = time.monotonic()
                count = min(8, frame_count - start)
                batch = self.decoder.get_batch_frames(count)
                self.timings['decode'] += time.monotonic() - started
                assert len(batch) == count
                selected = [(logical_by_pts[frame.getPTS()], cp.from_dlpack(frame), width, height) for frame in batch if frame.getPTS() in logical_by_pts]
                for offset in range(0, len(selected), self.frame_batch_size):
                    yield selected[offset:offset + self.frame_batch_size]

    def image_frames(self, reader, stream_id):
        if self.image_backend == 'graph_batch':
            previous_graph = None
            for batch in self.video_batches(reader, stream_id):
                started = time.monotonic()
                width, height = batch[0][2:]
                shape = (width, height)
                if shape not in self.graphs:
                    self.graphs[shape] = BatchImageGraph(self.engine, batch[0][1], width, height, self.frame_batch_size)
                graph = self.graphs[shape]
                previous = previous_graph.previous if previous_graph is not None and previous_graph is not graph and (previous_graph.previous.shape == graph.previous.shape) else None
                values = graph([frame[1] for frame in batch], previous)
                previous_graph = graph
                self.timings['image_checks'] += time.monotonic() - started
                for frame, (flags, metrics, thumbnail_shape, scores) in zip(batch, values):
                    yield (frame[0], flags, metrics, None, thumbnail_shape, scores)
            return
