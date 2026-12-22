"""Serial image replays with temporal state and one scalar transfer per batch."""

import cupy as cp
import numpy as np

from .arithmetic import double
from .graph import ImageGraph
from ...image_static.cuda import split_areas


class BatchImageGraph(ImageGraph):
    def __init__(self, engine, nv12, width, height, batch_size):
        self.width = width
        self.height = height
        self.batch_size = batch_size
        self.audit_frames = 0
        super().__init__(engine, nv12, width, height)
        self.batch_values = cp.empty((batch_size, len(self.scalar_inputs)), dtype=cp.float64)

    def _device_values(self, width, height, initialize=False):
        self.native_rgb = self.engine.kernels.nv12_rgb(self.input, width, height)
        self.screen_rgb = self.engine.kernels.nv12_screen(self.input, width, height)
        base = self.engine.screen_values(self.screen_rgb)
        native, self.thumbnail = self.engine.native_values(self.native_rgb)
        if initialize:
            self.previous = cp.zeros_like(self.thumbnail)
        if 'image_edges' in self.engine.selected:
            counts = self.engine.kernels.temporal_counts(self.thumbnail, self.previous)
            areas = split_areas(self.thumbnail.shape[1], self.thumbnail.shape[0], 8)
            temporal = (counts.sum().astype(cp.float32) / np.float32(self.thumbnail.size),
                        (counts.astype(cp.float32) / areas).max())
        else:
            temporal=(cp.zeros((),dtype=cp.float64),cp.zeros((),dtype=cp.float64))
        self.base_names = list(base)
        self.native_names = list(native)
        self.scalar_inputs = [double(value) for value in (*base.values(), *native.values(), *temporal)]
        count = len(self.scalar_inputs)
        if initialize:
            self.pointer_table = cp.empty(count, dtype=cp.uint64)
            self.packed = cp.empty(count, dtype=cp.float64)
            self._set_scalar_addresses()
        self.engine.kernels.gather_scalars(((count + 127) // 128,), (128,),
                                          (self.pointer_table, self.packed, np.int32(count)))
        cp.copyto(self.previous, self.thumbnail)

    def __call__(self, inputs, previous=None):
        assert 0 < len(inputs) <= self.batch_size
        assert all(nv12.shape == self.input.shape for nv12 in inputs)
        self.ready.record()
        with self.stream:
            self.stream.wait_event(self.ready)
            if previous is not None:
                cp.copyto(self.previous, previous)
            for index, nv12 in enumerate(inputs):
                cp.copyto(self.input, nv12)
                self.graph.launch(self.stream)
                cp.copyto(self.batch_values[index], self.packed)
            values = self.batch_values[:len(inputs)].get(stream=self.stream)
        base_count = len(self.base_names)
        native_count = len(self.native_names)
        results = []
        for nv12, row in zip(inputs, values):
            base = dict(zip(self.base_names, map(float, row[:base_count])))
            native = dict(zip(self.native_names, map(float, row[base_count:base_count + native_count])))
            screen = self.engine.screen_labels(base)
            native_rgb = None
            if screen.get("near_black_exception") == "unknown" or screen.get("near_white_exception") == "unknown":
                native_rgb = self.engine.kernels.nv12_rgb(nv12, self.width, self.height)
                self.audit_frames += 1
            flags, metrics, _ = self.engine.finish_labels(native_rgb, base, native, None)
            scores = dict(zip(("mean", "local"), map(float, row[-2:])))
            results.append((flags, metrics, self.thumbnail.shape, scores))
        return results
