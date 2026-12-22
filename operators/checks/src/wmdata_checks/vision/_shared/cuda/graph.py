"""Fixed-geometry image graph with device-only input updates and scalar returns."""

import cupy as cp
import numpy as np

from .arithmetic import double


class ImageGraph:
    def __init__(self, engine, nv12, width, height):
        self.engine = engine
        self.input = cp.empty(nv12.shape, dtype=cp.uint8)
        self.stream = cp.cuda.Stream(non_blocking=True)
        # A private pool owns every scratch address for the graph's lifetime.
        self.pool = cp.cuda.MemoryPool()
        self.pointer_table = None
        ready = cp.cuda.Event()
        ready.record()
        with self.stream:
            self.stream.wait_event(ready)
            cp.copyto(self.input, nv12)
            with cp.cuda.using_allocator(self.pool.malloc):
                self._device_values(width, height, initialize=True)
                self.stream.synchronize()
                self.stream.begin_capture()
                self._device_values(width, height)
                self.graph = self.stream.end_capture()
                self._set_scalar_addresses()
        self.ready = cp.cuda.Event()

    def _set_scalar_addresses(self):
        self.scalar_addresses = np.asarray([value.data.ptr for value in self.scalar_inputs], dtype=np.uint64)
        self.pointer_table.set(self.scalar_addresses, stream=self.stream)

    def _device_values(self, width, height, initialize=False):
        self.native_rgb = self.engine.kernels.nv12_rgb(self.input, width, height)
        self.screen_rgb = self.engine.kernels.nv12_screen(self.input, width, height)
        base = self.engine.screen_values(self.screen_rgb)
        native, self.thumbnail = self.engine.native_values(self.native_rgb)
        self.base_names = list(base)
        self.native_names = list(native)
        self.scalar_inputs = [double(value) for value in (*base.values(), *native.values())]
        count = len(self.scalar_inputs)
        if initialize:
            self.pointer_table = cp.empty(count, dtype=cp.uint64)
            self.packed = cp.empty(count, dtype=cp.float64)
            self._set_scalar_addresses()
        self.engine.kernels.gather_scalars(((count+127)//128,), (128,),
                                            (self.pointer_table,self.packed,np.int32(count)))

    def __call__(self, nv12):
        assert nv12.shape == self.input.shape
        self.ready.record()
        with self.stream:
            self.stream.wait_event(self.ready)
            cp.copyto(self.input, nv12)
            self.graph.launch(self.stream)
            values = self.packed.get(stream=self.stream)
        count = len(self.base_names)
        base = dict(zip(self.base_names, map(float, values[:count])))
        native = dict(zip(self.native_names, map(float, values[count:])))
        return self.engine.finish_labels(self.native_rgb, base, native, self.thumbnail)
