"""One native CUDA launch for both chromatic scalar tails and axis selection."""

from pathlib import Path

import cupy as cp


class ChromaticFinish:
    input_names = ("chroma_amplitude", "within", "boundary_fraction",
                   "denominator", "peakmax", "profile_coverage")
    output_names = ("score", "profile_coverage", "chroma_amplitude",
                    "boundary_fraction", "periodic_peak_fraction",
                    "profile_coherence", "stripe_axis")

    def __init__(self):
        module = cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(),
                              options=("--std=c++17", "--fmad=false"))
        self.kernel = module.get_function("chromatic_finish")

    def __call__(self, axis_zero, axis_one):
        inputs = tuple(axis[name] for axis in (axis_zero, axis_one)
                       for name in self.input_names)
        assert all(value.dtype == cp.float64 and value.ndim == 0 for value in inputs)
        output = cp.empty(7, dtype=cp.float64)
        self.kernel((1,), (32,), (*inputs, output))
        return {name: output[index] for index, name in enumerate(self.output_names)}
