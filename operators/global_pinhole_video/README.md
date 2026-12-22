# Global Pinhole Video Operator

`wmdata-global-pinhole-video` remaps native distorted RGB video Streams (`camera_calibration/double_sphere@v1`, `camera_calibration/opencv_fisheye4@v1`, `camera_calibration/fisheye624@v1`, and `camera_calibration/opencv_radtan5@v1`) onto a fixed global pinhole view, appending a rectified RGB Stream and matching pinhole calibration while preserving all source videos and calibrations.

For each processed camera, the operator appends `rgb/frames@v1` and `camera_calibration/pinhole@v1` bound to a newly minted `pixel_domain_id`.

## Processing Flow

```text
Native RGB + static non-pinhole calibration (double_sphere / opencv_fisheye4 / fisheye624 / opencv_radtan5)
  -> wmdata_global_pinhole_video.geometry rectification map
  -> Fixed-focal-length pinhole remapping (CPU or CUDA)
  -> H.264 / YUV420p encoding
  -> Preserve canonical sensor timestamp_ns and record actual PTS
  -> New RGB Stream + new pixel_domain_id + matching pinhole calibration
```

The camera optical frame and `camera_pose` remain unchanged: this is purely an image-domain rectification rather than stereo epipolar rectification, and dynamic hand-crop views are not exported as fixed-camera videos. Defaults use focal length `480`, `CRF 18`, and the `cpu` backend (lossy H.264 compression). When `--backend cuda` is selected, CUDA accelerates only the per-frame spatial remapping while PyAV decoding and `libx264` encoding remain on CPU with identical CRF semantics.

Note that the CUDA remapping backend remains experimental: an intermittent post-encoding single-pixel discrepancy observed during validation has not yet been fully root-caused, and subsequent passing runs do not by themselves close that investigation.

## Implementation and Limitations

- Entry points and defaults: [processing runner](src/wmdata_global_pinhole_video/run.py), [standalone CLI](src/wmdata_global_pinhole_video/cli.py), and [default configuration](configs/default.json).
- Rectification geometry is implemented directly in the self-contained `wmdata_global_pinhole_video.geometry` module (Double Sphere, OpenCV Fisheye4 with skew `alpha`, Fisheye624, and RadTan5 projection and virtual pinhole map generation) with zero external submodule dependency.
- Each input RGB Stream must currently map to a single complete constant-frame-rate (CFR) video Extent paired with a static registered non-pinhole calibration.
- Can run standalone or as the final step of an annotation pipeline. Once a Dataset contains multiple pixel domains for the same camera, downstream consumers must select RGB and calibration Streams explicitly by `camera_frame_id + pixel_domain_id` or by Stream ID.
- Appended Files record the SHA-256 checksum of the newly encoded payload without modifying source File checksums. [validate.py](validate.py) runs standard package validation (pass `--deep` for full payload verification); `NOT_RUN` in an export receipt indicates standalone deep validation was not yet invoked.
- The CUDA path consumes the exact lookup map produced by `wmdata_global_pinhole_video.geometry`, matching OpenCV 4 fixed-point interpolation or OpenCV 5 accurate floating-point interpolation on GPU while preserving zero-border padding and `uint8` rounding. Non-default interpolation modes fail closed, and missing CUDA dependencies or devices raise an explicit error without silently falling back to CPU.

## Reference Commands

Install and run from the repository root (no external submodule or neural model inference is required):

```sh
python -m pip install -e . -e operators/global_pinhole_video
python operators/global_pinhole_video/run.py \
  --input /data/base --output /data/global-v1 \
  --dataset-version global-v1 --work-dir /runs/global-v1 \
  --config operators/global_pinhole_video/configs/default.json
python operators/global_pinhole_video/validate.py /data/global-v1
```

To run with CUDA remapping, install the matching GPU extra and select `--backend cuda` explicitly:

```sh
python -m pip install -e . -e 'operators/global_pinhole_video[gpu]'
CUDA_VISIBLE_DEVICES=0 wmdata-global-pinhole-video \
  --input /data/base --output /data/global-cuda-v1 \
  --dataset-version global-cuda-v1 --work-dir /runs/global-cuda-v1 \
  --config operators/global_pinhole_video/configs/default.json --backend cuda
```

`"backend": "cuda"` may also be set in the JSON configuration file, with `--backend` on the CLI taking precedence. The `[gpu]` extra targets the same CuPy CUDA 13 series as `operators/checks[gpu]`. The rectification map is uploaded once per camera Stream, while each decoded frame is transferred to GPU and copied back as `uint8` BGR for the CPU encoder; low-resolution clips or encode-dominated workloads may not see wall-clock speedup, so benchmark end-to-end runtime on representative inputs.
