# Dataset-neutral metadata example

These fictional snippets illustrate Core 1.0. They are not a complete
publishable Dataset and do not prescribe source processing.

## `dataset.json`

See [`dataset.json`](dataset.json).

## One Trajectory

```json
{
  "trajectory_index": 0,
  "trajectory_id": "trajectory-000000",
  "status": "ready"
}
```

## Independent Streams

```json
[
  {
    "stream_id": "stream-000000",
    "trajectory_index": 0,
    "modality": "rgb",
    "schema_id": "rgb/frames@v1",
    "sample_count": 300,
    "timestamp_origin": "sensor_capture",
    "provenance_id": "provenance-000000",
    "camera_frame_id": "camera-000000",
    "pixel_domain_id": "pixels-000000"
  },
  {
    "stream_id": "stream-000001",
    "trajectory_index": 0,
    "modality": "camera_pose",
    "schema_id": "camera_pose/pose9@v1",
    "sample_count": 347,
    "timestamp_origin": "synchronized_capture",
    "provenance_id": "provenance-000001",
    "camera_frame_id": "camera-000000"
  },
  {
    "stream_id": "stream-000002",
    "trajectory_index": 0,
    "modality": "camera_calibration",
    "schema_id": "camera_calibration/pinhole@v1",
    "sample_count": 1,
    "timestamp_origin": "trajectory_anchor",
    "provenance_id": "provenance-000002",
    "camera_frame_id": "camera-000000",
    "pixel_domain_id": "pixels-000000"
  },
  {
    "stream_id": "stream-000003",
    "trajectory_index": 0,
    "modality": "hand",
    "schema_id": "hand/landmarks21@v1",
    "sample_count": 621,
    "timestamp_origin": "sensor_capture",
    "provenance_id": "provenance-000003",
    "side": "left"
  }
]
```

The differing counts are intentional: canonical Streams preserve asynchronous
capture timelines. RGB alignment and interpolation belong to downstream Views.

The camera pose stores `T_R_from_C`: `C` is the fixed optical frame and
`R` is the one right-handed, metric, Trajectory-stable reference shared by
all standardized spatial Streams in this Trajectory.

The calibration Stream is effective from `timestamp_ns=0` and binds the exact
RGB camera and pixel domain. Its registered schema, not a free-form model name,
defines the pixel-to-ray mathematics.

## Provenance

```json
{
  "provenance_id": "provenance-000003",
  "origin": "exact_conversion",
  "method_id": "example/canonical-hand@v1",
  "source_refs": [
    {
      "kind": "external_object",
      "namespace": "fictional-source",
      "object_id": "object-000000",
      "checksum": "sha256:..."
    }
  ]
}
```

Real source selectors, conversion plans, semantic-audit evidence, and run
receipts belong to dataset-specific projects outside this standard repository.
