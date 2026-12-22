"""Exercise real encoding, timestamp indexing, camera projection invariants, and multi-model rectification."""

import hashlib
import importlib.util
import json
import os
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from wmdata_global_pinhole_video.geometry import (
    SCHEMA_DOUBLE_SPHERE,
    SCHEMA_FISHEYE4,
    SCHEMA_FISHEYE624,
    SCHEMA_PINHOLE_V2,
    SCHEMA_RADTAN,
    SUPPORTED_CALIBRATION_SCHEMAS,
    CameraCalibration,
    CameraModelId,
    CameraProjector,
    CameraRectifier,
    WMDataDataset,
    _manual_camera_matrix,
    _pinhole_ray_grid,
    _project_double_sphere,
    _project_fisheye4,
    _project_fisheye624,
    camera_calibration,
)

spec = importlib.util.spec_from_file_location(
    "global_video", Path(__file__).parents[1] / "src/wmdata_global_pinhole_video/run.py"
)
producer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(producer)


def _load_core_fixture():
    helper_spec = importlib.util.spec_from_file_location(
        "pinhole_core_fixture", Path(__file__).parents[3] / "tests/test_validator.py"
    )
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    return helper


@pytest.mark.parametrize("count", [1, 60, 145])
def test_encoded_frames_keep_order_and_last_duration(tmp_path, count):
    source = tmp_path / "source.mp4"
    with av.open(str(source), "w") as writer:
        stream = writer.add_stream("libx264", rate=30, options={"crf": "0", "bf": "0"})
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(count):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), 30 + i, np.uint8), format="bgr24"
            )
            frame.pts, frame.time_base, frame.duration = i, Fraction(1, 30), 1
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    info, pts = producer.read_output_metadata(source, count)
    with av.open(str(source)) as reader:
        reference = [
            f.to_ndarray(format="bgr24")[24, 32].mean() for f in reader.decode(video=0)
        ]
    calibration = CameraCalibration(
        "camera",
        (64, 48),
        "pinhole",
        "pinhole",
        np.array([30.0, 30.0, 31.5, 23.5]),
        np.array([]),
    )
    rectification = CameraRectifier({"camera": calibration}, focal=30).maps["camera"]
    # Sensor times deliberately do not equal the nominal 30 fps MP4 clock.
    extent = {
        "video_frame_pts": pts,
        "video_timestamp_ns": [i * 33280000 for i in range(count)],
    }
    output = tmp_path / "rendered.mp4"
    output_info, output_pts = producer.render_video(
        source, output, rectification, extent, info, crf=18
    )
    assert len(output_pts) == count
    assert output_info["video_width"] == 64
    with av.open(str(output)) as reader:
        frames = list(reader.decode(video=0))
        values = [f.to_ndarray(format="bgr24")[24, 32].mean() for f in frames]
        assert [f.pts for f in frames] == output_pts
        assert all(f.duration > 0 for f in frames)
        assert reader.streams.video[0].duration >= frames[-1].pts + frames[-1].duration
    # Account for x86_64 libswscale fast BGR24<->YUV420P integer truncation across re-encode.
    np.testing.assert_allclose(values, reference, atol=4)
    if count > 1:
        bad_extent = {**extent, "video_frame_pts": [pts[0] + 1] + pts[1:]}
        with pytest.raises(ValueError, match="CFR"):
            producer.render_video(
                source, tmp_path / "bad.mp4", rectification, bad_extent, info, crf=18
            )


@pytest.mark.skipif(os.environ.get("WMDATA_RUN_CUDA") != "1", reason="explicit CUDA validation")
def test_cuda_double_sphere_video_matches_cpu_pixels_and_pts(tmp_path):
    """Exercise actual nonidentity maps and independent decoded CPU reference."""
    count = 17
    source = tmp_path / "source-ds.mp4"
    rng = np.random.default_rng(23)
    with av.open(str(source), "w") as writer:
        stream = writer.add_stream("libx264", rate=30, options={"crf": "0", "bf": "0"})
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(count):
            frame = av.VideoFrame.from_ndarray(
                rng.integers(0, 256, (48, 64, 3), dtype=np.uint8), format="bgr24"
            )
            frame.pts, frame.time_base, frame.duration = i, Fraction(1, 30), 1
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    info, pts = producer.read_output_metadata(source, count)
    calibration = CameraCalibration(
        "camera",
        (64, 48),
        "pinhole",
        "double_sphere",
        np.array([30, 30, 32, 24]),
        np.array([-0.144, 0.641]),
    )
    rectification = CameraRectifier({"camera": calibration}, focal=30).maps["camera"]
    assert not rectification.is_identity
    extent = {
        "video_frame_pts": pts,
        "video_timestamp_ns": [i * 33280000 for i in range(count)],
    }
    results = []
    for backend in ("cpu", "cuda"):
        output = tmp_path / (backend + ".mp4")
        metadata, index = producer.render_video(
            source, output, rectification, extent, info, crf=18, backend=backend
        )
        with av.open(str(output)) as reader:
            frames = list(reader.decode(video=0))
            assert len(frames) == count
            assert [frame.pts for frame in frames] == index
            assert all(frame.duration > 0 for frame in frames)
            assert reader.streams.video[0].duration >= frames[-1].pts + frames[-1].duration
            results.append((metadata, index, [f.to_ndarray(format="bgr24") for f in frames]))
    assert results[0][:2] == results[1][:2]
    for cpu, cuda in zip(results[0][2], results[1][2]):
        np.testing.assert_array_equal(cpu, cuda)


def test_double_sphere_first_sphere_folding_bound_and_alpha_guard():
    """P0-4: When xi > 1, behind-fold back-hemisphere rays (norm + xi*z <= 0) must return NaN."""
    K = np.array([[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])
    # At xi = 2.0, alpha = 0.5: w1 = 1, w2 = 1 (-w2*norm = -1.0).
    # Ray [0.2, 0.0, -sqrt(0.96)] has z = -0.9798 > -1.0 and positive denominator,
    # YET norm + xi*z = 1 - 1.9596 < 0 (folded across the first sphere!).
    front_z = float(np.sqrt(1.0 - 0.04))
    rays = np.array(
        [
            [0.2, 0.0, front_z],
            [0.2, 0.0, -front_z],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    u, v = _project_double_sphere(rays, K, np.array([2.0, 0.5]))
    assert np.isfinite(u[0]) and np.isfinite(v[0])
    assert np.isnan(u[1]) and np.isnan(v[1])
    assert np.isnan(u[2]) and np.isnan(v[2])

    # Direct helper call with out-of-range alpha must also fail closed to NaN
    for bad_coeffs in ([0.1, -0.05], [0.1, 1.05], [np.nan, 0.5]):
        bu, bv = _project_double_sphere(np.array([[0.0, 0.0, 1.0]]), K, np.array(bad_coeffs))
        assert np.isnan(bu).all() and np.isnan(bv).all()


def test_fisheye4_and_fisheye624_front_hemisphere_scale_invariance_and_build_map(monkeypatch):
    """P1-2 & P1-3: Fisheye4 Z > 0 & scale invariance, Fisheye624 [0,0,-1] masking, and _build_map skew handling."""
    K = np.array([[200.0, 0.0, 319.5], [0.0, 200.0, 239.5], [0.0, 0.0, 1.0]])
    fe4_coeffs = np.array([0.05, -0.01, 0.002, -0.0003, 0.12])

    # Fisheye4 must reject Z <= 0, zero vector, and non-finite rays
    bad_rays = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.3, -0.2, 0.0],
            [0.3, -0.2, -0.1],
            [1.0, 2.0, np.inf],
            [np.nan, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    u_bad, v_bad = _project_fisheye4(bad_rays, K, fe4_coeffs)
    assert np.isnan(u_bad).all() and np.isnan(v_bad).all()

    # Exact scale invariance near AND away from the optical axis
    for base_ray in (
        np.array([1e-14, -2e-14, 0.5], dtype=np.float64),
        np.array([0.25, -0.35, 0.8], dtype=np.float64),
    ):
        u_ref, v_ref = _project_fisheye4(base_ray[None, :], K, fe4_coeffs)
        assert np.isfinite(u_ref).all() and np.isfinite(v_ref).all()
        for scale in (1e-4, 0.1, 10.0, 1e6):
            u_s, v_s = _project_fisheye4((scale * base_ray)[None, :], K, fe4_coeffs)
            np.testing.assert_allclose(u_s, u_ref, rtol=0.0, atol=1e-11)
            np.testing.assert_allclose(v_s, v_ref, rtol=0.0, atol=1e-11)

    # Fisheye624 must mask [0, 0, 0], [0, 0, -1], and non-finite rays to NaN while keeping wide-angle rays
    fe624_coeffs = np.array([0.02, -0.005, 0.001, 0.0, 0.0, 0.0, 0.001, -0.001, 0.0005, 0.0, -0.0005, 0.0])
    fe624_rays = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, -0.1],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
            [np.inf, 0.0, 1.0],
            [0.0, np.nan, 1.0],
        ],
        dtype=np.float64,
    )
    u6, v6 = _project_fisheye624(fe624_rays, K, fe624_coeffs)
    np.testing.assert_allclose([u6[0], v6[0]], [319.5, 239.5], atol=1e-12)
    assert np.isfinite(u6[1]) and np.isfinite(v6[1])
    assert np.isnan(u6[2:]).all() and np.isnan(v6[2:]).all()

    # CameraRectifier._build_map with OPENCV_FISHEYE4, focal=None, and alpha != 0 must NEVER call getOptimalNewCameraMatrix
    def _forbid_brown_conrady(*args, **kwargs):
        raise AssertionError("OPENCV_FISHEYE4 must not fall through to Brown-Conrady cv2.getOptimalNewCameraMatrix")

    monkeypatch.setattr(cv2, "getOptimalNewCameraMatrix", _forbid_brown_conrady)
    cal_skew = CameraCalibration(
        "cam_fe4_skew",
        (64, 48),
        "pinhole",
        "opencv_fisheye4",
        np.array([30.0, 30.0, 31.5, 23.5]),
        np.array([0.02, -0.005, 0.001, 0.0, 0.15]),
    )
    rect_skew = CameraRectifier({"cam_fe4_skew": cal_skew}, focal=None).maps["cam_fe4_skew"]
    assert rect_skew.map1.dtype == np.float32
    assert rect_skew.map2.dtype == np.float32

    cal_noskew = CameraCalibration(
        "cam_fe4_skew",
        (64, 48),
        "pinhole",
        "opencv_fisheye4",
        np.array([30.0, 30.0, 31.5, 23.5]),
        np.array([0.02, -0.005, 0.001, 0.0, 0.0]),
    )
    rect_noskew = CameraRectifier({"cam_fe4_skew": cal_noskew}, focal=None).maps["cam_fe4_skew"]
    np.testing.assert_allclose(rect_skew.new_camera_matrix, rect_noskew.new_camera_matrix)


def test_pinhole_v2_principal_point_symmetry_default_focal_and_stream_extents(tmp_path):
    """P0-5, P1-4, P2-3: pinhole@v2 schema, symmetric ((W-1)/2, (H-1)/2) principal point, focal=480, stream_extents."""
    assert SCHEMA_PINHOLE_V2 in SUPPORTED_CALIBRATION_SCHEMAS
    cal_v2 = camera_calibration(
        "ds",
        0,
        {
            "status": "valid",
            "fx": 480.0,
            "fy": 480.0,
            "cx": 31.5,
            "cy": 23.5,
            "image_width": 64,
            "image_height": 48,
        },
        SCHEMA_PINHOLE_V2,
    )
    assert cal_v2.distortion_model == "pinhole"

    # Principal point alignment between _manual_camera_matrix and _pinhole_ray_grid
    K_manual = _manual_camera_matrix((64, 48), 480.0)
    assert K_manual[0, 2] == 31.5 and K_manual[1, 2] == 23.5
    rays = _pinhole_ray_grid(K_manual, (64, 48))
    np.testing.assert_allclose(rays[:, 0, 0], -rays[:, -1, 0], atol=1e-15)
    np.testing.assert_allclose(rays[0, :, 1], -rays[-1, :, 1], atol=1e-15)

    # Default focal == 480.0 on CameraRectifier
    ds_cal = CameraCalibration(
        "cam_ds",
        (64, 48),
        "pinhole",
        "double_sphere",
        np.array([30.0, 30.0, 31.5, 23.5]),
        np.array([-0.1, 0.6]),
    )
    default_rect = CameraRectifier({"cam_ds": ds_cal}).maps["cam_ds"]
    assert default_rect.new_camera_matrix[0, 0] == 480.0
    assert default_rect.new_camera_matrix[1, 1] == 480.0

    # WMDataDataset.stream_extents sorts by logical_sample_start and permits sample_count == 0
    ds = WMDataDataset.__new__(WMDataDataset)
    ds.files = {1: {"file_id": 1}, 2: {"file_id": 2}}
    ds.extents = [
        {"stream_id": "s1", "file_id": 2, "logical_sample_start": 10, "logical_sample_count": 5},
        {"stream_id": "s1", "file_id": 1, "logical_sample_start": 0, "logical_sample_count": 10},
    ]
    ordered = ds.stream_extents({"stream_id": "s1", "sample_count": 15})
    assert [e["logical_sample_start"] for e, _ in ordered] == [0, 10]
    assert ds.stream_extents({"stream_id": "empty_stream", "sample_count": 0}) == []
    with pytest.raises(RuntimeError, match="no extent"):
        ds.stream_extents({"stream_id": "missing_stream", "sample_count": 4})


@pytest.mark.parametrize(
    "cal_schema,extra_cols",
    [
        (SCHEMA_DOUBLE_SPHERE, {"xi": 0.1, "alpha": 0.6}),
        (SCHEMA_FISHEYE4, {"k1": 0.04, "k2": -0.01, "k3": 0.002, "k4": 0.0, "alpha": 0.05}),
        (
            SCHEMA_FISHEYE624,
            {
                "k0": 0.03,
                "k1": -0.005,
                "k2": 0.001,
                "k3": 0.0,
                "k4": 0.0,
                "k5": 0.0,
                "p0": 0.001,
                "p1": -0.001,
                "s0": 0.0005,
                "s1": 0.0,
                "s2": -0.0005,
                "s3": 0.0,
            },
        ),
        (SCHEMA_RADTAN, {"k1": -0.08, "k2": 0.02, "p1": 0.001, "p2": -0.001, "k3": -0.005}),
    ],
)
def test_cpu_export_supports_all_distortion_models_and_records_config_digest(
    tmp_path, cal_schema, extra_cols
):
    """A real CPU export rectifies all 4 distortion schemas, registers hashes & config_digest, and passes deep validation."""
    from wmdata_standard import validate_dataset

    helper = _load_core_fixture()
    source, output, work = (tmp_path / name for name in ("source", "output", "work"))
    helper._build_dataset(source)
    stream_path = source / "meta/streams.parquet"
    table = pq.read_table(stream_path)
    rows = table.to_pylist()
    for row in rows:
        if row["stream_id"] == "calibration-0":
            row["schema_id"] = cal_schema
    helper._write_parquet(stream_path, pa.Table.from_pylist(rows, schema=table.schema))

    calibration_path = source / "data/camera_calibration/pinhole.parquet"
    table = pq.read_table(calibration_path)
    for col_name, col_val in extra_cols.items():
        table = table.append_column(col_name, pa.array([float(col_val)], type=pa.float64()))
    helper._write_parquet(calibration_path, table)
    helper._refresh_file_metadata(source, 5, calibration_path)

    before = helper._tree_digest(source)
    source_ids = {row["file_id"] for row in pq.read_table(source / "meta/files.parquet").to_pylist()}
    receipt = producer.export_dataset(
        source, output, work, dataset_version="v2", code_version="checksum-regression", backend="cpu"
    )
    assert receipt["configuration"]["focal"] == 480.0

    additions = [
        row
        for row in pq.read_table(output / "meta/files.parquet").to_pylist()
        if row["file_id"] not in source_ids
    ]
    assert len(additions) == 2
    for row in additions:
        payload = output / row["relative_path"]
        assert row["checksum"] == "sha256:" + hashlib.sha256(payload.read_bytes()).hexdigest()

    expected_digest = "sha256:" + hashlib.sha256(
        json.dumps({"backend": "cpu", "crf": 18, "focal": 480.0}, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    derived_prov = [
        row
        for row in pq.read_table(output / "meta/provenance.parquet").to_pylist()
        if row["method_id"] == producer.METHOD
    ]
    assert len(derived_prov) == 1
    assert derived_prov[0]["config_digest"] == expected_digest

    assert receipt["configuration"]["compute_checksums"] == "new_files"
    assert helper._tree_digest(source) == before
    report = validate_dataset(output, deep=True)
    assert report.ok, report.errors


@pytest.mark.parametrize("override,expected", [(None, "cuda"), ("cpu", "cpu")])
def test_cli_backend_overrides_config(tmp_path, monkeypatch, override, expected):
    from wmdata_global_pinhole_video import cli, run

    recorded = {}

    def export(*args, **kwargs):
        recorded.update(kwargs)
        return {}

    monkeypatch.setattr(run, "export_dataset", export)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"backend": "cuda"}))
    argv = [
        "--input",
        str(tmp_path / "in"),
        "--output",
        str(tmp_path / "out"),
        "--work-dir",
        str(tmp_path / "work"),
        "--dataset-version",
        "v2",
        "--config",
        str(config),
    ]
    if override:
        argv.extend(["--backend", override])
    assert cli.main(argv) == 0
    assert recorded["backend"] == expected
    assert recorded["focal"] == 480.0
