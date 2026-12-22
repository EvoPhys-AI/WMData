from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from wmdata_hand_review.cli import _receipt, build_parser
from wmdata_hand_review.geometry import camera_pose_alignment_policy
from wmdata_hand_review.metrics import alignment_policy


def test_build_receipt_records_the_fixed_alignment_policy(tmp_path: Path) -> None:
    samples = tmp_path / "sampling_manifest.parquet"
    samples.write_bytes(b"samples")
    args = Namespace(
        baseline_root=tmp_path / "baseline",
        candidate_root=tmp_path / "candidate",
        audit_root=None,
        baseline_method_id=None,
        baseline_stream_ids=None,
        candidate_method_id="candidate-method",
        motion_window_seconds=0.5,
        camera_side="left",
        camera_frame_id=None,
        overlay_width=960,
        video_codec="libx264",
        samples=None,
        skip_overlay=False,
    )

    receipt = _receipt(args, samples)

    assert receipt["alignment"] == alignment_policy()
    assert receipt["alignment"] == {
        "anchor": "candidate_left_rgb_timestamp_ns",
        "baseline_resampling": (
            "linear_between_adjacent_valid_samples_then_boundary_nearest"
        ),
        "max_interpolation_gap_ms": 25.0,
        "max_nearest_delta_ms": 10.0,
    }
    assert receipt["camera_pose_alignment"] == camera_pose_alignment_policy()
    assert receipt["config"]["baseline_stream_ids"] is None


def test_explicit_baseline_stream_selection_is_receipted(tmp_path: Path) -> None:
    samples = tmp_path / "sampling_manifest.parquet"
    samples.write_bytes(b"samples")
    args = build_parser().parse_args([
        "build",
        "--baseline-root", str(tmp_path / "baseline"),
        "--candidate-root", str(tmp_path / "candidate"),
        "--output-root", str(tmp_path / "review"),
        "--baseline-stream-id", "original-right",
        "--baseline-stream-id", "original-left",
    ])

    assert args.baseline_stream_ids == ["original-right", "original-left"]
    receipt = _receipt(args, samples)
    assert receipt["config"]["baseline_stream_ids"] == ["original-left", "original-right"]


def test_camera_selector_is_a_plain_cli_option() -> None:
    args = build_parser().parse_args([
        "build",
        "--baseline-root", "/tmp/baseline",
        "--candidate-root", "/tmp/candidate",
        "--output-root", "/tmp/review",
        "--camera-side", "right",
        "--camera-frame-id", "camera-right-eye",
    ])
    assert args.camera_side == "right"
    assert args.camera_frame_id == "camera-right-eye"


def test_no_checksums_receipt_does_not_hash_or_read_sampling_payload(tmp_path, monkeypatch):
    args = build_parser().parse_args([
        "build", "--baseline-root", str(tmp_path / "baseline"),
        "--candidate-root", str(tmp_path / "candidate"),
        "--output-root", str(tmp_path / "review"), "--no-checksums",
    ])
    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected SHA256")
    monkeypatch.setattr("wmdata_hand_review.cli.hashlib.sha256", unexpected)
    receipt = _receipt(args, tmp_path / "not-opened.parquet")
    assert receipt["compute_checksums"] is False
    assert all(receipt[field] is None for field in (
        "config_digest_sha256", "visual_style_digest_sha256", "sampling_manifest_digest_sha256"))


def test_saved_video_source_is_recorded_separately_from_candidate(tmp_path):
    args = build_parser().parse_args([
        "build", "--baseline-root", str(tmp_path / "baseline"),
        "--candidate-root", str(tmp_path / "new-hands"),
        "--overlay-root", str(tmp_path / "saved-f480"),
        "--overlay-rgb-stream-id", "f480-t1-left",
        "--overlay-rgb-stream-id", "f480-t0-left",
        "--output-root", str(tmp_path / "review"), "--no-checksums",
    ])
    receipt = _receipt(args, tmp_path / "not-read.parquet")
    assert receipt["config"]["candidate_root"] == str(tmp_path / "new-hands")
    assert receipt["config"]["overlay_root"] == str(tmp_path / "saved-f480")
    assert receipt["config"]["overlay_rgb_stream_ids"] == ["f480-t0-left", "f480-t1-left"]
