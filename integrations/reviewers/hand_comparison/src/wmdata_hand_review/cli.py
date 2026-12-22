"""Command-line workflow for deterministic WMData hand review bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from . import __version__
from .collection import build_collection_report
from .compute import compute_review
from .geometry import camera_pose_alignment_policy
from .io import DEFAULT_CANDIDATE_METHOD
from .metrics import alignment_policy
from .render import load_style, render_review
from .report import build_report
from .sampling import (
    create_sampling_manifest,
    load_sampling_manifest,
    write_sampling_manifest,
)


def _path(value: str) -> Path:
    return Path(value).expanduser()


def _add_compute_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baseline-root", type=_path, required=True)
    parser.add_argument("--candidate-root", type=_path, required=True)
    parser.add_argument("--audit-root", type=_path)
    parser.add_argument("--baseline-method-id")
    parser.add_argument(
        "--baseline-stream-id",
        dest="baseline_stream_ids",
        action="append",
        metavar="STREAM_ID",
        help=(
            "explicit baseline landmarks Stream ID; repeat once per trajectory/side "
            "when multiple original sources share a method"
        ),
    )
    parser.add_argument("--candidate-method-id", default=DEFAULT_CANDIDATE_METHOD)
    parser.add_argument("--motion-window-seconds", type=float, default=0.5)


def _add_camera_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--camera-side", choices=("left", "right"), default="left")
    parser.add_argument("--camera-frame-id")
    parser.add_argument("--overlay-width", type=int, default=960)
    parser.add_argument("--video-codec", default="libx264")


def _add_overlay_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--overlay-root", type=_path,
        help="separate WMData camera/video package for overlays; defaults to candidate-root",
    )
    parser.add_argument(
        "--overlay-rgb-stream-id", dest="overlay_rgb_stream_ids", action="append",
        metavar="STREAM_ID",
        help="select one RGB Stream per sampled trajectory; repeat for rectified video streams",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wmdata-hand-review")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    compute = commands.add_parser(
        "compute",
        help="write candidate-RGB-aligned comparison Parquet and summaries",
    )
    _add_compute_inputs(compute)
    _add_camera_inputs(compute)
    compute.add_argument("--output-root", type=_path, required=True)

    sample = commands.add_parser("sample", help="write deterministic trajectory-balanced sampling manifest")
    sample.add_argument("--comparison", type=_path, required=True)
    sample.add_argument("--output", type=_path, required=True)
    sample.add_argument("--samples-per-trajectory", type=int, default=3)
    sample.add_argument("--clip-seconds", type=float, default=6.0)

    render = commands.add_parser("render", help="render the fixed static figure set")
    render.add_argument("--comparison", type=_path, required=True)
    render.add_argument("--output-root", type=_path, required=True)

    overlay = commands.add_parser("overlay", help="render sampled RGB overlay clips")
    overlay.add_argument("--candidate-root", type=_path, required=True)
    overlay.add_argument("--comparison", type=_path, required=True)
    overlay.add_argument("--samples", type=_path, required=True)
    overlay.add_argument("--output-root", type=_path, required=True)
    _add_camera_inputs(overlay)
    _add_overlay_inputs(overlay)

    report = commands.add_parser("report", help="assemble the portable static HTML report")
    report.add_argument("--output-root", type=_path, required=True)

    collection_report = commands.add_parser(
        "collection-report",
        help="assemble listed completed review bundles into one static HTML report",
    )
    collection_report.add_argument(
        "--manifest",
        metavar="COLLECTION_JSON",
        type=_path,
        required=True,
        help="ordered paths to completed review bundles; no dataset discovery or selection",
    )
    collection_report.add_argument(
        "--output-root",
        type=_path,
        required=True,
        help="existing common root containing every listed review bundle",
    )

    build = commands.add_parser("build", help="run compute, sample, render, overlay, and report")
    _add_compute_inputs(build)
    _add_camera_inputs(build)
    _add_overlay_inputs(build)
    build.add_argument("--samples", type=_path)
    build.add_argument("--samples-per-trajectory", type=int, default=3)
    build.add_argument("--clip-seconds", type=float, default=6.0)
    build.add_argument("--skip-overlay", action="store_true")
    build.add_argument("--no-checksums", action="store_true",
                       help="omit SHA256 digests from the report receipt")
    build.add_argument("--output-root", type=_path, required=True)
    return parser


def _compute(args: argparse.Namespace) -> dict[str, Any]:
    return compute_review(
        baseline_root=args.baseline_root,
        candidate_root=args.candidate_root,
        output_root=args.output_root,
        audit_root=args.audit_root,
        baseline_method=args.baseline_method_id,
        baseline_stream_ids=args.baseline_stream_ids,
        candidate_method=args.candidate_method_id,
        motion_window_seconds=args.motion_window_seconds,
        camera_side=args.camera_side,
        camera_frame_id=args.camera_frame_id,
    )


def _receipt(args: argparse.Namespace, samples_path: Path) -> dict[str, Any]:
    config = {
        "baseline_root": str(args.baseline_root.resolve()),
        "candidate_root": str(args.candidate_root.resolve()),
        "audit_root": None if args.audit_root is None else str(args.audit_root.resolve()),
        "baseline_method_id": args.baseline_method_id,
        "baseline_stream_ids": (
            None if args.baseline_stream_ids is None else sorted(args.baseline_stream_ids)
        ),
        "candidate_method_id": args.candidate_method_id,
        "motion_window_seconds": args.motion_window_seconds,
        "camera_side": args.camera_side,
        "camera_frame_id": args.camera_frame_id,
        "overlay_width": args.overlay_width,
        "video_codec": args.video_codec,
        "samples": str(samples_path.resolve()),
        "samples_source": None if args.samples is None else str(args.samples.resolve()),
        "skip_overlay": args.skip_overlay,
        "overlay_root": (
            None if getattr(args, "overlay_root", None) is None
            else str(args.overlay_root.resolve())
        ),
        "overlay_rgb_stream_ids": (
            None if getattr(args, "overlay_rgb_stream_ids", None) is None
            else sorted(args.overlay_rgb_stream_ids)
        ),
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    style_encoded = json.dumps(load_style(), sort_keys=True, separators=(",", ":")).encode()
    compute_checksums = not getattr(args, "no_checksums", False)
    return {
        "format_version": 1,
        "tool": "wmdata-hand-review",
        "tool_version": __version__,
        "config": config,
        "compute_checksums": compute_checksums,
        "config_digest_sha256": hashlib.sha256(encoded).hexdigest() if compute_checksums else None,
        "visual_style_digest_sha256": hashlib.sha256(style_encoded).hexdigest() if compute_checksums else None,
        "sampling_manifest_digest_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest() if compute_checksums else None,
        "alignment": alignment_policy(),
        "camera_pose_alignment": camera_pose_alignment_policy(),
        "interpretation": "描述性差异；原始数据是对照基线，不代表真值",
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compute":
        result = _compute(args)
    elif args.command == "sample":
        result = create_sampling_manifest(
            comparison_path=args.comparison, output_path=args.output,
            samples_per_trajectory=args.samples_per_trajectory, clip_seconds=args.clip_seconds,
        )
    elif args.command == "render":
        result = render_review(comparison_path=args.comparison, output_root=args.output_root)
    elif args.command == "overlay":
        from .overlay import render_overlays

        result = render_overlays(
            candidate_root=args.candidate_root, comparison_path=args.comparison,
            samples_path=args.samples, output_root=args.output_root,
            camera_side=args.camera_side, camera_frame_id=args.camera_frame_id,
            overlay_width=args.overlay_width, codec=args.video_codec,
            overlay_root=args.overlay_root, rgb_stream_ids=args.overlay_rgb_stream_ids,
        )
    elif args.command == "report":
        result = {"index": str(build_report(output_root=args.output_root))}
    elif args.command == "collection-report":
        result = {
            "index": str(
                build_collection_report(
                    manifest_path=args.manifest,
                    output_root=args.output_root,
                )
            )
        }
    else:
        _compute(args)
        samples_path = args.output_root / "sampling_manifest.parquet"
        if args.samples is None:
            create_sampling_manifest(
                comparison_path=args.output_root / "comparison_samples.parquet",
                output_path=samples_path,
                samples_per_trajectory=args.samples_per_trajectory,
                clip_seconds=args.clip_seconds,
            )
        else:
            write_sampling_manifest(load_sampling_manifest(args.samples), samples_path)
        render_review(
            comparison_path=args.output_root / "comparison_samples.parquet",
            output_root=args.output_root,
        )
        if not args.skip_overlay:
            from .overlay import render_overlays

            render_overlays(
                candidate_root=args.candidate_root,
                comparison_path=args.output_root / "comparison_samples.parquet",
                samples_path=samples_path,
                output_root=args.output_root,
                camera_side=args.camera_side,
                camera_frame_id=args.camera_frame_id,
                overlay_width=args.overlay_width,
                codec=args.video_codec,
                overlay_root=args.overlay_root,
                rgb_stream_ids=args.overlay_rgb_stream_ids,
            )
        index = build_report(output_root=args.output_root)
        receipt = _receipt(args, samples_path)
        (args.output_root / "receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result = {"index": str(index), "receipt": receipt}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
