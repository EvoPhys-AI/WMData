from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from wmdata_hand_review.geometry import camera_pose_alignment_policy
from wmdata_hand_review.metrics import alignment_policy

ASCII_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
TECHNICAL_TOKENS = {
    "ID",
    "P50",
    "P95",
    "RGB",
    "WMData",
    "X",
    "XY",
    "XZ",
    "Y",
    "YZ",
    "Z",
    "m",
    "mm",
    "n",
    "timestamp_ns",
    "x",
}


@pytest.fixture
def assert_chinese_only() -> Callable[..., None]:
    def check(values: Iterable[str], *, allowed: Iterable[str] = ()) -> None:
        accepted = TECHNICAL_TOKENS | set(allowed)
        unexpected = sorted({
            token
            for value in values
            for token in ASCII_TOKEN.findall(value)
            if token not in accepted
        })
        assert not unexpected, f"unexpected presentation tokens: {unexpected}"

    return check


@pytest.fixture
def make_review_bundle() -> Callable[..., dict[str, Any]]:
    def make(
        root: Path,
        *,
        trajectory_id: str = "trajectory-0",
        sample_count: int = 10,
        metric_value: float = 1.25,
        with_overlay: bool = True,
        overlay_path: str = "overlays/sample.mp4",
    ) -> dict[str, Any]:
        root.mkdir(parents=True, exist_ok=True)
        metric = {"p50": metric_value, "p95": metric_value * 2}
        candidate_valid = sample_count
        comparable = max(sample_count - 1, 0)
        exact = min(comparable, 1)
        nearest = min(max(comparable - exact, 0), 1)
        alignment_methods = {
            "exact": exact,
            "interpolated": comparable - exact - nearest,
            "nearest": nearest,
            "unmatched": candidate_valid - comparable,
        }
        coverage = {
            "both_valid": comparable,
            "only_candidate": candidate_valid - comparable,
        }
        side_summary = {
            "trajectory_index": 0,
            "trajectory_id": trajectory_id,
            "side": "left",
            "sample_count": sample_count,
            "coverage": coverage,
            "candidate_valid_count": candidate_valid,
            "comparable_count": comparable,
            "alignment_method": alignment_methods,
            "alignment_method_candidate_valid": alignment_methods,
            "metrics": {
                "wrist_distance_mm": metric,
                "shape_difference_mm": metric,
                "palm_angle_deg": metric,
                "hand_scale_ratio": {
                    "p50": 1.0 + metric_value / 100.0,
                    "p95": 1.0 + metric_value * 2 / 100.0,
                },
                "alignment_delta_ms": {
                    "p50": 3.0,
                    "p95": 7.0,
                    "max": 9.0,
                },
            },
        }
        summary = {
            "format_version": 1,
            "sample_count": sample_count,
            "alignment": alignment_policy(),
            "summary": {
                key: value
                for key, value in side_summary.items()
                if key
                in {
                    "sample_count",
                    "coverage",
                    "candidate_valid_count",
                    "comparable_count",
                    "alignment_method",
                    "alignment_method_candidate_valid",
                    "metrics",
                }
            },
            "trajectory_sides": [side_summary],
        }
        figure_outputs: dict[str, list[str]] = {}
        figure_root = root / "figures" / "trajectory-00000"
        figure_root.mkdir(parents=True, exist_ok=True)
        for stem in (
            "motion-orthogonal",
            "motion-timeline",
            "difference-distributions",
            "joint-difference",
        ):
            svg = figure_root / f"{stem}.svg"
            png = figure_root / f"{stem}.png"
            svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
            png.write_bytes(b"png")
            figure_outputs[stem.replace("-", "_")] = [
                svg.relative_to(root).as_posix(),
                png.relative_to(root).as_posix(),
            ]
        figures = {
            "format_version": 1,
            "trajectories": [
                {
                    "trajectory_index": 0,
                    "trajectory_id": trajectory_id,
                    "outputs": figure_outputs,
                }
            ],
        }
        clips: list[dict[str, Any]] = []
        if with_overlay:
            relative = PurePosixPath(overlay_path)
            video = root.joinpath(*relative.parts)
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"mp4")
            clips.append(
                {
                    "trajectory_index": 0,
                    "relative_path": overlay_path,
                    "sample_id": "sample-1",
                    "reason": "investigate-high-error",
                }
            )
        overlays = {
            "format_version": 1,
            "camera_pose_alignment": camera_pose_alignment_policy(),
            "clips": clips,
        }
        receipt = {
            "format_version": 1,
            "tool": "wmdata-hand-review",
            "tool_version": "test",
            "alignment": alignment_policy(),
            "camera_pose_alignment": camera_pose_alignment_policy(),
        }
        for name, value in (
            ("dataset_summary.json", summary),
            ("figure_manifest.json", figures),
            ("overlay_manifest.json", overlays),
            ("receipt.json", receipt),
        ):
            (root / name).write_text(
                json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return {
            "summary": summary,
            "figures": figures,
            "overlays": overlays,
        }

    return make
