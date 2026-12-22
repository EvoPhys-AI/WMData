from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

import pytest
from wmdata_hand_review.report import build_report


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_depth = 0
        self.values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden_depth += 1
        for name, value in attrs:
            if name in {"alt", "aria-label", "title"} and value:
                self.values.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.hidden_depth == 0 and data.strip():
            self.values.append(data.strip())

def test_report_is_generated_in_simplified_chinese(
    tmp_path: Path,
    assert_chinese_only,
    make_review_bundle,
) -> None:
    make_review_bundle(tmp_path, trajectory_id="trajectory-0<&")

    index = build_report(output_root=tmp_path)
    page = index.read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in page
    assert "WMData 手部数据评测报告" in page
    assert "轨迹 00000" in page
    assert "左手" in page
    assert "整段腕点轨迹的三个正交投影" in page
    assert "抽样片段 01/01" in page
    assert "派生手部 有效" in page
    assert "原始流已对齐" in page
    assert "可比较帧" in page
    assert "精确" in page
    assert "插值" in page
    assert "最近邻" in page
    assert "无法对齐" in page
    assert "3.0 毫秒 / 7.0 毫秒 / 9.0 毫秒" in page
    assert "时间对齐均要求" not in page
    assert "相邻有效样本间线性插值（跨度不超过 25 毫秒）" in page
    assert "sample-1" not in page
    assert "investigate-high-error" not in page
    assert "trajectory-0&lt;&amp;" in page
    visible = _VisibleTextParser()
    visible.feed(page)
    assert_chinese_only(visible.values, allowed={"trajectory-0"})

    data = json.loads(
        (tmp_path / "report" / "data.json").read_text(encoding="utf-8")
    )
    assert data["overlays"]["clips"][0]["sample_id"] == "sample-1"
    assert data["overlays"]["clips"][0]["reason"] == "investigate-high-error"
    assert data["overlays"]["camera_pose_alignment"]["max_pose_delta_ms"] == 100.0
    assert data["dataset_summary"]["alignment"]["max_nearest_delta_ms"] == 10.0

    (tmp_path / "overlay_manifest.json").unlink()
    page_without_video = build_report(output_root=tmp_path).read_text(encoding="utf-8")
    assert "未生成抽样叠加视频。" in page_without_video


@pytest.mark.parametrize("version", [True, 0, 2, 3])
def test_report_rejects_unknown_summary_versions(
    tmp_path: Path,
    make_review_bundle,
    version: object,
) -> None:
    make_review_bundle(tmp_path)
    summary_path = tmp_path / "dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["format_version"] = version
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="format_version must be 1"):
        build_report(output_root=tmp_path)


def test_report_rejects_legacy_exact_timestamp_summary(
    tmp_path: Path,
    make_review_bundle,
) -> None:
    make_review_bundle(tmp_path)
    summary_path = tmp_path / "dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["alignment"] = "timestamp_ns 完全一致"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="fixed candidate-RGB alignment policy"):
        build_report(output_root=tmp_path)


def test_report_rejects_overlay_without_fixed_camera_pose_alignment(
    tmp_path: Path,
    make_review_bundle,
) -> None:
    make_review_bundle(tmp_path)
    overlay_path = tmp_path / "overlay_manifest.json"
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    overlay.pop("camera_pose_alignment")
    overlay_path.write_text(json.dumps(overlay), encoding="utf-8")

    with pytest.raises(ValueError, match="fixed RGB-camera-pose alignment policy"):
        build_report(output_root=tmp_path)
