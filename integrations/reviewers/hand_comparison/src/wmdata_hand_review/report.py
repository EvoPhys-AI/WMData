"""Generate portable, Chinese-only HTML for hand-review bundles."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from .artifacts import (
    atomic_write_json,
    atomic_write_text,
    contained_file,
    read_json_object,
    safe_relative_path,
    safe_report_root,
)
from .geometry import camera_pose_alignment_policy
from .metrics import alignment_policy
from .presentation import SIDE_LABELS, clip_label

FIGURE_STEMS = (
    ("motion-orthogonal", "整段腕点轨迹的三个正交投影", True),
    ("motion-timeline", "轨迹差异与波动时间曲线", True),
    ("difference-distributions", "帧级直接差异分布", False),
    ("joint-difference", "逐关节直接差异", False),
)

REPORT_CSS = """
:root{--left:#2676D2;--right:#ED7D31;--ink:#222;--muted:#696966;--line:#d9d9d4;--paper:#fafaf8;--card:#fff;--soft:#f4f4f0}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:1500px;margin:auto;padding:32px}header{margin-bottom:28px}h1{margin:0 0 6px;font-size:30px}h2,h3{margin-bottom:0}
.lede,.muted,.trajectory-id{color:var(--muted)}.trajectory{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:24px;margin:0 0 28px}
.table-scroll{overflow-x:auto}table{border-collapse:collapse;margin:18px 0;width:100%;max-width:920px}th,td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
.left{color:var(--left);font-weight:650}.right{color:var(--right);font-weight:650}
.figure-grid,.video-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}figure{margin:0}figure.wide{grid-column:1/-1}
img,video{display:block;width:100%;border:1px solid var(--line);border-radius:8px;background:var(--paper)}figcaption{color:var(--muted);padding:6px 2px 10px}
.dataset-nav{display:flex;flex-wrap:wrap;gap:8px;margin:20px 0 28px}.dataset-nav a{border:1px solid var(--line);border-radius:999px;padding:6px 12px;color:var(--ink);text-decoration:none;background:var(--card)}
.dataset-card{scroll-margin-top:16px;background:var(--card);border:1px solid var(--line);border-radius:12px;margin:0 0 24px;overflow:hidden}.dataset-card>summary{cursor:pointer;padding:18px 22px;background:var(--soft);font-size:18px;font-weight:700}.dataset-card>.dataset-body{padding:24px}.dataset-card .trajectory{border-radius:8px}.dataset-card .trajectory:last-child{margin-bottom:0}
.summary-table{max-width:none}.count-chip{color:var(--muted);font-size:13px;font-weight:500;margin-left:10px}code{background:#efefeb;padding:2px 5px;border-radius:4px}
@media(max-width:800px){main{padding:16px}.figure-grid,.video-grid{grid-template-columns:1fr}.dataset-card>.dataset-body{padding:14px}}
""".strip()


@dataclass(frozen=True)
class ReviewBundle:
    root: Path
    summary: dict[str, Any]
    figures: dict[str, Any]
    overlays: dict[str, Any]


def _validate_bundle(bundle: ReviewBundle) -> None:
    summary_version = bundle.summary.get("format_version")
    if (
        not isinstance(summary_version, int)
        or isinstance(summary_version, bool)
        or summary_version != 1
    ):
        raise ValueError("dataset_summary.json format_version must be 1")
    figure_version = bundle.figures.get("format_version")
    if not isinstance(figure_version, int) or isinstance(figure_version, bool) or figure_version != 1:
        raise ValueError("figure_manifest.json format_version must be 1")
    overlay_version = bundle.overlays.get("format_version")
    if not isinstance(overlay_version, int) or isinstance(overlay_version, bool) or overlay_version != 1:
        raise ValueError("overlay_manifest.json format_version must be 1")
    summary_rows = bundle.summary.get("trajectory_sides")
    figure_rows = bundle.figures.get("trajectories")
    clip_rows = bundle.overlays.get("clips")
    if not isinstance(summary_rows, list):
        raise TypeError("dataset_summary.json trajectory_sides must be a list")
    if not isinstance(figure_rows, list) or not figure_rows:
        raise ValueError("figure_manifest.json must contain at least one trajectory")
    if not isinstance(clip_rows, list):
        raise TypeError("overlay_manifest.json clips must be a list")
    if clip_rows and bundle.overlays.get("camera_pose_alignment") != camera_pose_alignment_policy():
        raise ValueError(
            "overlay_manifest.json must record the fixed RGB-camera-pose alignment policy"
        )
    if bundle.summary.get("alignment") != alignment_policy():
        raise ValueError(
            "dataset_summary.json must record the fixed candidate-RGB alignment policy"
        )

    summary_ids: dict[int, str] = {}
    summary_keys: set[tuple[int, str]] = set()
    for row in summary_rows:
        if not isinstance(row, dict):
            raise TypeError("trajectory_sides entries must be objects")
        index = int(row["trajectory_index"])
        trajectory_id = str(row["trajectory_id"])
        side = str(row["side"])
        if side not in SIDE_LABELS:
            raise ValueError(f"unsupported hand side in dataset summary: {side}")
        key = (index, side)
        if key in summary_keys:
            raise ValueError(f"duplicate trajectory-side summary: {key}")
        summary_keys.add(key)
        previous = summary_ids.setdefault(index, trajectory_id)
        if previous != trajectory_id:
            raise ValueError(f"trajectory {index} has inconsistent trajectory_id values")

    figure_ids: dict[int, str] = {}
    for row in figure_rows:
        if not isinstance(row, dict):
            raise TypeError("figure trajectory entries must be objects")
        index = int(row["trajectory_index"])
        trajectory_id = str(row["trajectory_id"])
        if index in figure_ids:
            raise ValueError(f"duplicate figure trajectory_index: {index}")
        figure_ids[index] = trajectory_id
        if summary_ids.get(index) != trajectory_id:
            raise ValueError(f"figure trajectory {index} does not match dataset summary")
        directory = PurePosixPath("figures") / f"trajectory-{index:05d}"
        for stem, _, _ in FIGURE_STEMS:
            for suffix in ("svg", "png"):
                contained_file(
                    bundle.root,
                    directory / f"{stem}.{suffix}",
                    field=f"figure trajectory {index}",
                )
    if set(summary_ids) != set(figure_ids):
        raise ValueError("dataset summary and figure manifest trajectory sets differ")

    for clip in clip_rows:
        if not isinstance(clip, dict):
            raise TypeError("overlay clips must be objects")
        trajectory_index = int(clip["trajectory_index"])
        if trajectory_index not in figure_ids:
            raise ValueError(f"overlay references unknown trajectory {trajectory_index}")
        if not isinstance(clip.get("relative_path"), str):
            raise TypeError("overlay relative_path must be a string")
        relative = safe_relative_path(
            clip["relative_path"], field="overlay relative_path"
        )
        contained_file(bundle.root, relative, field="overlay clip")


def load_review_bundle(root: Path) -> ReviewBundle:
    resolved = root.expanduser().resolve(strict=True)
    if not resolved.is_dir():
        raise NotADirectoryError(f"review bundle is not a directory: {resolved}")
    summary_path = contained_file(
        resolved,
        PurePosixPath("dataset_summary.json"),
        field="dataset summary",
    )
    figure_path = contained_file(
        resolved,
        PurePosixPath("figure_manifest.json"),
        field="figure manifest",
    )
    overlay_path = contained_file(
        resolved,
        PurePosixPath("overlay_manifest.json"),
        field="overlay manifest",
        required=False,
    )
    assert summary_path is not None and figure_path is not None
    summary = read_json_object(summary_path)
    figures = read_json_object(figure_path)
    overlays = (
        read_json_object(overlay_path)
        if overlay_path is not None
        else {"format_version": 1, "clips": []}
    )
    bundle = ReviewBundle(resolved, summary, figures, overlays)
    _validate_bundle(bundle)
    return bundle


def metric_text(summary: dict[str, Any], field: str, quantile: str = "p50") -> str:
    value = summary.get("metrics", {}).get(field, {}).get(quantile)
    if value is None:
        return "—"
    number = float(value)
    if not math.isfinite(number):
        return "—"
    suffix = (
        "%"
        if field == "hand_scale_ratio"
        else "°"
        if field == "palm_angle_deg"
        else " 毫秒"
        if field.endswith("_ms")
        else " mm"
    )
    if field == "hand_scale_ratio":
        number = (number - 1.0) * 100.0
    return f"{number:.1f}{suffix}"


def trajectory_count(bundle: ReviewBundle) -> int:
    return len(bundle.figures.get("trajectories", []))


def review_counts(summary: dict[str, Any]) -> dict[str, int]:
    coverage = summary.get("coverage")
    methods = summary.get("alignment_method_candidate_valid")
    if not isinstance(coverage, dict) or not isinstance(methods, dict):
        raise ValueError("review summary is missing alignment coverage counts")  # noqa: TRY004 -- invalid summary content
    comparable = int(coverage.get("both_valid", 0))
    candidate_valid = comparable + int(coverage.get("only_candidate", 0))
    baseline_aligned = comparable + int(coverage.get("only_baseline", 0))
    recorded_candidate_valid = summary.get("candidate_valid_count")
    recorded_comparable = summary.get("comparable_count")
    if recorded_candidate_valid != candidate_valid or recorded_comparable != comparable:
        raise ValueError("review summary alignment counts are inconsistent")
    result = {
        "candidate_valid": candidate_valid,
        "baseline_aligned": baseline_aligned,
        "comparable": comparable,
        "exact": int(methods.get("exact", 0)),
        "interpolated": int(methods.get("interpolated", 0)),
        "nearest": int(methods.get("nearest", 0)),
        "unmatched": int(methods.get("unmatched", 0)),
    }
    if sum(result[key] for key in ("exact", "interpolated", "nearest", "unmatched")) != candidate_valid:
        raise ValueError("candidate-valid alignment method counts are inconsistent")
    if sum(result[key] for key in ("exact", "interpolated", "nearest")) != comparable:
        raise ValueError("comparable count does not match successful alignment methods")
    return result


def coverage_text(summary: dict[str, Any]) -> str:
    counts = review_counts(summary.get("summary", {}))
    valid = counts["candidate_valid"]
    comparable = counts["comparable"]
    return (
        f"{comparable}/{valid} ({comparable / valid:.1%})"
        if valid
        else "0/0 (—)"
    )


def alignment_delta_text(summary: dict[str, Any]) -> str:
    return " / ".join(
        metric_text(summary, "alignment_delta_ms", quantile)
        for quantile in ("p50", "p95", "max")
    )


def _asset_url(prefix: str, relative: PurePosixPath) -> str:
    value = f"{prefix.rstrip('/')}/{relative.as_posix()}"
    return html.escape(quote(value, safe="/-._~"), quote=True)


def render_trajectory_cards(
    bundle: ReviewBundle,
    *,
    asset_prefix: str,
    heading_level: int = 2,
    video_preload: str = "metadata",
) -> str:
    if heading_level not in range(2, 7):
        raise ValueError("heading_level must be between 2 and 6")
    if video_preload not in {"none", "metadata"}:
        raise ValueError("video_preload must be 'none' or 'metadata'")
    summaries: dict[tuple[int, str], dict[str, Any]] = {}
    for item in bundle.summary.get("trajectory_sides", []):
        summaries[(int(item["trajectory_index"]), str(item["side"]))] = item
    clips_by_trajectory: dict[int, list[dict[str, Any]]] = {}
    for clip in bundle.overlays.get("clips", []):
        clips_by_trajectory.setdefault(int(clip["trajectory_index"]), []).append(clip)

    cards: list[str] = []
    heading = f"h{heading_level}"
    for trajectory in bundle.figures.get("trajectories", []):
        index = int(trajectory["trajectory_index"])
        trajectory_id = html.escape(str(trajectory["trajectory_id"]))
        rows: list[str] = []
        for side in ("left", "right"):
            item = summaries.get((index, side))
            if item is None:
                continue
            counts = review_counts(item)
            rows.append(
                f"<tr><td class='{side}'>{SIDE_LABELS[side]}</td>"
                f"<td>{counts['candidate_valid']}</td>"
                f"<td>{counts['baseline_aligned']}</td>"
                f"<td>{counts['comparable']}</td>"
                f"<td>{counts['exact']}</td>"
                f"<td>{counts['interpolated']}</td>"
                f"<td>{counts['nearest']}</td>"
                f"<td>{counts['unmatched']}</td>"
                f"<td>{alignment_delta_text(item)}</td>"
                f"<td>{metric_text(item, 'wrist_distance_mm')}</td>"
                f"<td>{metric_text(item, 'shape_difference_mm')}</td>"
                f"<td>{metric_text(item, 'palm_angle_deg')}</td>"
                f"<td>{metric_text(item, 'hand_scale_ratio')}</td></tr>"
            )

        trajectory_clips = clips_by_trajectory.get(index, [])
        video_cards: list[str] = []
        for clip_index, clip in enumerate(trajectory_clips, start=1):
            relative = safe_relative_path(
                clip["relative_path"], field="overlay relative_path"
            )
            source = _asset_url(asset_prefix, relative)
            video_cards.append(
                "<figure>"
                f"<video controls preload='{video_preload}' src='{source}'></video>"
                f"<figcaption>{clip_label(clip_index, len(trajectory_clips))}</figcaption>"
                "</figure>"
            )
        videos = "".join(video_cards)
        video_content = videos or '<p class="muted">未生成抽样叠加视频。</p>'
        figure_dir = PurePosixPath("figures") / f"trajectory-{index:05d}"
        figure_cards: list[str] = []
        for stem, caption, wide in FIGURE_STEMS:
            source = _asset_url(asset_prefix, figure_dir / f"{stem}.svg")
            class_name = " class='wide'" if wide else ""
            figure_cards.append(
                f"<figure{class_name}><a href='{source}'><img src='{source}' loading='lazy' "
                f"alt='{html.escape(caption, quote=True)}'></a>"
                f"<figcaption>{caption}</figcaption></figure>"
            )
        cards.append(
            f"<section class='trajectory'>"
            f"<{heading}>轨迹 {index:05d}</{heading}>"
            f"<p class='trajectory-id'>轨迹 ID：{trajectory_id}</p>"
            "<div class='table-scroll'><table><thead><tr>"
            "<th>手侧</th><th>派生手部 有效</th><th>原始流已对齐</th>"
            "<th>可比较帧</th><th>精确</th><th>插值</th><th>最近邻</th>"
            "<th>无法对齐</th><th>对齐时间差 P50 / P95 / 最大</th>"
            "<th>腕点距离 P50</th>"
            "<th>手形差异 P50</th><th>掌面法向夹角 P50</th><th>尺度变化 P50</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
            f"<div class='figure-grid'>{''.join(figure_cards)}</div>"
            f"<div class='video-grid'>{video_content}</div>"
            "</section>"
        )
    return "".join(cards)


def build_report(*, output_root: Path) -> Path:
    bundle = load_review_bundle(output_root)
    report_root = safe_report_root(bundle.root)
    data = {
        "dataset_summary": bundle.summary,
        "figures": bundle.figures,
        "overlays": bundle.overlays,
    }
    cards = render_trajectory_cards(bundle, asset_prefix="..")
    counts = review_counts(bundle.summary.get("summary", {}))
    policy = alignment_policy()
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WMData 手部数据评测报告</title><style>{REPORT_CSS}</style></head><body><main>
<header><h1>WMData 手部数据评测报告</h1>
<p class="lede">共 {trajectory_count(bundle)} 条轨迹、{bundle.summary.get('sample_count', 0)} 个按手侧统计的 派生手部/RGB 锚帧；派生手部 有效 {counts['candidate_valid']} 帧，原始流成功对齐 {counts['baseline_aligned']} 帧，可比较 {counts['comparable']} 帧。仅作描述性比较：原始数据是对照基线，不代表真值。</p>
<p>蓝色=左手，橙色=右手；原始数据=虚线/空心，派生手部=实线/实心。以左目 RGB 帧为时间锚：原始高频手部流优先在相邻有效样本间线性插值（跨度不超过 {policy['max_interpolation_gap_ms']:g} 毫秒），边界处使用 {policy['max_nearest_delta_ms']:g} 毫秒内的最近邻。</p>
</header>
{cards}
</main></body></html>"""
    atomic_write_json(report_root / "data.json", data)
    index = report_root / "index.html"
    atomic_write_text(index, page)
    return index
