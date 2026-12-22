"""Assemble multiple completed review bundles into one Chinese HTML page."""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import __version__
from .artifacts import (
    SAFE_IDENTIFIER,
    atomic_write_json,
    atomic_write_text,
    contained_file,
    read_json_object,
    safe_relative_path,
    safe_report_root,
    sha256_file,
)
from .metrics import alignment_policy
from .report import (
    REPORT_CSS,
    ReviewBundle,
    coverage_text,
    load_review_bundle,
    metric_text,
    render_trajectory_cards,
    review_counts,
    trajectory_count,
)

DEFAULT_TITLE = "WMData 手部数据集合评测报告"
COLLECTION_FIELDS = {"format_version", "title", "items"}
ITEM_FIELDS = {"id", "label", "review_path"}


@dataclass(frozen=True)
class CollectionItem:
    item_id: str
    label: str
    review_path: PurePosixPath
    bundle: ReviewBundle


def _same_as_or_below(path: Path, ancestor: Path) -> bool:
    if not ancestor.exists():
        return False
    return any(os.path.samefile(candidate, ancestor) for candidate in (path, *path.parents))


def _item_summary(item: CollectionItem) -> dict[str, Any]:
    aggregate = item.bundle.summary.get("summary", {})
    metrics = aggregate.get("metrics", {})
    counts = review_counts(aggregate)
    return {
        "id": item.item_id,
        "label": item.label,
        "review_path": item.review_path.as_posix(),
        "trajectory_count": trajectory_count(item.bundle),
        "sample_count": int(item.bundle.summary.get("sample_count", 0)),
        "coverage": aggregate.get("coverage", {}),
        "counts": counts,
        "alignment_method_candidate_valid": aggregate.get(
            "alignment_method_candidate_valid", {}
        ),
        "metrics": {
            field: {
                quantile: metrics.get(field, {}).get(quantile)
                for quantile in ("p50", "p95")
            }
            for field in (
                "wrist_distance_mm",
                "shape_difference_mm",
                "palm_angle_deg",
                "hand_scale_ratio",
            )
        },
    }


def _artifact_digests(item: CollectionItem) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": item.item_id,
        "review_path": item.review_path.as_posix(),
    }
    for name in (
        "dataset_summary.json",
        "figure_manifest.json",
        "overlay_manifest.json",
        "receipt.json",
    ):
        path = contained_file(
            item.bundle.root,
            PurePosixPath(name),
            field=f"collection receipt artifact {name}",
            required=False,
        )
        result[name] = sha256_file(path) if path is not None else None
    return result


def _load_collection(
    *, manifest_path: Path, output_root: Path
) -> tuple[dict[str, Any], list[CollectionItem]]:
    manifest = read_json_object(manifest_path)
    unknown_manifest_fields = set(manifest) - COLLECTION_FIELDS
    if unknown_manifest_fields:
        raise ValueError(
            f"collection manifest has unsupported fields: {sorted(unknown_manifest_fields)}"
        )
    version = manifest.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        raise ValueError("collection manifest format_version must be 1")
    rows = manifest.get("items")
    if not isinstance(rows, list) or not rows:
        raise ValueError("collection manifest items must be a non-empty list")

    root = output_root.resolve(strict=True)
    report_root = root / "report"
    seen_ids: set[str] = set()
    seen_roots: set[tuple[int, int]] = set()
    items: list[CollectionItem] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise TypeError(f"collection item {index} must be an object")
        unknown_item_fields = set(row) - ITEM_FIELDS
        if unknown_item_fields:
            raise ValueError(
                f"collection item {index} has unsupported fields: "
                f"{sorted(unknown_item_fields)}"
            )
        missing = {"id", "review_path"} - set(row)
        if missing:
            raise ValueError(f"collection item {index} is missing {sorted(missing)}")
        if not isinstance(row["id"], str):
            raise TypeError(f"collection item {index} id must be a string")
        if not isinstance(row["review_path"], str):
            raise TypeError(f"collection item {index} review_path must be a string")
        item_id = row["id"]
        if not SAFE_IDENTIFIER.fullmatch(item_id):
            raise ValueError(
                f"collection item {index} id must contain only letters, digits, '.', '_', or '-'"
            )
        if item_id in seen_ids:
            raise ValueError(f"duplicate collection item id: {item_id}")
        seen_ids.add(item_id)

        review_path = safe_relative_path(
            row["review_path"], field=f"collection item {item_id} review_path"
        )
        if review_path.parts[0].casefold() == "report":
            raise ValueError("collection review_path must not use the reserved report directory")
        unresolved = root.joinpath(*review_path.parts)
        try:
            review_root = unresolved.resolve(strict=True)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"collection item {item_id} review bundle is missing: {unresolved}"
            ) from exc
        if (
            review_root == root
            or not review_root.is_relative_to(root)
            or _same_as_or_below(review_root, report_root)
        ):
            raise ValueError(f"collection item {item_id} review_path escapes the output root")
        review_stat = review_root.stat()
        review_identity = (review_stat.st_dev, review_stat.st_ino)
        if review_identity in seen_roots:
            raise ValueError(f"duplicate collection review bundle: {review_path}")
        seen_roots.add(review_identity)
        label_value = row.get("label")
        if "label" in row and not isinstance(label_value, str):
            raise TypeError(f"collection item {item_id} label must be a string")
        label = label_value.strip() if isinstance(label_value, str) else f"数据 {index:02d}"
        if not label:
            raise ValueError(f"collection item {item_id} label must not be empty")
        try:
            bundle = load_review_bundle(review_root)
        except Exception as exc:
            raise ValueError(
                f"collection item {item_id} is not a complete review bundle: {exc}"
            ) from exc
        items.append(CollectionItem(item_id, label, review_path, bundle))
    return manifest, items


def _relative_prefix(report_root: Path, bundle_root: Path) -> str:
    value = os.path.relpath(bundle_root, report_root)
    if os.sep != "/":
        value = value.replace(os.sep, "/")
    return value


def build_collection_report(*, manifest_path: Path, output_root: Path) -> Path:
    manifest_path = manifest_path.expanduser().resolve(strict=True)
    output_root = output_root.expanduser().resolve(strict=True)
    if not output_root.is_dir():
        raise NotADirectoryError(f"collection output root is not a directory: {output_root}")
    report_root = safe_report_root(output_root)
    if _same_as_or_below(manifest_path, report_root):
        raise ValueError("collection manifest must be outside the report directory")
    manifest, items = _load_collection(
        manifest_path=manifest_path,
        output_root=output_root,
    )
    title_value = manifest.get("title", DEFAULT_TITLE)
    if not isinstance(title_value, str) or not title_value.strip():
        raise ValueError("collection manifest title must be a non-empty string")
    title = title_value.strip()

    summary_rows: list[str] = []
    navigation: list[str] = []
    cards: list[str] = []
    for position, item in enumerate(items, start=1):
        aggregate = item.bundle.summary.get("summary", {})
        counts = review_counts(aggregate)
        escaped_id = html.escape(item.item_id, quote=True)
        escaped_label = html.escape(item.label)
        summary_rows.append(
            f"<tr><td><a href='#{escaped_id}'>{escaped_label}</a></td>"
            f"<td><code>{escaped_id}</code></td>"
            f"<td>{trajectory_count(item.bundle)}</td>"
            f"<td>{int(item.bundle.summary.get('sample_count', 0))}</td>"
            f"<td>{counts['candidate_valid']}</td>"
            f"<td>{counts['baseline_aligned']}</td>"
            f"<td>{coverage_text(item.bundle.summary)}</td>"
            f"<td>{metric_text(aggregate, 'wrist_distance_mm')}</td>"
            f"<td>{metric_text(aggregate, 'shape_difference_mm')}</td>"
            f"<td>{metric_text(aggregate, 'palm_angle_deg')}</td>"
            f"<td>{metric_text(aggregate, 'hand_scale_ratio')}</td></tr>"
        )
        navigation.append(f"<a href='#{escaped_id}'>{escaped_label}</a>")
        asset_prefix = _relative_prefix(report_root, item.bundle.root)
        trajectories = render_trajectory_cards(
            item.bundle,
            asset_prefix=asset_prefix,
            heading_level=3,
            video_preload="none",
        )
        sample_count = int(item.bundle.summary.get("sample_count", 0))
        description = (
            f"数据标识：<code>{escaped_id}</code>；"
            f"共 {sample_count} 个按手侧统计的 派生手部/RGB 锚帧；"
            "仅显示本条数据自己的统计，不与其他数据再次求平均。"
        )
        cards.append(
            f"<details class='dataset-card' id='{escaped_id}' open>"
            f"<summary>数据 {position:02d}/{len(items):02d} · {escaped_label}"
            f"<span class='count-chip'>{trajectory_count(item.bundle)} 条轨迹</span></summary>"
            "<div class='dataset-body'>"
            f"<p class='muted'>{description}</p>"
            f"{trajectories}</div></details>"
        )

    total_trajectories = sum(trajectory_count(item.bundle) for item in items)
    total_samples = sum(int(item.bundle.summary.get("sample_count", 0)) for item in items)
    total_candidate_valid = sum(
        review_counts(item.bundle.summary.get("summary", {}))["candidate_valid"]
        for item in items
    )
    total_baseline_aligned = sum(
        review_counts(item.bundle.summary.get("summary", {}))["baseline_aligned"]
        for item in items
    )
    total_comparable = sum(
        review_counts(item.bundle.summary.get("summary", {}))["comparable"]
        for item in items
    )
    escaped_title = html.escape(title)
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escaped_title}</title><style>{REPORT_CSS}</style></head><body><main>
<header><h1>{escaped_title}</h1>
<p class="lede">统一汇总 {len(items)} 条数据、{total_trajectories} 条轨迹、{total_samples} 个按手侧统计的 派生手部/RGB 锚帧；派生手部 有效 {total_candidate_valid} 帧，原始流成功对齐 {total_baseline_aligned} 帧，可比较 {total_comparable} 帧。仅作描述性比较：原始数据是对照基线，不代表真值。</p>
<p>顶部表格并排展示每条数据自身的统计；不会对不同数据的中位数再次求平均。</p>
</header>
<div class="table-scroll"><table class="summary-table"><thead><tr>
<th>数据</th><th>标识</th><th>轨迹</th><th>按手侧统计的锚帧</th>
<th>派生手部 有效</th><th>原始流已对齐</th><th>可比较帧 / 派生手部 有效</th>
<th>腕点距离 P50</th><th>手形差异 P50</th><th>掌面法向夹角 P50</th><th>尺度变化 P50</th>
</tr></thead><tbody>{''.join(summary_rows)}</tbody></table></div>
<nav class="dataset-nav" aria-label="数据导航">{''.join(navigation)}</nav>
{''.join(cards)}
</main></body></html>"""

    data = {
        "format_version": 1,
        "title": title,
        "item_count": len(items),
        "trajectory_count": total_trajectories,
        "sample_count": total_samples,
        "alignment": alignment_policy(),
        "counts": {
            "candidate_valid": total_candidate_valid,
            "baseline_aligned": total_baseline_aligned,
            "comparable": total_comparable,
        },
        "items": [_item_summary(item) for item in items],
    }
    receipt = {
        "format_version": 1,
        "tool": "wmdata-hand-review",
        "tool_version": __version__,
        "manifest_digest_sha256": sha256_file(manifest_path),
        "alignment": alignment_policy(),
        "item_count": len(items),
        "items": [_artifact_digests(item) for item in items],
    }
    atomic_write_json(report_root / "data.json", data)
    atomic_write_json(report_root / "receipt.json", receipt)
    index = report_root / "index.html"
    atomic_write_text(index, page)
    return index
