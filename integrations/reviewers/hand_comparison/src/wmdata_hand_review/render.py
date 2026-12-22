"""Fixed-style static figures built from the canonical comparison table."""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from .artifacts import atomic_write_json
from .fonts import configure_matplotlib_font
from .metrics import HAND_CONNECTIONS
from .presentation import METHOD_LABELS, SIDE_LABELS

PROJECTIONS = ((0, 1, "X", "Y"), (0, 2, "X", "Z"), (1, 2, "Y", "Z"))
METRIC_PANELS = (
    ("wrist_distance_mm", "腕点距离（mm）", 1.0),
    ("shape_difference_mm", "腕点对齐后手形差异（mm）", 1.0),
    ("palm_angle_deg", "掌面法向夹角（°）", 1.0),
    ("hand_scale_ratio", "手部尺度变化（%）", 100.0),
)

def load_style() -> dict[str, Any]:
    path = files("wmdata_hand_review").joinpath("assets/visual-style.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _configure(style: dict[str, Any]) -> None:
    font_family = configure_matplotlib_font()
    plt.rcParams.update({
        "figure.facecolor": style["background"],
        "axes.facecolor": style["background"],
        "axes.edgecolor": style["grid"],
        "axes.labelcolor": style["text"],
        "axes.titlecolor": style["text"],
        "text.color": style["text"],
        "xtick.color": style["text"],
        "ytick.color": style["text"],
        "grid.color": style["grid"],
        "grid.linewidth": 0.6,
        "font.size": 9,
        "font.family": font_family,
        "axes.unicode_minus": False,
        "savefig.facecolor": style["background"],
        # Convert glyphs to paths so downloaded SVG figures do not depend on
        # the browser having a CJK font installed.
        "svg.fonttype": "path",
    })


def _save(fig: plt.Figure, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix, kwargs in ((".svg", {}), (".png", {"dpi": 170})):
        path = stem.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def _time(rows: list[dict[str, Any]]) -> np.ndarray:
    timestamps = np.asarray([row["timestamp_ns"] for row in rows], dtype=np.int64)
    return (timestamps - timestamps.min()).astype(np.float64) / 1e9


def _series(rows: list[dict[str, Any]], field: str, *, vector_index: int | None = None) -> np.ndarray:
    values = np.full(len(rows), np.nan, dtype=np.float64)
    for index, row in enumerate(rows):
        value = row.get(field)
        if value is not None:
            values[index] = float(value if vector_index is None else value[vector_index])
    return values


def _valid_endpoints(x: np.ndarray, y: np.ndarray) -> tuple[int | None, int | None]:
    valid = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    return (None, None) if not len(valid) else (int(valid[0]), int(valid[-1]))


def render_motion_orthogonal(
    rows_by_side: dict[str, list[dict[str, Any]]],
    output_stem: Path,
    style: dict[str, Any],
) -> list[str]:
    sides = [side for side in ("left", "right") if side in rows_by_side]
    fig, axes = plt.subplots(len(sides), 3, figsize=(13.2, 4.15 * len(sides)), squeeze=False)
    for row_index, side in enumerate(sides):
        rows = rows_by_side[side]
        color = style["side"][side]
        for col_index, (axis_x, axis_y, label_x, label_y) in enumerate(PROJECTIONS):
            ax = axes[row_index, col_index]
            all_x: list[np.ndarray] = []
            all_y: list[np.ndarray] = []
            for method in ("baseline", "candidate"):
                method_style = style["method"][method]
                x = _series(rows, f"{method}_wrist_ref", vector_index=axis_x)
                y = _series(rows, f"{method}_wrist_ref", vector_index=axis_y)
                all_x.append(x)
                all_y.append(y)
                ax.plot(
                    x, y, label=METHOD_LABELS[method], color=color,
                    linestyle=method_style["linestyle"],
                    linewidth=method_style["linewidth"], alpha=method_style["alpha"],
                )
                first, last = _valid_endpoints(x, y)
                if first is not None:
                    face = color if method_style["marker_fill"] else style["background"]
                    ax.scatter(x[first], y[first], s=30, marker="o", facecolor=face,
                               edgecolor=color, linewidth=1.2, zorder=4)
                    ax.scatter(x[last], y[last], s=34, marker="s", facecolor=face,
                               edgecolor=color, linewidth=1.2, zorder=4)
            finite_x = np.concatenate([value[np.isfinite(value)] for value in all_x])
            finite_y = np.concatenate([value[np.isfinite(value)] for value in all_y])
            if len(finite_x) and len(finite_y):
                center_x = (finite_x.min() + finite_x.max()) / 2
                center_y = (finite_y.min() + finite_y.max()) / 2
                span = max(float(np.ptp(finite_x)), float(np.ptp(finite_y)), 0.02) * 1.08
                ax.set_xlim(center_x - span / 2, center_x + span / 2)
                ax.set_ylim(center_y - span / 2, center_y + span / 2)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True)
            ax.set_xlabel(f"参考坐标系 {label_x}（m）")
            ax.set_ylabel(f"参考坐标系 {label_y}（m）")
            ax.set_title(f"{SIDE_LABELS[side]}腕点 · {label_x}{label_y}")
            if row_index == 0 and col_index == 0:
                ax.legend(frameon=False, loc="best")
    fig.suptitle("整段腕点轨迹 · 圆点=起点，方块=终点", fontsize=13)
    fig.tight_layout()
    return _save(fig, output_stem)


def _status_codes(rows: list[dict[str, Any]]) -> np.ndarray:
    codes = []
    for row in rows:
        if row.get("candidate_status") != "valid":
            codes.append(2)
        elif row.get("candidate_kind") == "predicted":
            codes.append(1)
        else:
            codes.append(0)
    return np.asarray(codes, dtype=np.int64)


def render_motion_timeline(
    rows_by_side: dict[str, list[dict[str, Any]]],
    output_stem: Path,
    style: dict[str, Any],
) -> list[str]:
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 8.1), sharex=True,
                             gridspec_kw={"height_ratios": [2.0, 2.0, 0.75]})
    for side in ("left", "right"):
        if side not in rows_by_side:
            continue
        rows = rows_by_side[side]
        seconds = _time(rows)
        color = style["side"][side]
        axes[0].plot(seconds, _series(rows, "wrist_distance_mm"), color=color,
                     linewidth=1.3, label=SIDE_LABELS[side])
        for method in ("baseline", "candidate"):
            method_style = style["method"][method]
            axes[1].plot(
                seconds, _series(rows, f"{method}_fluctuation_mm"), color=color,
                linestyle=method_style["linestyle"], linewidth=method_style["linewidth"],
                alpha=method_style["alpha"],
                label=f"{SIDE_LABELS[side]} · {METHOD_LABELS[method]}",
            )
        codes = _status_codes(rows)
        y = 1 if side == "right" else 0
        status_colors = [
            style["status"]["measured"], style["status"]["predicted"], style["status"]["fail"]
        ]
        for code, status_color in enumerate(status_colors):
            mask = codes == code
            axes[2].scatter(seconds[mask], np.full(mask.sum(), y), marker="s", s=8,
                            linewidth=0, color=status_color)
    axes[0].set_ylabel("腕点距离（mm）")
    axes[0].set_title("原始数据与 派生手部 腕点距离")
    axes[1].set_ylabel("局部趋势残差（mm）")
    axes[1].set_title("轨迹波动 · 居中时间窗局部趋势")
    axes[2].set_yticks([0, 1], ["左手", "右手"])
    axes[2].set_ylim(-0.6, 1.6)
    axes[2].set_xlabel("相对轨迹起点时间（秒）")
    axes[2].set_title("派生手部 状态 · 绿色=实测有效，黄色=外推，橙色=缺失")
    for ax in axes[:2]:
        ax.grid(True)
        ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    return _save(fig, output_stem)


def _ecdf(values: Iterable[Any]) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray([float(value) for value in values if value is not None], dtype=np.float64))
    x = x[np.isfinite(x)]
    return x, np.arange(1, len(x) + 1, dtype=np.float64) / len(x) if len(x) else x


def render_difference_distributions(
    rows_by_side: dict[str, list[dict[str, Any]]],
    output_stem: Path,
    style: dict[str, Any],
) -> list[str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0))
    for ax, (field, label, scale) in zip(axes.flat, METRIC_PANELS):
        for side in ("left", "right"):
            if side not in rows_by_side:
                continue
            values = []
            for row in rows_by_side[side]:
                value = row.get(field)
                if value is not None:
                    values.append((float(value) - 1.0) * scale if field == "hand_scale_ratio" else float(value) * scale)
            x, y = _ecdf(values)
            if len(x):
                ax.plot(x, y, color=style["side"][side], linewidth=2.0,
                        label=f"{SIDE_LABELS[side]}（n={len(x)}）")
                median = float(np.median(x))
                ax.axvline(median, color=style["side"][side], linestyle=":", alpha=0.65)
        ax.set_xlabel(label)
        ax.set_ylabel("帧占比（≤ x）")
        ax.set_ylim(0, 1.01)
        ax.grid(True)
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle("帧级直接差异分布 · 竖向点线=中位数", fontsize=13)
    fig.tight_layout()
    return _save(fig, output_stem)


CANONICAL_HAND = np.asarray([
    [0.0, 0.0], [-0.55, 0.45], [-0.85, 0.95], [-1.05, 1.45], [-1.25, 1.90],
    [-0.52, 1.05], [-0.62, 1.75], [-0.68, 2.40], [-0.72, 3.00],
    [0.0, 1.20], [0.0, 2.00], [0.0, 2.75], [0.0, 3.42],
    [0.50, 1.08], [0.59, 1.80], [0.65, 2.46], [0.70, 3.02],
    [0.92, 0.78], [1.10, 1.38], [1.22, 1.92], [1.32, 2.38],
], dtype=np.float64)


def render_joint_difference(
    rows_by_side: dict[str, list[dict[str, Any]]],
    output_stem: Path,
    style: dict[str, Any],
) -> list[str]:
    sides = [side for side in ("left", "right") if side in rows_by_side]
    medians: dict[str, np.ndarray] = {}
    for side in sides:
        arrays = [row["joint_difference_mm"] for row in rows_by_side[side]
                  if row.get("joint_difference_mm") is not None]
        medians[side] = np.median(np.asarray(arrays, dtype=np.float64), axis=0) if arrays else np.full(21, np.nan)
    finite = np.concatenate([values[np.isfinite(values)] for values in medians.values()])
    vmax = float(np.quantile(finite, 0.95)) if len(finite) else 1.0
    vmax = max(vmax, 1e-6)
    fig, axes = plt.subplots(1, len(sides), figsize=(5.8 * len(sides), 6.4), squeeze=False)
    last = None
    for index, side in enumerate(sides):
        ax = axes[0, index]
        coords = CANONICAL_HAND.copy()
        if side == "left":
            coords[:, 0] *= -1
        for a, b in HAND_CONNECTIONS:
            ax.plot(coords[[a, b], 0], coords[[a, b], 1], color=style["grid"], linewidth=3, zorder=1)
        last = ax.scatter(coords[:, 0], coords[:, 1], c=medians[side], cmap="viridis",
                          vmin=0, vmax=vmax, s=115, edgecolor="white", linewidth=0.8, zorder=2)
        for joint, (x, y) in enumerate(coords):
            ax.text(x, y, str(joint), ha="center", va="center", fontsize=7,
                    color="white" if medians[side][joint] > vmax * 0.48 else "black", zorder=3)
        ax.set_title(f"{SIDE_LABELS[side]} · 各关节中位数")
        ax.set_aspect("equal")
        ax.axis("off")
    if last is not None:
        fig.colorbar(
            last,
            ax=list(axes.flat),
            label="原始数据与 派生手部 距离（mm）",
            shrink=0.78,
        )
    fig.suptitle("逐关节直接差异 · 关节 0 为腕点", fontsize=13)
    return _save(fig, output_stem)


def render_review(*, comparison_path: Path, output_root: Path) -> dict[str, Any]:
    style = load_style()
    _configure(style)
    rows = pq.read_table(comparison_path).to_pylist()
    grouped: dict[tuple[int, str], dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        key = (int(row["trajectory_index"]), str(row["trajectory_id"]))
        grouped.setdefault(key, {}).setdefault(str(row["side"]), []).append(row)
    artifacts = []
    for (trajectory_index, trajectory_id), rows_by_side in sorted(grouped.items()):
        for side_rows in rows_by_side.values():
            side_rows.sort(key=lambda row: int(row["timestamp_ns"]))
        directory = output_root / "figures" / f"trajectory-{trajectory_index:05d}"
        outputs = {
            "motion_orthogonal": render_motion_orthogonal(rows_by_side, directory / "motion-orthogonal", style),
            "motion_timeline": render_motion_timeline(rows_by_side, directory / "motion-timeline", style),
            "difference_distributions": render_difference_distributions(
                rows_by_side, directory / "difference-distributions", style
            ),
            "joint_difference": render_joint_difference(rows_by_side, directory / "joint-difference", style),
        }
        resolved_root = output_root.expanduser().resolve()
        relative_outputs = {
            name: [
                Path(value).expanduser().resolve().relative_to(resolved_root).as_posix()
                for value in values
            ]
            for name, values in outputs.items()
        }
        artifacts.append({
            "trajectory_index": trajectory_index,
            "trajectory_id": trajectory_id,
            "outputs": relative_outputs,
        })
    manifest = {"format_version": 1, "trajectories": artifacts}
    atomic_write_json(output_root / "figure_manifest.json", manifest)
    return manifest
