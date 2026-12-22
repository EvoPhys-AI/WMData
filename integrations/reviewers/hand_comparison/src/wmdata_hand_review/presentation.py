"""Chinese-only presentation labels for the hand-review workflow."""

from __future__ import annotations

SIDE_LABELS = {"left": "左手", "right": "右手"}
METHOD_LABELS = {"baseline": "原始数据", "candidate": "派生手部"}
KIND_LABELS = {
    "measured": "实测",
    "predicted": "外推",
    "missing": "缺失",
    "valid": "有效",
    "fail": "失败",
    "unknown": "未知",
}

ALIGNMENT_LABELS = {
    "exact": "精确对齐",
    "interpolated": "线性插值",
    "nearest": "最近邻",
    "unmatched": "未对齐",
}

ALIGNMENT_FAILURE_LABELS = {
    "no_baseline_samples": "没有原始样本",
    "invalid_exact_sample": "同刻原始样本无效",
    "invalid_bracket": "相邻原始样本含无效帧",
    "bracket_gap_exceeded": "相邻原始样本间隔过大",
    "nearest_too_far": "最近原始样本超出时间上限",
    "unknown": "原因未知",
}


def alignment_label(method: object, failure_reason: object = None) -> str:
    """Return a stable Chinese label for one baseline-alignment result."""

    method_key = str(method or "unmatched")
    label = ALIGNMENT_LABELS.get(method_key, ALIGNMENT_LABELS["unmatched"])
    if method_key != "unmatched":
        return label
    reason_key = str(failure_reason or "unknown")
    reason = ALIGNMENT_FAILURE_LABELS.get(reason_key, ALIGNMENT_FAILURE_LABELS["unknown"])
    return f"{label}：{reason}"


def clip_label(index: int, total: int) -> str:
    """Return the only user-facing label for a sampled clip."""

    if not 1 <= index <= total:
        raise ValueError("clip index must be within the clip count")
    return f"抽样片段 {index:02d}/{total:02d}"
