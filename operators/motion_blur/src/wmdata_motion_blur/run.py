#!/usr/bin/env python3
"""Frozen pose gate -> existing detector -> new Dataset with motion-blur v2 labels.

Only ``detect`` imports the bundled original video_preprocess detector.
Run evidence is kept outside both the immutable input and output Dataset.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_standard import dataset_output, validate_dataset
from wmdata_standard.contracts import central_registry_root

if __package__:
    from .validate import (
        CONTENT_TYPE, METHOD_ID, MODALITY, SCHEMA_ID, validate_motion_blur_dataset,
    )
else:
    from validate import (
        CONTENT_TYPE, METHOD_ID, MODALITY, SCHEMA_ID, validate_motion_blur_dataset,
    )


POSE_CONFIG = {
    "threshold_deg_s": 90.0,
    "smoothing_window_frames": 5,
    "minimum_contiguous_duration_s": 0.2,
    "padding_each_side_s": 0.5,
}
# These are the published 2026-08-18 detector settings, not downstream fields.
FROZEN_VISUAL = {
    "quality_drop_min": 0.02, "laplacian_ratio_max": 0.60,
    "tenengrad_ratio_max": 0.90, "minimum_evidence_duration_s": 0.05,
    "sharpness_resize_short_edge": 180,
}
FROZEN_TEMPORAL = {
    "baseline_window_s": 8.0, "baseline_guard_s": 0.25,
    "minimum_mad_scale": 0.01,
}
FROZEN_FALLBACK = {
    "enabled": True, "quality_drop_margin": 0.005,
    "minimum_duration_margin_frames": 1.0,
}
FROZEN_MODELS = {
    "encoder": "ad2022e59b1040d5bab24f9325c10d0215956a2061248a36c15edaec3e60fcd1",
    "regressor": "d2c370bf889359cd759112aace2dad00b0509f0349f26bea347a5ff3450233fc",
}


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode() + b"\n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def outside(base: Path, *paths: Path) -> None:
    for path in paths:
        resolved = path.resolve()
        if resolved.is_relative_to(base) or base.is_relative_to(resolved):
            raise ValueError(f"output/evidence must be outside and disjoint from the Base: {path}")


def local_file(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if (path.is_absolute() or ".." in path.parts or not path.parts
            or path.as_posix() != relative):
        raise ValueError(f"unsafe relative path: {relative!r}")
    target = root / relative
    if not target.resolve().is_relative_to(root) or not target.is_file():
        raise ValueError(f"missing or escaping input file: {target}")
    return target


def install(path: Path, data: bytes, scratch: Path) -> None:
    """Never replace existing evidence; leave interrupted temporary files intact."""
    if path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"existing artifact conflicts with this run: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=scratch, prefix="write-", suffix=".incomplete",
                                     delete=False) as handle:
        handle.write(data)
        temporary = Path(handle.name)
    # One writer per output root; scratch and final paths must share a filesystem.
    temporary.rename(path)


def producer_version() -> str:
    folder = Path(__file__).resolve().parent
    inputs = {name: sha256(folder / name) for name in ("run.py", "validate.py")}
    inputs["dataset_output.py"] = sha256(Path(dataset_output.__file__))
    inputs[SCHEMA_ID] = sha256(central_registry_root() / "schemas" / f"{SCHEMA_ID}.json")
    return "sha256:" + digest(inputs)


def frozen_pose_candidates(poses: list[list[float]], timestamps_s: np.ndarray,
                           duration_s: float) -> list[dict[str, float]]:
    """Numpy equivalent of the frozen video_preprocess.motion_blur.pose helper."""
    times = np.asarray(timestamps_s, dtype=np.float64)
    values = np.asarray(poses, dtype=np.float64)
    if (times.ndim != 1 or times.size < 2 or values.shape != (times.size, 9)
            or not np.all(np.isfinite(values)) or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)):
        raise ValueError("pose9 and strictly increasing finite timestamps are required")
    x, y = values[:, 3:6], values[:, 6:9]
    rotation = np.stack((x, y, np.cross(x, y)), axis=2)
    if not np.allclose(np.swapaxes(rotation, 1, 2) @ rotation, np.eye(3), atol=1e-4):
        raise ValueError("pose9 axes must be orthonormal")
    relative = np.swapaxes(rotation[:-1], 1, 2) @ rotation[1:]
    angles = np.degrees(np.arccos(np.clip(
        (np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    speeds = np.empty(times.size)
    speeds[1:] = angles / np.diff(times)
    speeds[0] = speeds[1]
    smoothed = np.array([np.median(speeds[max(0, i - 2):i + 3])
                         for i in range(times.size)])
    typical = float(np.median(np.diff(times)))
    ends = np.concatenate((times[1:], [times[-1] + typical]))
    runs, start = [], None
    for i, active in enumerate(smoothed >= 90.0):
        separated = i > 0 and times[i] - times[i - 1] > max(0.2, 3 * typical)
        if active and (start is None or separated):
            if start is not None:
                runs.append((start, i - 1))
            start = i
        elif not active and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, times.size - 1))
    intervals = []
    for first, last in runs:
        if ends[last] - times[first] + 1e-9 < 0.2:
            continue
        peak = first + int(np.argmax(smoothed[first:last + 1]))
        interval = {"start_s": max(0.0, float(times[first] - 0.5)),
                    "end_s": min(duration_s, float(ends[last] + 0.5)),
                    "peak_time_s": float(times[peak]),
                    "peak_speed_deg_s": float(smoothed[peak])}
        if interval["end_s"] <= interval["start_s"]:
            continue
        if intervals and interval["start_s"] <= intervals[-1]["end_s"]:
            previous = intervals[-1]
            previous["end_s"] = max(previous["end_s"], interval["end_s"])
            if interval["peak_speed_deg_s"] > previous["peak_speed_deg_s"]:
                previous.update({k: interval[k] for k in ("peak_time_s", "peak_speed_deg_s")})
        else:
            intervals.append(interval)
    return intervals


def inventory(base: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    check = validate_dataset(base, deep=False)
    if not check.ok:
        raise ValueError("invalid Base: " + "; ".join(check.errors[:8]))
    manifest = read_json(base / "dataset.json")
    tables = {name: pq.read_table(base / "meta" / f"{name}.parquet").to_pylist()
              for name in ("streams", "files", "extents")}
    files = {row["file_id"]: row for row in tables["files"]}
    snapshots = {"dataset.json": sha256(base / "dataset.json")}
    for folder in ("meta", "extensions"):
        for path in sorted((base / folder).rglob("*")):
            if path.is_file():
                snapshots[path.relative_to(base).as_posix()] = sha256(path)

    def verify_file(row: dict[str, Any]) -> None:
        relative = row["relative_path"]
        if relative in snapshots:
            return
        path = local_file(base, relative)
        value = sha256(path)
        if row["checksum"] != "sha256:" + value or row["byte_size"] != path.stat().st_size:
            raise ValueError(f"Base input checksum/size mismatch: {relative}")
        snapshots[relative] = value

    items, bindings, video_paths = [], set(), set()
    for rgb in sorted((r for r in tables["streams"] if r["schema_id"] == "rgb/frames@v1"),
                      key=lambda r: r["stream_id"]):
        binding = (rgb["trajectory_index"], rgb["camera_frame_id"], rgb["pixel_domain_id"])
        if binding in bindings:
            raise ValueError("RGB binding is not unique")
        bindings.add(binding)
        selected = [e for e in tables["extents"] if e["stream_id"] == rgb["stream_id"]]
        if len(selected) != 1:
            raise ValueError("supported scope: exactly one complete video Extent per RGB")
        extent = selected[0]
        video = files[extent["file_id"]]
        if (video["content_type"] != "rgb_video" or extent["logical_sample_start"] != 0
                or extent["logical_sample_count"] != rgb["sample_count"]
                or not extent["video_frame_pts"]
                or extent["video_pts_start"] != extent["video_frame_pts"][0]):
            raise ValueError("supported scope: complete RGB video with an exact first-frame PTS locator")
        if video["relative_path"] in video_paths:
            raise ValueError("shared video objects are outside this producer's scope")
        video_paths.add(video["relative_path"])
        verify_file(video)
        ns = np.array(extent["video_timestamp_ns"], dtype=np.int64)
        time_base = Fraction(video["video_time_base_num"], video["video_time_base_den"])
        # Match PyAV/video_io exactly: rational multiplication before float
        # conversion. float(ticks) * float(time_base) can move a bisect boundary.
        pts = np.array([float(tick * time_base) for tick in extent["video_frame_pts"]])
        first_pts_s = float(pts[0])
        # video_preprocess.video_io reports decoded PTS relative to the first
        # decoded frame, even when the container's first PTS is nonzero.
        pts -= pts[0]
        if (ns.size < 2 or ns.size != rgb["sample_count"] or np.any(np.diff(ns) <= 0)
                or pts.size != ns.size or not np.all(np.isfinite(pts)) or np.any(np.diff(pts) <= 0)):
            raise ValueError("RGB requires at least two strictly increasing full-video timestamps")
        rgb_seconds = (ns - ns[0]).astype(np.float64) / 1e9
        poses = [row for row in tables["streams"]
                 if row["schema_id"] == "camera_pose/pose9@v1"
                 and row["trajectory_index"] == rgb["trajectory_index"]
                 and row.get("camera_frame_id") == rgb["camera_frame_id"]]
        if len(poses) != 1:
            raise ValueError("RGB requires one same-camera pose Stream")
        pose = poses[0]
        parts, count = [], 0
        for part in sorted((e for e in tables["extents"] if e["stream_id"] == pose["stream_id"]),
                           key=lambda e: e["logical_sample_start"]):
            row = files[part["file_id"]]
            if row["content_type"] != "camera_pose" or part["logical_sample_start"] != count:
                raise ValueError("pose requires contiguous whole Parquet row groups")
            verify_file(row)
            table = pq.ParquetFile(base / row["relative_path"]).read_row_group(part["row_group_id"])
            if table.num_rows != part["logical_sample_count"]:
                raise ValueError("pose Extent count mismatch")
            parts.append(table)
            count += table.num_rows
        if not parts or count != pose["sample_count"]:
            raise ValueError("incomplete pose Stream")
        pose_table = pa.concat_tables(parts).to_pydict()
        if not set(pose_table["status"]).issubset({"valid", "fail"}):
            raise ValueError("pose status must be valid or fail")
        pose_ns = np.array(pose_table["timestamp_ns"], dtype=np.int64)
        if pose_ns.size < 2 or np.any(np.diff(pose_ns) <= 0):
            raise ValueError("pose requires at least two strictly increasing timestamps")
        duration = float(pts[-1] + np.median(np.diff(pts)))
        canonical_duration = float(rgb_seconds[-1] + np.median(np.diff(rgb_seconds)))
        valid = np.asarray(pose_table["status"]) == "valid"
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        candidates, coverage = [], []
        for begin, end in zip(edges[::2], edges[1::2]):
            # Keep the original row boundaries: removing failed rows first
            # would calculate velocities and median windows across failures.
            if end - begin < 2:
                continue
            segment_ns = pose_ns[begin:end]
            covered_first = int(np.searchsorted(ns, segment_ns[0], side="left"))
            covered_stop = int(np.searchsorted(ns, segment_ns[-1], side="right"))
            if covered_first >= covered_stop:
                continue
            coverage.append({"start_timestamp_ns": int(segment_ns[0]), "end_timestamp_ns": int(segment_ns[-1]),
                             "rgb_frame_start": covered_first, "rgb_frame_stop": covered_stop})
            intervals = frozen_pose_candidates(
                pose_table["pose9"][begin:end], (segment_ns - ns[0]) / 1e9, canonical_duration)
            for interval in intervals:
                # Canonical time selects RGB members; PTS is only their locator.
                first, stop = np.searchsorted(rgb_seconds, [interval["start_s"], interval["end_s"]])
                # Padding must never cross a valid segment's actual endpoints.
                first, stop = max(int(first), covered_first), min(int(stop), covered_stop)
                if first >= stop:
                    continue
                candidates.append({
                    **interval,
                    "start_s": float(pts[first]),
                    "end_s": float(pts[stop]) if stop < pts.size else duration,
                    "peak_time_s": float(np.interp(interval["peak_time_s"], rgb_seconds, pts)),
                    "canonical_interval_s": interval,
                })
        if not coverage:
            raise ValueError("pose timestamps do not overlap the RGB timeline in any usable valid segment")
        token = digest(rgb["stream_id"])[:24]
        candidates = [{"candidate_id": f"{token}-{i:04d}", **candidate}
                      for i, candidate in enumerate(candidates)]
        items.append({"rgb": rgb, "pose": pose, "timestamp_ns": ns.tolist(),
                      "video_pts_s": pts.tolist(), "first_frame_pts_s": first_pts_s, "duration_s": duration,
                      "pose_coverage": {"start_timestamp_ns": coverage[0]["start_timestamp_ns"],
                                        "end_timestamp_ns": coverage[-1]["end_timestamp_ns"],
                                        "rgb_frame_start": coverage[0]["rgb_frame_start"],
                                        "rgb_frame_stop": coverage[-1]["rgb_frame_stop"],
                                        "segments": coverage, "invalid_pose_sample_count": int((~valid).sum()),
                                        "covered_rgb_frame_count": sum(c["rgb_frame_stop"] - c["rgb_frame_start"] for c in coverage)},
                      "relative_path": video["relative_path"], "candidates": candidates})
    if not items:
        raise ValueError("Base has no RGB Streams")
    binding = {"root": str(base), "dataset_id": manifest["dataset_id"],
               "dataset_version": manifest["dataset_version"], "sha256": digest(snapshots)}
    return binding, items


def candidate_document(base: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    binding, items = inventory(base)
    videos, audit = [], []
    for item in items:
        entry = {"relative_path": item["relative_path"], "head_pose_available": True,
                 "rgb_stream_id": item["rgb"]["stream_id"],
                 "pose_stream_id": item["pose"]["stream_id"],
                 "trajectory_index": item["rgb"]["trajectory_index"],
                 "candidates": item["candidates"]}
        if item["candidates"]:
            videos.append(entry)
        audit.append({**entry, "rgb_frame_count": len(item["timestamp_ns"]), "pose_coverage": item["pose_coverage"]})
    return {"schema_version": 1, "method": METHOD_ID, "pose_config": POSE_CONFIG,
            "base_input": binding, "producer_code_version": producer_version(),
            "videos": videos, "inventory": audit}, items


def prepare(base: Path, output: Path) -> dict[str, Any]:
    base, output = base.resolve(), output.resolve()
    outside(base, output)
    document, _ = candidate_document(base)
    install(output, canonical(document), output.parent)
    return {"output": str(output), "rgb_streams": len(document["inventory"]),
            "candidate_videos": len(document["videos"])}


def load_candidates(base: Path, path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    document = read_json(path)
    expected, items = candidate_document(base)
    if document != expected:
        raise ValueError("candidate report does not match current Base inputs/producer")
    return document, items


def labels_for_video(item: dict[str, Any], report: dict[str, Any] | None) -> list[str]:
    pts = np.array(item["video_pts_s"])
    labels = np.full(pts.size, "unknown", dtype=object)
    # The pose gate is the first stage of the method. A covered frame that
    # does not trigger it has a negative result, even without visual scoring.
    covered = np.zeros(pts.size, dtype=bool)
    for segment in item["pose_coverage"]["segments"]:
        covered[segment["rgb_frame_start"]:segment["rgb_frame_stop"]] = True
    labels[covered] = "false"
    if not item["candidates"]:
        if report is not None:
            raise ValueError("unexpected detector result for a video with no candidate")
        return labels.tolist()
    if (not isinstance(report, dict) or report.get("relative_path") != item["relative_path"]
            or report.get("motion_blur_status") not in
            {"detected", "not_detected"} or report.get("unknown_reason") is not None):
        raise ValueError("candidate video is missing a successful detector result")
    first_pts = report.get("first_frame_pts_s")
    if (type(first_pts) not in (int, float) or not np.isfinite(first_pts)
            or abs(first_pts - item["first_frame_pts_s"]) > 1e-6):
        raise ValueError("detector first decoded PTS does not match the complete-video Extent")
    trace = report.get("quality_trace") or {}
    decoded = np.asarray(trace.get("frame_timestamps_s", []), dtype=np.float64)
    ends = np.asarray(trace.get("frame_end_timestamps_s", []), dtype=np.float64)
    if (decoded.shape != pts.shape or ends.shape != pts.shape
            or not np.all(np.isfinite(decoded)) or not np.all(np.isfinite(ends))
            or np.any(np.diff(decoded) <= 0) or np.any(ends <= decoded)
            or np.any(ends[:-1] > decoded[1:] + 1e-6)
            or ends[-1] > item["duration_s"] + max(1e-6, float(np.median(np.diff(pts))))
            or np.max(np.abs(decoded - pts)) > 1e-6):
        raise ValueError("detector frame count/PTS/end timestamps do not match the RGB video")
    decisions = report.get("decisions")
    if not isinstance(decisions, list) or len(decisions) != len(item["candidates"]):
        raise ValueError("missing/extra detector candidate decisions")
    expected = {c["candidate_id"]: c for c in item["candidates"]}
    seen, accepted_any = set(), False
    for decision in decisions:
        candidate = decision.get("candidate", {})
        key = candidate.get("candidate_id")
        if key not in expected or key in seen or any(
                candidate.get(k) != expected[key][k] for k in ("start_s", "end_s")):
            raise ValueError("detector candidate identity/range mismatch")
        seen.add(key)
        accepted = decision.get("accepted")
        if type(accepted) is not bool or decision.get("error") or decision.get("status", "complete") != "complete":
            raise ValueError("detector candidate did not complete successfully")
        start, end = candidate["start_s"], candidate["end_s"]
        evaluated = (pts >= start) & (pts < end)
        actual_evaluated = (decoded >= start) & (decoded < end)
        if np.any(evaluated & ~covered):
            raise ValueError("detector candidate extends outside valid pose coverage")
        if not np.array_equal(evaluated, actual_evaluated):
            raise ValueError("detector candidate frame membership differs from the prepared RGB range")
        if not evaluated.any() or decision.get("interval_summary", {}).get("frame_count") != int(evaluated.sum()):
            raise ValueError("detector candidate evaluation coverage mismatch")
        evidence = decision.get("evidence")
        segments = evidence.get("segments", [evidence]) if isinstance(evidence, dict) else []
        if not accepted:
            if evidence not in (None, {}) and any(s.get("end_s", 0) > s.get("start_s", 0) for s in segments):
                raise ValueError("rejected candidate contains accepted evidence")
            labels[evaluated] = "false"
            continue
        if not segments:
            raise ValueError("accepted candidate has no evidence")
        true_mask = np.zeros(pts.size, dtype=bool)
        for segment in segments:
            lower, upper = segment.get("start_s"), segment.get("end_s")
            if (type(lower) not in (int, float) or type(upper) not in (int, float)
                    or not np.isfinite([lower, upper]).all() or lower < start - 1e-6
                    or upper <= lower or upper > float(ends[evaluated][-1]) + 1e-6):
                raise ValueError("accepted evidence range is invalid/outside the candidate")
            # Evidence boundaries are produced on the actual decoded trace;
            # map its frame indices, not a second floating-point time array.
            mask = (decoded >= lower) & (decoded < upper)
            if not mask.any() or np.any(mask & ~actual_evaluated):
                raise ValueError("accepted evidence includes unevaluated frames")
            true_mask |= mask
        labels[evaluated] = "false"
        labels[true_mask] = "true"
        accepted_any = True
    if (report["motion_blur_status"] == "detected") != accepted_any:
        raise ValueError("detector video status disagrees with candidate decisions")
    return labels.tolist()


def label_summary(item: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Explain decisions outside the Dataset; non-unknown is not visual coverage."""
    values = np.asarray(labels)
    pts = np.asarray(item["video_pts_s"])
    evaluated = np.zeros(pts.size, dtype=bool)
    for candidate in item["candidates"]:
        evaluated |= (pts >= candidate["start_s"]) & (pts < candidate["end_s"])
    unknown = values == "unknown"
    edges = np.flatnonzero(np.diff(np.r_[False, unknown, False]))
    coverage = item["pose_coverage"]["segments"]
    reasons = {"before_pose_coverage": 0, "after_pose_coverage": 0, "pose_coverage_gap": 0}
    ranges = []
    for start, stop in zip(edges[::2], edges[1::2]):
        reason = ("before_pose_coverage" if stop <= coverage[0]["rgb_frame_start"] else
                  "after_pose_coverage" if start >= coverage[-1]["rgb_frame_stop"] else
                  "pose_coverage_gap")
        reasons[reason] += int(stop - start)
        ranges.append({"rgb_frame_start": int(start), "rgb_frame_stop": int(stop), "reason": reason})
    return {"sample_count": len(labels),
            "pose_gate_negative": int(((values == "false") & ~evaluated).sum()),
            "visual_evaluated": int(evaluated.sum()),
            "visual_negative": int(((values == "false") & evaluated).sum()),
            "visual_positive": int((values == "true").sum()),
            "unknown": int(unknown.sum()), "unknown_reasons": reasons, "unknown_ranges": ranges}


def validate_frozen_config(value: dict[str, Any]) -> None:
    if (value.get("temporal") != FROZEN_TEMPORAL or value.get("visual_evidence") != FROZEN_VISUAL
            or value.get("cvcuda_cpu_fallback") != FROZEN_FALLBACK
            or value.get("quality", {}).get("resize_short_edge") != 448
            or any(value.get("quality", {}).get(name + "_sha256") != expected
                   for name, expected in FROZEN_MODELS.items())):
        raise ValueError("detector config changes the frozen v1 settings/models")


def report_labels(document: dict[str, Any], items: list[dict[str, Any]],
                  report: dict[str, Any] | None, candidates_path: Path) -> dict[str, list[str]]:
    records = {}
    if report is not None:
        if (report.get("candidate_report_sha256") != sha256(candidates_path)
                or report.get("base_input") != document["base_input"]
                or not isinstance(report.get("config"), dict)
                or not isinstance(report.get("detector_code_version"), str)
                or len(report["detector_code_version"]) != 71
                or not report["detector_code_version"].startswith("sha256:")):
            raise ValueError("detector report is not bound to these candidates/Base/runtime")
        validate_frozen_config(report["config"])
        for video in report.get("videos", []):
            key = video.get("relative_path")
            if not isinstance(key, str) or key in records:
                raise ValueError("duplicate/invalid detector video")
            records[key] = video
    if set(records) != {v["relative_path"] for v in document["videos"]}:
        raise ValueError("detector report video coverage does not match candidate videos")
    return {item["rgb"]["stream_id"]: labels_for_video(item, records.get(item["relative_path"]))
            for item in items}


def detector_runtime(source: Path, config: Any) -> dict[str, Any]:
    value = asdict(config)
    validate_frozen_config(value)
    code = {p.relative_to(source).as_posix(): sha256(p) for p in sorted(source.rglob("*.py"))
            if "__pycache__" not in p.parts}
    if not code:
        raise ValueError("detector source contains no Python implementation")
    models = {}
    for name in ("encoder", "regressor"):
        model = Path(value["quality"][name + "_weights"]).expanduser().resolve()
        actual = sha256(model)
        if actual != value["quality"][name + "_sha256"]:
            raise ValueError(f"detector {name} model checksum mismatch")
        models[str(model)] = actual
    return {"source": str(source), "code": code, "config": value, "models": models}


def first_video_pts(path: Path) -> float:
    # The detector already requires PyAV. Preserve the absolute origin that its
    # normalized quality trace omits, so a shifted/cropped locator cannot pass.
    import av

    with av.open(str(path)) as container:
        frame = next(container.decode(video=0), None)
        if frame is None or frame.pts is None or frame.time_base is None:
            raise ValueError("video's first decoded frame lacks a PTS")
        return float(frame.pts * frame.time_base)


def detect(base: Path, candidates: Path, source: Path, config_path: Path, output: Path) -> dict[str, Any]:
    base, source, output = base.resolve(), source.resolve(), output.resolve()
    outside(base, output)
    document, items = load_candidates(base, candidates)
    if source.name != "video_preprocess" or not (source / "motion_blur" / "pipeline.py").is_file():
        raise ValueError("--detector-source must point to the video_preprocess Python package")
    sys.path.insert(0, str(source.parent))
    config_module = importlib.import_module("video_preprocess.motion_blur.config")
    if not Path(config_module.__file__).resolve().is_relative_to(source):
        raise ValueError("imported detector is not from --detector-source")
    config = config_module.load_motion_blur_config(config_path)
    runtime = detector_runtime(source, config)
    state = {"candidate_report_sha256": sha256(candidates), "base_input": document["base_input"],
             "producer_code_version": producer_version(), "runtime": runtime}
    work = output.with_name(output.name + ".items")
    outside(base, work)
    if (output.exists() or work.exists()) and not (work / "contract.json").is_file():
        raise ValueError("detector output exists without matching run evidence")
    install(work / "contract.json", canonical(state), work)
    code_version = "sha256:" + digest(runtime)
    header = {"schema_version": 3, "base_input": document["base_input"],
              "candidate_report_sha256": state["candidate_report_sha256"],
              "detector_code_version": code_version, "config": asdict(config)}
    if output.exists() and (work / "complete.json").exists():
        report = read_json(output)
        if any(report.get(k) != v for k, v in header.items()):
            raise ValueError("existing detector report conflicts with current run")
        report_labels(document, items, report, candidates)
        receipt = read_json(work / "complete.json")
        if receipt != {"sha256": sha256(output)}:
            raise ValueError("completed detector report checksum mismatch")
        return {"output": str(output), "reused": True}
    pipeline = importlib.import_module("video_preprocess.motion_blur.pipeline")
    detector = importlib.import_module("video_preprocess.motion_blur.detector")
    models = importlib.import_module("video_preprocess.motion_blur.models")
    videos, scorer = [], None
    for item in items:
        if not item["candidates"]:
            continue
        path = work / (digest(item["rgb"]["stream_id"])[:24] + ".json")
        if path.exists():
            saved = read_json(path)
            if (saved.get("contract_sha256") != digest(state)
                    or saved.get("sha256") != digest(saved.get("video"))):
                raise ValueError("completed per-video report checksum mismatch")
            video = saved["video"]
        else:
            one = {**document, "videos": [v for v in document["videos"]
                                        if v["relative_path"] == item["relative_path"]]}
            first_pts = first_video_pts(base / item["relative_path"])
            if not np.isfinite(first_pts) or abs(first_pts - item["first_frame_pts_s"]) > 1e-6:
                raise ValueError("first decoded PTS does not match the complete-video Extent")
            if scorer is None:
                scorer = pipeline.ArniqaCsiqScorer(config.quality)
            scores = pipeline.score_candidate_videos(base, one, config, scorer=scorer)
            refined, fallback = pipeline.refine_borderline_cvcuda_scores(
                scores, one, config=config, input_root=base)
            record = refined["videos"][0]
            evaluation = detector.detect_motion_blur(record, [models.MotionBlurCandidate(
                c["start_s"], c["end_s"], c["candidate_id"]) for c in item["candidates"]], config)
            decisions = []
            for result in evaluation.results:
                segments = [{"start_s": s.start_s, "end_s": s.end_s,
                             "frame_count": s.frame_count} for s in result.segments]
                decisions.append({"candidate": asdict(result.candidate),
                                  "accepted": result.is_motion_blurred,
                                  "evidence": {"segments": segments} if segments else None,
                                  "interval_summary": {"frame_count": result.interval_frame_count}})
            video = {"relative_path": item["relative_path"],
                     "scorer": scores.get("scorer"),
                     "first_frame_pts_s": first_pts,
                     "motion_blur_status": "detected" if any(d["accepted"] for d in decisions) else "not_detected",
                     "unknown_reason": None, "decisions": decisions,
                     "quality_trace": {**record, "frame_timestamps_s": list(evaluation.trace.frame_starts_s),
                                       "frame_end_timestamps_s": list(evaluation.trace.frame_ends_s)},
                     "score_refinement": fallback}
            labels_for_video(item, video)
            install(path, canonical({"contract_sha256": digest(state), "sha256": digest(video), "video": video}), work)
        labels_for_video(item, video)
        videos.append(video)
    if runtime != detector_runtime(source, config):
        raise ValueError("detector code/model changed while detecting")
    load_candidates(base, candidates)
    report = {**header, "videos": videos}
    report_labels(document, items, report, candidates)
    install(output, canonical(report), work)
    install(work / "complete.json", canonical({"sha256": sha256(output)}), work)
    return {"output": str(output), "candidate_videos": len(videos), "reused": False}


def parquet_bytes(table: pa.Table) -> bytes:
    buffer = pa.BufferOutputStream()
    pq.write_table(table, buffer, row_group_size=max(1, table.num_rows))
    return buffer.getvalue().to_pybytes()


def integrate(base: Path, candidates: Path, detector_report: Path | None, output: Path,
              dataset_version: str, run_dir: Path) -> dict[str, Any]:
    base, output, run_dir = base.resolve(), output.resolve(), run_dir.resolve()
    stage = output.with_name(output.name + ".incomplete")
    outside(base, output, stage, run_dir)
    if (run_dir.is_relative_to(output) or output.is_relative_to(run_dir)
            or run_dir.is_relative_to(stage) or stage.is_relative_to(run_dir)):
        raise ValueError("--run-dir and Dataset output must be disjoint sibling roots")
    for evidence in (candidates, detector_report):
        if evidence is not None and (evidence.resolve().is_relative_to(output)
                                     or evidence.resolve().is_relative_to(stage)):
            raise ValueError("candidate/detector evidence must be outside the output Dataset")
    if not dataset_version.strip():
        raise ValueError("dataset_version must be nonempty")
    document, items = load_candidates(base, candidates)
    if dataset_version == document["base_input"]["dataset_version"]:
        raise ValueError("dataset_version must differ from the input Dataset version")
    report = read_json(detector_report) if detector_report else None
    labels = report_labels(document, items, report, candidates)
    manifest = {**read_json(base / "dataset.json"), "dataset_version": dataset_version}
    source_namespace = f"wmdata:{manifest['dataset_id']}:{document['base_input']['dataset_version']}"
    state = {"manifest": manifest, "base_input": document["base_input"], "output": str(output),
             "candidate_report_sha256": sha256(candidates), "producer_code_version": producer_version(),
             "detector_report_sha256": sha256(detector_report) if detector_report else None}
    if (output.exists() or stage.exists()) and not (run_dir / "contract.json").is_file():
        raise ValueError("output exists without matching run evidence")
    install(run_dir / "contract.json", canonical(state), run_dir)
    if output.exists():
        validation = validate_motion_blur_dataset(base, output)
        if not validation.ok:
            raise ValueError("published Dataset conflicts with validation: " + "; ".join(validation.errors))
    target = output if output.exists() else stage
    streams, provenance, files, extents = [], [], [], []
    config_digest = "sha256:" + digest({"pose": POSE_CONFIG,
                                        "detector": report["config"] if report else None})
    code_version = "sha256:" + digest({"producer": producer_version(),
                                       "detector": report["detector_code_version"] if report else None})
    source_files = pq.read_table(base / "meta" / "files.parquet").to_pylist()
    integer_file_ids = bool(source_files) and all(type(row["file_id"]) is int for row in source_files)
    next_file_id = max((row["file_id"] for row in source_files), default=0) + 1 if integer_file_ids else None
    for ordinal, item in enumerate(items):
        rgb = item["rgb"]
        token = digest([manifest, rgb["stream_id"]])[:24]
        stream_id, provenance_id = "blur-" + token, "prov-" + token
        file_id = next_file_id + ordinal if integer_file_ids else "file-" + token
        relative = f"data/quality/motion_blur/{token}.parquet"
        table = pa.table({"timestamp_ns": pa.array(item["timestamp_ns"], type=pa.int64()),
                          "motion_blur": pa.array(labels[rgb["stream_id"]], type=pa.string())})
        install(target / relative, parquet_bytes(table), run_dir)
        streams.append({"stream_id": stream_id, "trajectory_index": rgb["trajectory_index"],
                        "modality": MODALITY, "schema_id": SCHEMA_ID, "sample_count": rgb["sample_count"],
                        "timestamp_origin": rgb["timestamp_origin"], "provenance_id": provenance_id,
                        "camera_frame_id": rgb["camera_frame_id"], "pixel_domain_id": rgb["pixel_domain_id"],
                        "side": None})
        provenance.append({"provenance_id": provenance_id, "origin": "derived", "method_id": METHOD_ID,
                           "code_version": code_version, "config_digest": config_digest,
                           "source_refs": [{"kind": "wmdata_stream", "namespace": source_namespace,
                                            "object_id": rgb["stream_id"], "checksum": None},
                                           {"kind": "wmdata_stream", "namespace": source_namespace,
                                            "object_id": item["pose"]["stream_id"], "checksum": None}]
                                          + ([{"kind": "external_object", "namespace": "motion-blur-detector-report",
                                               "object_id": str(detector_report.resolve()),
                                               "checksum": "sha256:" + state["detector_report_sha256"]}]
                                             if detector_report else [])})
        files.append({"file_id": file_id, "relative_path": relative, "storage_type": "parquet",
                      "content_type": CONTENT_TYPE, "format_version": "parquet_aligned_v1",
                      "byte_size": (target / relative).stat().st_size,
                      "checksum": "sha256:" + sha256(target / relative)})
        extents.append({"stream_id": stream_id, "file_id": file_id, "logical_sample_start": 0,
                        "logical_sample_count": rgb["sample_count"], "row_group_id": 0,
                        "row_offset_in_group": None})
    if target == stage:
        dataset_output.write_dataset_version(base, target, dataset_version, streams=streams,
                                             provenance=provenance, files=files, extents=extents)
    else:
        namespace = f"wmdata:{manifest['dataset_id']}:{dataset_version}"
        provenance = [{**row, "source_refs": [
            {**ref, "namespace": namespace} if ref["kind"] == "wmdata_stream" else ref
            for ref in row["source_refs"]]} for row in provenance]
        if read_json(target / "dataset.json") != manifest:
            raise ValueError("published Dataset identity conflicts with this run")
        for name, rows, key in (("streams", streams, "stream_id"),
                                ("provenance", provenance, "provenance_id"),
                                ("files", files, "file_id"), ("extents", extents, "stream_id")):
            observed = pq.read_table(target / "meta" / f"{name}.parquet").to_pylist()
            originals = pq.read_table(base / "meta" / f"{name}.parquet").num_rows
            index = {row[key]: row for row in observed}
            if len(observed) != originals + len(rows) or any(
                row[key] not in index or any(index[row[key]].get(k) != v for k, v in row.items())
                for row in rows
            ):
                raise ValueError(f"published Dataset {name} conflicts with this run")
    validation = validate_motion_blur_dataset(base, target)
    if not validation.ok:
        raise ValueError("Dataset validation failed: " + "; ".join(validation.errors))
    load_candidates(base, candidates)
    summaries = {item["rgb"]["stream_id"]: label_summary(item, labels[item["rgb"]["stream_id"]])
                 for item in items}
    summary_path = run_dir / "label_summary.json"
    install(summary_path, canonical({"schema_version": 1, "method": METHOD_ID,
                                    "producer_code_version": producer_version(),
                                    "streams": summaries}), run_dir)
    if target == stage:
        stage.rename(output)
    result = {"output": str(output), "dataset_version": dataset_version, **validation.stats,
              "label_summary": str(summary_path)}
    install(run_dir / "complete.json", canonical(result), run_dir)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "detect", "integrate"):
        command = commands.add_parser(name)
        command.add_argument("--base", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name != "prepare":
            command.add_argument("--candidates", type=Path, required=True)
        if name == "detect":
            command.add_argument("--detector-source", type=Path,
                                 default=Path(__file__).resolve().parents[1] / "video_preprocess")
            command.add_argument("--config", type=Path, required=True)
        if name == "integrate":
            command.add_argument("--detector-report", type=Path)
            command.add_argument("--dataset-version", required=True)
            command.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.base, args.output)
        elif args.command == "detect":
            result = detect(args.base, args.candidates, args.detector_source, args.config, args.output)
        else:
            result = integrate(args.base, args.candidates, args.detector_report, args.output,
                               args.dataset_version, args.run_dir)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
