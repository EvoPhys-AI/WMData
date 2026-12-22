#!/usr/bin/env python3
"""RealCam-Vid/RealEstate10K accepted-B26 inventory and WMData fragments."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._package import (
    atomic_json,
    atomic_jsonl,
    derived_cfr_timestamps,
    path_token,
    pose9_rows,
    probe_video,
    provenance,
    read_ids,
    source_ref,
    write_package,
)


def _default_source_root() -> Path:
    return Path(
        os.environ.get("WMDATA_REALCAM_VID_RAW_ROOT")
        or os.environ.get("WMDATA_REALCAM_SOURCE_ROOT")
        or "./data/raw/realcam_vid"
    )


def _default_accepted_root() -> Path:
    return Path(
        os.environ.get("WMDATA_REALCAM_VID_ACCEPTED_ROOT")
        or os.environ.get("WMDATA_REALCAM_ACCEPTED_ROOT")
        or "./data/raw/realcam_vid_accepted"
    )


DEFAULT_SOURCE_ROOT = _default_source_root()
DEFAULT_ACCEPTED_ROOT = _default_accepted_root()
DEFAULT_NPZ = [DEFAULT_SOURCE_ROOT / "RealCam-Vid_train.npz", DEFAULT_SOURCE_ROOT / "RealCam-Vid_test.npz"]
SOURCE_FAMILY = "RealEstate10K"
ADAPTER_VERSION = "realcam-vid-realestate10k-canonical-v1"


def resolve_metadata_npz(source_root: Path, metadata_npz: Sequence[Path] | None = None) -> list[Path]:
    if metadata_npz is not None:
        return [Path(path) for path in metadata_npz]
    candidates = [source_root / "RealCam-Vid_train.npz", source_root / "RealCam-Vid_test.npz"]
    existing = [path for path in candidates if path.is_file()]
    if existing:
        return existing
    if source_root.is_dir():
        discovered = sorted(source_root.glob("*.npz"))
        if discovered:
            return discovered
    return candidates


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--inventory-path", type=Path)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--accepted-root", type=Path, default=None)
    parser.add_argument("--metadata-npz", type=Path, nargs="+", default=None)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--dataset-version", default="canonical-fragment-v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retry-quarantine", action="store_true")
    parser.add_argument("--deep-validate", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    if args.source_root is None:
        args.source_root = _default_source_root()
    if args.accepted_root is None:
        if os.environ.get("WMDATA_REALCAM_VID_ACCEPTED_ROOT") or os.environ.get("WMDATA_REALCAM_ACCEPTED_ROOT"):
            args.accepted_root = _default_accepted_root()
        else:
            candidate = _default_accepted_root()
            if (candidate / "samples").is_dir():
                args.accepted_root = candidate
    args.metadata_npz = resolve_metadata_npz(args.source_root, args.metadata_npz)
    return args


def trajectory_id_from_relpath(relative: str) -> str:
    parts = list(Path(relative).with_suffix("").parts)
    if parts and parts[0] == SOURCE_FAMILY:
        parts = parts[1:]
    if len(parts) < 3:
        raise ValueError(f"unexpected RealEstate10K video_path: {relative}")
    return "__".join(parts)


def resolve_video(source_root: Path, relative: str) -> Path:
    rel = Path(relative)
    candidates = [source_root / rel]
    if rel.parts and rel.parts[0] == SOURCE_FAMILY:
        candidates.append(source_root / Path(*rel.parts[1:]))
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def accepted_ids(accepted_root: Path) -> set[str]:
    samples = accepted_root / "samples"
    if not samples.is_dir():
        raise FileNotFoundError(samples)
    result: set[str] = set()
    for group in sorted(path for path in samples.iterdir() if path.is_dir()):
        for path in group.iterdir():
            if not path.is_dir():
                continue
            name = path.name
            for suffix in ("__forward", "__reverse"):
                if name.endswith(suffix):
                    result.add(name[: -len(suffix)])
                    break
    if not result:
        raise RuntimeError(f"no accepted trajectory directories under {samples}")
    return result


def build_inventory(args: argparse.Namespace) -> list[dict[str, Any]]:
    accepted_root = getattr(args, "accepted_root", None)
    accepted = accepted_ids(accepted_root) if accepted_root is not None else None
    npz_paths = resolve_metadata_npz(args.source_root, getattr(args, "metadata_npz", None))
    scope = (
        "realcam-vid-realestate10k-dynamic-b26-20260525/base-video-once"
        if accepted is not None
        else "realcam-vid-realestate10k-raw-npz/base-video-once"
    )
    rows: dict[str, dict[str, Any]] = {}
    for npz_path in npz_paths:
        values = np.load(npz_path, allow_pickle=True)["arr_0"]
        for index, item in enumerate(values):
            if str(item.get("dataset_source")) != SOURCE_FAMILY:
                continue
            relative = str(item["video_path"])
            trajectory_id = trajectory_id_from_relpath(relative)
            if (accepted is not None and trajectory_id not in accepted) or trajectory_id in rows:
                continue
            video = resolve_video(args.source_root, relative)
            extrinsics = np.asarray(item["camera_extrinsics"])
            rows[trajectory_id] = {
                "trajectory_id": trajectory_id,
                "source_regime_id": "realcam_vid_realestate10k_npz_v1",
                "source_video": str(video),
                "source_video_exists": video.is_file(),
                "relative_video_path": relative,
                "metadata_npz": str(npz_path),
                "metadata_index": index,
                "pose_count": int(extrinsics.shape[0]) if extrinsics.ndim == 3 else 0,
                "align_factor": float(item["align_factor"]),
                "accepted_scope": scope,
            }
    if accepted is not None:
        missing = sorted(accepted - rows.keys())
        for trajectory_id in missing:
            rows[trajectory_id] = {
                "trajectory_id": trajectory_id,
                "source_regime_id": "realcam_vid_realestate10k_npz_v1",
                "inventory_error": "accepted_id_missing_from_metadata",
                "accepted_scope": scope,
            }
    return [rows[key] for key in sorted(rows)]


def load_inventory(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row.get("trajectory_id"), str) for row in rows):
        raise ValueError(f"invalid inventory: {path}")
    return sorted(rows, key=lambda row: row["trajectory_id"])


def metadata_item(row: dict[str, Any], cache: dict[Path, Any]) -> dict[str, Any]:
    path = Path(row["metadata_npz"])
    values = cache.get(path)
    if values is None:
        values = np.load(path, allow_pickle=True)["arr_0"]
        cache[path] = values
    item = values[int(row["metadata_index"])]
    if trajectory_id_from_relpath(str(item["video_path"])) != row["trajectory_id"]:
        raise ValueError("inventory metadata index no longer resolves to trajectory id")
    return item


def acquire_claim(path: Path, trajectory_id: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"trajectory_id": trajectory_id, "pid": os.getpid()}, handle, sort_keys=True)
        handle.write("\n")
    return True


def convert_one(args: argparse.Namespace, row: dict[str, Any], cache: dict[Path, Any]) -> dict[str, Any]:
    trajectory_id = row["trajectory_id"]
    token = path_token(trajectory_id)
    final = args.output_root / "packages" / token
    done_marker = args.output_root / "markers" / "complete" / f"{token}.json"
    quarantine_marker = args.output_root / "markers" / "quarantine" / f"{token}.json"
    claim = args.output_root / "claims" / f"{token}.json"
    if done_marker.is_file():
        return {"trajectory_id": trajectory_id, "status": "already_complete"}
    if quarantine_marker.is_file() and not args.retry_quarantine:
        return {"trajectory_id": trajectory_id, "status": "already_quarantined"}
    if not acquire_claim(claim, trajectory_id):
        return {"trajectory_id": trajectory_id, "status": "claimed_elsewhere"}

    attempt = args.output_root / "staging" / f"{token}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    package = attempt / "package"
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        if final.exists():
            raise FileExistsError(f"final package exists without completion marker: {final}")
        if row.get("inventory_error"):
            raise ValueError(str(row["inventory_error"]))
        item = metadata_item(row, cache)
        video_path = Path(row["source_video"])
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        video = probe_video(video_path, args.ffprobe)
        w2cs = np.asarray(item["camera_extrinsics"], dtype=np.float64)
        if w2cs.ndim != 3 or w2cs.shape[1:] != (4, 4) or len(w2cs) == 0:
            raise ValueError(f"invalid camera_extrinsics shape: {w2cs.shape}")
        c2ws = np.linalg.inv(w2cs)
        align_factor = float(item["align_factor"])
        if not np.isfinite(align_factor) or align_factor <= 0:
            raise ValueError(f"invalid align_factor: {align_factor}")
        c2ws[:, :3, 3] *= align_factor
        poses = pose9_rows(c2ws)
        fps = Fraction(int(video["fps_num"]), int(video["fps_den"]))
        rgb_timestamps = derived_cfr_timestamps(int(video["frame_count"]), fps)
        pose_timestamps = derived_cfr_timestamps(len(poses), fps)
        intr = np.asarray(item["camera_intrinsics"], dtype=np.float64).reshape(4)
        calibration = {
            "image_width": video["width"], "image_height": video["height"],
            "fx": intr[0] * video["width"], "fy": intr[1] * video["height"],
            "cx": intr[2] * video["width"], "cy": intr[3] * video["height"],
        }
        refs = [
            source_ref("realcam-vid", str(video_path)),
            source_ref("realcam-vid", f"{row['metadata_npz']}#arr_0[{row['metadata_index']}]")
        ]
        result = write_package(
            package,
            base_dataset_id="realcam-vid-realestate10k",
            dataset_version=args.dataset_version,
            trajectory_id=trajectory_id,
            source_recording_id=str(item["video_path"]),
            rgb_source=video_path,
            video=video,
            rgb_timestamps_ns=rgb_timestamps,
            pose_timestamps_ns=pose_timestamps,
            pose_values=poses,
            calibration=calibration,
            hands=None,
            provenance_specs={
                "rgb": provenance("native", [refs[0]]),
                "pose": provenance("exact_conversion", refs, method_id="realcam/w2c-align-factor-to-pose9@v1"),
                "calibration": provenance("exact_conversion", [refs[1]], method_id="realcam/normalized-k-to-pinhole@v1"),
            },
            deep_validate=args.deep_validate,
        )
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(package, final)
        marker = {
            **result, "status": "complete", "adapter_version": ADAPTER_VERSION,
            "package": str(final), "align_factor": align_factor,
            "source_video": str(video_path), "source_pose_count": len(poses),
        }
        atomic_json(done_marker, marker)
        shutil.rmtree(attempt, ignore_errors=True)
        return marker
    except Exception as exc:
        marker = {
            "trajectory_id": trajectory_id, "trajectory_token": token, "status": "quarantine",
            "adapter_version": ADAPTER_VERSION, "error_type": type(exc).__name__, "error": str(exc),
            "attempt_path": str(attempt), "traceback": traceback.format_exc(limit=8),
        }
        atomic_json(quarantine_marker, marker)
        return marker
    finally:
        try:
            claim.unlink()
        except FileNotFoundError:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=True)
    inventory_path = args.inventory_path or (args.output_root / "inventory.jsonl")
    if args.inventory_only or not inventory_path.is_file():
        rows = build_inventory(args)
        count = atomic_jsonl(inventory_path, rows)
        print(json.dumps({"status": "inventory_complete", "inventory": str(inventory_path), "trajectory_count": count}, sort_keys=True))
        if args.inventory_only:
            return 0
    rows = load_inventory(inventory_path)
    selected = read_ids(args.ids_file)
    if selected is not None:
        known = {row["trajectory_id"] for row in rows}
        missing = sorted(selected - known)
        if missing:
            raise ValueError(f"ids-file contains {len(missing)} ids absent from inventory; first={missing[0]}")
        rows = [row for row in rows if row["trajectory_id"] in selected]
    if args.limit:
        rows = rows[: args.limit]
    cache: dict[Path, Any] = {}
    counts: dict[str, int] = {}
    for row in rows:
        result = convert_one(args, row, cache)
        status = str(result["status"])
        counts[status] = counts.get(status, 0) + 1
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        if status == "quarantine" and args.fail_fast:
            return 2
    print(json.dumps({"status": "scale_finished", "selected": len(rows), "counts": counts}, sort_keys=True))
    return 0 if counts.get("quarantine", 0) == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
