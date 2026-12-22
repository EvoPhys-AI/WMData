#!/usr/bin/env python3
"""EgoDex fingergroupsfix accepted inventory and raw HDF5 canonical conversion."""

from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import shutil
import sys
import traceback
import uuid
import zipfile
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


def _default_raw_root() -> Path:
    return Path(os.environ.get("WMDATA_EGODEX_RAW_ROOT", "./data/raw/egodex"))


DEFAULT_RAW_ROOT = _default_raw_root()
DEFAULT_ACCEPTED_INDEX = Path(os.environ.get("WMDATA_EGODEX_ACCEPTED_INDEX", str(DEFAULT_RAW_ROOT / "accepted_index.json")))
DEFAULT_SCENE_MANIFEST = Path(os.environ.get("WMDATA_EGODEX_SCENE_MANIFEST", str(DEFAULT_RAW_ROOT / "scene_manifest.jsonl")))
ADAPTER_VERSION = "egodex-fingergroupsfix-canonical-v1"
VIDEO_NAME_RE = re.compile(rb'"video_name"\s*:\s*("(?:[^"\\]|\\.)*")')
FINGER_SUFFIXES = [
    "ThumbKnuckle", "ThumbIntermediateBase", "ThumbIntermediateTip", "ThumbTip",
    "IndexFingerKnuckle", "IndexFingerIntermediateBase", "IndexFingerIntermediateTip", "IndexFingerTip",
    "MiddleFingerKnuckle", "MiddleFingerIntermediateBase", "MiddleFingerIntermediateTip", "MiddleFingerTip",
    "RingFingerKnuckle", "RingFingerIntermediateBase", "RingFingerIntermediateTip", "RingFingerTip",
    "LittleFingerKnuckle", "LittleFingerIntermediateBase", "LittleFingerIntermediateTip", "LittleFingerTip",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--inventory-path", type=Path)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--accepted-index", type=Path, default=None)
    parser.add_argument("--scene-manifest", type=Path, default=None)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--dataset-version", default="canonical-fragment-v1")
    parser.add_argument("--confidence-threshold", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retry-quarantine", action="store_true")
    parser.add_argument("--deep-validate", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    if args.raw_root is None:
        args.raw_root = _default_raw_root()
    if args.accepted_index is None:
        if os.environ.get("WMDATA_EGODEX_ACCEPTED_INDEX"):
            args.accepted_index = Path(os.environ["WMDATA_EGODEX_ACCEPTED_INDEX"])
        else:
            candidate = args.raw_root / "accepted_index.json"
            if candidate.is_file():
                args.accepted_index = candidate
    if args.scene_manifest is None:
        if os.environ.get("WMDATA_EGODEX_SCENE_MANIFEST"):
            args.scene_manifest = Path(os.environ["WMDATA_EGODEX_SCENE_MANIFEST"])
        else:
            candidate = args.raw_root / "scene_manifest.jsonl"
            if candidate.is_file():
                args.scene_manifest = candidate
    return args


def accepted_ids(index_path: Path) -> list[str]:
    result: set[str] = set()
    with index_path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for match in VIDEO_NAME_RE.finditer(data):
                result.add(json.loads(match.group(1).decode("utf-8")))
    if not result:
        raise RuntimeError(f"no video_name values found in {index_path}")
    return sorted(result)


def _zip_trajectory_id(raw_root: Path, zip_path: Path, member_stem: str) -> str:
    zip_rel_stem = zip_path.relative_to(raw_root).with_suffix("").as_posix()
    if member_stem == zip_path.stem:
        return zip_rel_stem
    if member_stem == zip_rel_stem or member_stem.startswith(f"{zip_rel_stem}/"):
        return member_stem
    if zip_path.parent != raw_root and member_stem.startswith(f"{zip_path.stem}/"):
        parent_rel = zip_path.parent.relative_to(raw_root).as_posix()
        return f"{parent_rel}/{member_stem}"
    return f"{zip_rel_stem}/{member_stem}"


def discover_raw_sources(raw_root: Path) -> dict[str, dict[str, Any]]:
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    discovered: dict[str, dict[str, Any]] = {}
    for zip_path in sorted(raw_root.rglob("*.zip")):
        if zip_path.name.startswith("._"):
            continue
        zip_rel = zip_path.relative_to(raw_root).as_posix()
        with zipfile.ZipFile(zip_path) as archive:
            members = [
                info.filename
                for info in archive.infolist()
                if not info.is_dir()
                and not info.filename.startswith("__MACOSX/")
                and not Path(info.filename).name.startswith("._")
            ]
        mp4_stems = {name[:-4] for name in members if name.lower().endswith(".mp4")}
        hdf5_stems = {name[:-5] for name in members if name.lower().endswith(".hdf5")}
        for stem in sorted(mp4_stems & hdf5_stems):
            trajectory_id = _zip_trajectory_id(raw_root, zip_path, stem)
            if trajectory_id in discovered:
                continue
            discovered[trajectory_id] = {
                "trajectory_id": trajectory_id,
                "source_regime_id": "egodex_modelscope_arkit_hdf5_v1",
                "zip_path": str(zip_path),
                "zip_rel": zip_rel,
                "stem": stem,
                "source_zip_exists": True,
                "accepted_scope": "raw-direct-discovery",
            }
    for mp4_path in sorted(raw_root.rglob("*.mp4")):
        if mp4_path.name.startswith("._"):
            continue
        hdf5_path = mp4_path.with_suffix(".hdf5")
        if not hdf5_path.is_file():
            continue
        trajectory_id = mp4_path.relative_to(raw_root).with_suffix("").as_posix()
        if trajectory_id in discovered:
            continue
        discovered[trajectory_id] = {
            "trajectory_id": trajectory_id,
            "source_regime_id": "egodex_raw_arkit_hdf5_v1",
            "video_path": str(mp4_path),
            "hdf5_path": str(hdf5_path),
            "stem": mp4_path.stem,
            "source_files_exist": True,
            "accepted_scope": "raw-direct-discovery",
        }
    return discovered


def build_inventory(args: argparse.Namespace) -> list[dict[str, Any]]:
    accepted_index = getattr(args, "accepted_index", None)
    scene_manifest = getattr(args, "scene_manifest", None)
    accepted = set(accepted_ids(accepted_index)) if accepted_index is not None else None
    if scene_manifest is not None:
        scope = (
            "egodex-fingergroupsfix-20260524/unique-video-name"
            if accepted is not None
            else "scene-manifest/unfiltered"
        )
        mapped: dict[str, dict[str, Any]] = {}
        with scene_manifest.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                value = json.loads(line)
                scene = str(value["scene"])
                if (accepted is not None and scene not in accepted) or scene in mapped:
                    continue
                zip_path = Path(str(value.get("zip_path") or ""))
                if not zip_path.is_absolute():
                    zip_path = args.raw_root / str(value.get("zip_rel") or zip_path)
                mapped[scene] = {
                    "trajectory_id": scene,
                    "source_regime_id": "egodex_modelscope_arkit_hdf5_v1",
                    "zip_path": str(zip_path),
                    "zip_rel": str(value.get("zip_rel") or zip_path.name),
                    "stem": str(value["stem"]),
                    "source_zip_exists": zip_path.is_file(),
                    "accepted_scope": scope,
                }
        if accepted is not None:
            for scene in accepted - mapped.keys():
                mapped[scene] = {
                    "trajectory_id": scene,
                    "source_regime_id": "egodex_modelscope_arkit_hdf5_v1",
                    "inventory_error": "accepted_id_missing_from_scene_manifest",
                    "accepted_scope": scope,
                }
        return [mapped[key] for key in sorted(mapped)]

    discovered = discover_raw_sources(args.raw_root)
    if accepted is not None:
        mapped = {
            scene: {**row, "accepted_scope": "egodex-fingergroupsfix-20260524/unique-video-name"}
            for scene, row in discovered.items()
            if scene in accepted
        }
        for scene in accepted - mapped.keys():
            mapped[scene] = {
                "trajectory_id": scene,
                "source_regime_id": "egodex_modelscope_arkit_hdf5_v1",
                "inventory_error": "accepted_id_missing_from_raw_root",
                "accepted_scope": "egodex-fingergroupsfix-20260524/unique-video-name",
            }
        return [mapped[key] for key in sorted(mapped)]
    if not discovered:
        raise RuntimeError(
            f"no EgoDex .zip archives or .mp4/.hdf5 pairs found under {args.raw_root}"
        )
    return [discovered[key] for key in sorted(discovered)]


def load_inventory(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(rows, key=lambda row: row["trajectory_id"])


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


def extract_member(archive: zipfile.ZipFile, member: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member, "r") as source, target.open("wb") as output:
        shutil.copyfileobj(source, output, 8 * 1024 * 1024)


def hand_rows(root: Any, side: str, count: int, confidence_threshold: float) -> list[list[list[float]] | None]:
    names = [f"{side}Hand", *[f"{side}{suffix}" for suffix in FINGER_SUFFIXES]]
    missing = [name for name in names if f"transforms/{name}" not in root]
    if missing:
        raise ValueError(f"missing corrected {side} fingergroups transforms: {missing[:4]}")
    transforms = []
    confidences = []
    for name in names:
        values = np.asarray(root[f"transforms/{name}"][:count], dtype=np.float64)
        if values.shape != (count, 4, 4):
            raise ValueError(f"unexpected transform shape for {name}: {values.shape}")
        transforms.append(values[:, :3, 3])
        key = f"confidences/{name}"
        if key in root:
            conf = np.asarray(root[key][:count], dtype=np.float64).reshape(-1)
            if len(conf) != count:
                raise ValueError(f"unexpected confidence shape for {name}: {conf.shape}")
        else:
            conf = np.ones(count, dtype=np.float64)
        confidences.append(conf)
    points = np.stack(transforms, axis=1)
    confidence = np.stack(confidences, axis=1)
    result: list[list[list[float]] | None] = []
    for frame_points, frame_conf in zip(points, confidence):
        valid = (
            np.isfinite(frame_points).all()
            and np.isfinite(frame_conf).all()
            and bool(np.all(frame_conf >= confidence_threshold))
            and float(np.linalg.norm(np.ptp(frame_points, axis=0))) > 1e-7
        )
        result.append(frame_points.astype(np.float32).tolist() if valid else None)
    return result


def convert_one(args: argparse.Namespace, row: dict[str, Any]) -> dict[str, Any]:
    trajectory_id = row["trajectory_id"]
    token = path_token(trajectory_id)
    final = args.output_root / "packages" / token
    done = args.output_root / "markers" / "complete" / f"{token}.json"
    quarantine = args.output_root / "markers" / "quarantine" / f"{token}.json"
    claim = args.output_root / "claims" / f"{token}.json"
    if done.is_file():
        return {"trajectory_id": trajectory_id, "status": "already_complete"}
    if quarantine.is_file() and not args.retry_quarantine:
        return {"trajectory_id": trajectory_id, "status": "already_quarantined"}
    if not acquire_claim(claim, trajectory_id):
        return {"trajectory_id": trajectory_id, "status": "claimed_elsewhere"}
    attempt = args.output_root / "staging" / f"{token}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    work = attempt / "work"
    package = attempt / "package"
    work.mkdir(parents=True)
    try:
        if final.exists():
            raise FileExistsError(f"final package exists without completion marker: {final}")
        if row.get("inventory_error"):
            raise ValueError(str(row["inventory_error"]))
        stem = str(row["stem"])
        if "video_path" in row and "hdf5_path" in row:
            source_video = Path(row["video_path"])
            source_hdf5 = Path(row["hdf5_path"])
            if not source_video.is_file():
                raise FileNotFoundError(source_video)
            if not source_hdf5.is_file():
                raise FileNotFoundError(source_hdf5)
            rgb_refs = [source_ref("egodex-raw", str(source_video))]
            hdf5_refs = [source_ref("egodex-raw", str(source_hdf5))]
            source_recording_id = trajectory_id
            marker_sources: dict[str, Any] = {
                "source_video": str(source_video),
                "source_hdf5": str(source_hdf5),
                "source_stem": stem,
            }
        else:
            zip_path = Path(row["zip_path"])
            if not zip_path.is_file():
                raise FileNotFoundError(zip_path)
            video_member, hdf5_member = f"{stem}.mp4", f"{stem}.hdf5"
            source_video, source_hdf5 = work / "source.mp4", work / "source.hdf5"
            with zipfile.ZipFile(zip_path) as archive:
                extract_member(archive, video_member, source_video)
                extract_member(archive, hdf5_member, source_hdf5)
            zip_ref = source_ref("egodex-modelscope", str(zip_path))
            rgb_refs = [zip_ref, source_ref("egodex-modelscope", f"{zip_path}!/{video_member}")]
            hdf5_refs = [zip_ref, source_ref("egodex-modelscope", f"{zip_path}!/{hdf5_member}")]
            source_recording_id = f"{row['zip_rel']}!/{stem}"
            marker_sources = {
                "source_zip": str(zip_path),
                "source_stem": stem,
            }
        video = probe_video(source_video, args.ffprobe)
        import h5py

        with h5py.File(source_hdf5, "r") as root:
            c2ws = np.asarray(root["transforms/camera"][()], dtype=np.float64)
            if c2ws.ndim != 3 or c2ws.shape[1:] != (4, 4) or len(c2ws) == 0:
                raise ValueError(f"invalid raw transforms/camera shape: {c2ws.shape}")
            poses = pose9_rows(c2ws)  # Raw ARKit-origin OpenCV c2w; no axis reflection.
            intrinsic = np.asarray(root["camera/intrinsic"][()], dtype=np.float64)
            if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
                raise ValueError(f"invalid camera/intrinsic: {intrinsic.shape}")
            left = hand_rows(root, "left", len(poses), args.confidence_threshold)
            right = hand_rows(root, "right", len(poses), args.confidence_threshold)
        fps = Fraction(int(video["fps_num"]), int(video["fps_den"]))
        rgb_timestamps = derived_cfr_timestamps(int(video["frame_count"]), fps)
        pose_timestamps = derived_cfr_timestamps(len(poses), fps)
        calibration = {
            "image_width": video["width"], "image_height": video["height"],
            "fx": intrinsic[0, 0], "fy": intrinsic[1, 1], "cx": intrinsic[0, 2], "cy": intrinsic[1, 2],
        }
        result = write_package(
            package,
            base_dataset_id="egodex",
            dataset_version=args.dataset_version,
            trajectory_id=trajectory_id,
            source_recording_id=source_recording_id,
            rgb_source=source_video,
            video=video,
            rgb_timestamps_ns=rgb_timestamps,
            pose_timestamps_ns=pose_timestamps,
            pose_values=poses,
            calibration=calibration,
            hands={"left": (pose_timestamps, left), "right": (pose_timestamps, right)},
            provenance_specs={
                "rgb": provenance("native", rgb_refs),
                "pose": provenance("exact_conversion", hdf5_refs, method_id="egodex/raw-arkit-c2w-to-pose9@v1"),
                "calibration": provenance("native", hdf5_refs),
                "hand-left": provenance("exact_conversion", hdf5_refs, method_id="egodex/fingergroupsfix-to-landmarks21@v1"),
                "hand-right": provenance("exact_conversion", hdf5_refs, method_id="egodex/fingergroupsfix-to-landmarks21@v1"),
            },
            deep_validate=args.deep_validate,
        )
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(package, final)
        marker = {**result, "status": "complete", "adapter_version": ADAPTER_VERSION, "package": str(final),
                  **marker_sources, "confidence_threshold": args.confidence_threshold}
        atomic_json(done, marker)
        shutil.rmtree(attempt, ignore_errors=True)
        return marker
    except Exception as exc:
        marker = {"trajectory_id": trajectory_id, "trajectory_token": token, "status": "quarantine",
                  "adapter_version": ADAPTER_VERSION, "error_type": type(exc).__name__, "error": str(exc),
                  "attempt_path": str(attempt), "traceback": traceback.format_exc(limit=8)}
        atomic_json(quarantine, marker)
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
        count = atomic_jsonl(inventory_path, build_inventory(args))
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
        rows = rows[:args.limit]
    counts: dict[str, int] = {}
    for row in rows:
        result = convert_one(args, row)
        status = str(result["status"])
        counts[status] = counts.get(status, 0) + 1
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        if status == "quarantine" and args.fail_fast:
            return 2
    print(json.dumps({"status": "scale_finished", "selected": len(rows), "counts": counts}, sort_keys=True))
    return 0 if counts.get("quarantine", 0) == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
