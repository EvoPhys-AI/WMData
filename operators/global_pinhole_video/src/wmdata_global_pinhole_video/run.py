#!/usr/bin/env python3
"""Append calibrated global pinhole videos to a complete WMData version."""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from wmdata_global_pinhole_video.geometry import (
    SCHEMA_DOUBLE_SPHERE,
    SCHEMA_FISHEYE4,
    SCHEMA_FISHEYE624,
    SCHEMA_PINHOLE,
    SCHEMA_RADTAN,
    CameraRectifier,
    WMDataDataset,
    camera_calibration,
)

from wmdata_standard.dataset_output import write_dataset_version

METHOD = "wmdata/global-pinhole-video@v1"
DS = SCHEMA_DOUBLE_SPHERE
PINHOLE = SCHEMA_PINHOLE
RECTIFIABLE_CALIBRATION_SCHEMAS = (
    SCHEMA_DOUBLE_SPHERE,
    SCHEMA_FISHEYE4,
    SCHEMA_FISHEYE624,
    SCHEMA_RADTAN,
)
CAL_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("image_width", pa.int32()),
        ("image_height", pa.int32()),
        ("fx", pa.float64()),
        ("fy", pa.float64()),
        ("cx", pa.float64()),
        ("cy", pa.float64()),
        ("status", pa.string()),
        ("fail_reason", pa.string()),
    ]
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def file_checksum(path):
    """Hash newly generated payloads using the Core File checksum grammar."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def source_jobs(dataset):
    """Select native distorted RGB streams by exact camera/pixel binding, never by table order."""
    jobs = []
    for rgb in dataset.streams:
        if rgb["schema_id"] != "rgb/frames@v1":
            continue
        calibrations = [
            s
            for s in dataset.streams
            if s["schema_id"] in RECTIFIABLE_CALIBRATION_SCHEMAS
            and s["trajectory_index"] == rgb["trajectory_index"]
            and s["camera_frame_id"] == rgb["camera_frame_id"]
            and s["pixel_domain_id"] == rgb["pixel_domain_id"]
        ]
        if not calibrations:
            continue
        require(len(calibrations) == 1, "ambiguous source camera calibration")
        calibration_stream = calibrations[0]
        cal_schema_id = calibration_stream["schema_id"]
        payload = dataset.stream_extents(calibration_stream)
        require(
            len(payload) == 1 and calibration_stream["sample_count"] == 1,
            "global video export currently requires a single static camera calibration",
        )
        extent, file = payload[0]
        table = pq.ParquetFile(dataset.root / file["relative_path"]).read_row_group(
            extent["row_group_id"]
        )
        row = table.to_pylist()[extent.get("row_offset_in_group") or 0]
        require(
            row["timestamp_ns"] == 0 and row["status"] == "valid",
            "invalid static calibration",
        )
        calibration = camera_calibration(
            dataset.root.name,
            rgb["trajectory_index"],
            row,
            cal_schema_id,
            camera_id=rgb["camera_frame_id"],
        )
        video = dataset.stream_extents(rgb)
        require(
            len(video) == 1 and video[0][1]["storage_type"] == "video",
            "global video export currently requires one complete video extent per RGB",
        )
        extent, file = video[0]
        require(
            extent["logical_sample_start"] == 0
            and extent["logical_sample_count"] == rgb["sample_count"]
            and len(extent["video_timestamp_ns"]) == rgb["sample_count"],
            "incomplete RGB extent",
        )
        require(
            file["video_width"] == calibration.resolution[0]
            and file["video_height"] == calibration.resolution[1],
            "source dimensions mismatch",
        )
        jobs.append((rgb, calibration_stream, calibration, extent, file))
    require(jobs, "no rectifiable RGB streams found")
    return jobs


def read_output_metadata(path, count):
    """Build the encoded CFR frame index from the header, without replaying it."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        step = 1 / stream.average_rate / stream.time_base
        return {
            "video_codec": stream.codec_context.name,
            "video_width": stream.codec_context.width,
            "video_height": stream.codec_context.height,
            "video_pixel_format": stream.codec_context.format.name,
            "video_time_base_num": stream.time_base.numerator,
            "video_time_base_den": stream.time_base.denominator,
            "video_gop_size": 30,
        }, [int((stream.start_time or 0) + i * step) for i in range(count)]


def render_video(
    source,
    output,
    rectification,
    source_extent,
    source_file,
    *,
    crf,
    backend="cpu",
):
    """One input frame per output frame; keep sensor time separately from MP4 PTS."""
    from wmdata_global_pinhole_video.remap import make_remapper

    remapper = make_remapper(rectification, backend)
    count = len(source_extent["video_timestamp_ns"])
    width, height = rectification.source_resolution
    with av.open(str(source)) as reader:
        stream = reader.streams.video[0]
        expected_pts = source_extent["video_frame_pts"]
        require(len(expected_pts) == count, "source PTS index length mismatch")
        source_tb = Fraction(
            source_file["video_time_base_num"], source_file["video_time_base_den"]
        )
        require(stream.time_base == source_tb, "source video time base mismatch")
        # Infer cadence from the actual indexed frames. Container average_rate
        # can be wrong for legacy clips with a truncated last-frame duration.
        delta = (expected_pts[1] - expected_pts[0]) * source_tb if count > 1 else None
        require(delta is None or delta > 0, "non-positive source frame spacing")
        rate = 1 / delta if delta is not None else stream.average_rate
        require(rate is not None and rate > 0, "missing source video frame rate")
        require(
            all((b - a) * source_tb == 1 / rate for a, b in pairwise(expected_pts)),
            "export currently requires CFR presentation times",
        )
        with av.open(str(output), "w", options={"movflags": "+faststart"}) as writer:
            encoder = writer.add_stream(
                "libx264",
                rate=rate,
                options={
                    "crf": str(crf),
                    "preset": "fast",
                    "bf": "0",
                    "g": "30",
                    "keyint_min": "30",
                    "sc_threshold": "0",
                },
            )
            encoder.codec_context.width = width
            encoder.codec_context.height = height
            encoder.codec_context.pix_fmt = "yuv420p"
            encoder.time_base = encoder.codec_context.time_base = 1 / rate
            encoder.codec_context.thread_count = 4
            actual = 0
            for index, frame in enumerate(reader.decode(stream)):
                require(
                    index < count and frame.pts == expected_pts[index],
                    "source decode/PTS index mismatch",
                )
                image = remapper.apply(frame.to_ndarray(format="bgr24"))
                rendered = av.VideoFrame.from_ndarray(image, format="bgr24")
                rendered.pts, rendered.time_base, rendered.duration = index, 1 / rate, 1
                for packet in encoder.encode(rendered):
                    writer.mux(packet)
                actual += 1
                if actual % 3000 == 0:
                    print(
                        json.dumps(
                            {"video": output.name, "frames": actual, "total": count}
                        ),
                        flush=True,
                    )
            require(
                actual == count, f"source frame count mismatch: {actual} != {count}"
            )
            for packet in encoder.encode():
                writer.mux(packet)
    return read_output_metadata(output, actual)


def export_dataset(
    input_root,
    output_root,
    work_root,
    *,
    dataset_version,
    code_version,
    focal=480.0,
    crf=18,
    backend="cpu",
):
    input_root, output_root, work_root = [
        Path(p).resolve() for p in (input_root, output_root, work_root)
    ]
    require(np.isfinite(focal) and focal > 0 and 0 <= crf <= 51, "invalid focal/CRF")
    require(backend in ("cpu", "cuda"), "backend must be cpu or cuda")
    if backend == "cuda":
        from wmdata_global_pinhole_video.remap import cuda_module

        cuda_module()
    staging = output_root.with_name(output_root.name + ".incomplete")
    paths = [input_root, output_root, staging, work_root]
    require(
        all(
            a != b and not a.is_relative_to(b) and not b.is_relative_to(a)
            for i, a in enumerate(paths)
            for b in paths[i + 1 :]
        ),
        "input/output/work trees must be disjoint",
    )
    require(
        not output_root.exists() and not staging.exists(),
        "output/staging already exists; use a fresh destination",
    )
    require(bool(code_version.strip()), "code_version is required")
    dataset = WMDataDataset(input_root)
    require(
        dataset_version != dataset.manifest["dataset_version"],
        "new dataset_version required",
    )
    jobs = source_jobs(dataset)
    work_root.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True)
    config = {
        "backend": backend,
        "focal": focal,
        "crf": crf,
        "codec": "libx264",
        "pixel_format": "yuv420p",
        "interpolation": "cv2.INTER_LINEAR",
        "border": "constant_zero",
        "rotation": "identity",
        "geometry": "wmdata_global_pinhole_video.geometry.CameraRectifier",
        "local_patches_exported": False,
        "validation": "disabled",
        "compute_checksums": "new_files",
    }
    digest = "sha256:" + hashlib.sha256(
        json.dumps(
            {"backend": backend, "crf": crf, "focal": float(focal)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    write_json(
        work_root / "configuration.json", {**config, "code_version": code_version}
    )
    additions = {name: [] for name in ("streams", "files", "extents", "provenance")}
    next_file_id = max(dataset.files, default=-1) + 1
    namespace = (
        f"wmdata:{dataset.manifest['dataset_id']}:{dataset.manifest['dataset_version']}"
    )
    results = []
    try:
        for job_index, (
            rgb,
            cal_stream,
            calibration,
            source_extent,
            source_file,
        ) in enumerate(jobs):
            token = f"t{rgb['trajectory_index']:05d}-v{job_index:02d}"
            stem = f"global-f{focal:g}-{token}"
            pixel_id = stem + "-pixels"
            provenance_id = stem + "-provenance"
            write_json(
                work_root / "status.json",
                {
                    "stage": "exporting",
                    "completed_videos": job_index,
                    "total_videos": len(jobs),
                    "source_stream": rgb["stream_id"],
                },
            )
            rectifier = CameraRectifier(
                {calibration.camera_id: calibration}, focal=focal
            )
            rectification = rectifier.maps[calibration.camera_id]
            video_relative = Path("data/rgb/global-pinhole") / (stem + ".mp4")
            video_path = staging / video_relative
            video_path.parent.mkdir(parents=True, exist_ok=True)
            info, pts = render_video(
                input_root / source_file["relative_path"],
                video_path,
                rectification,
                source_extent,
                source_file,
                crf=crf,
                backend=backend,
            )
            matrix = rectification.new_camera_matrix
            cal_relative = Path("data/camera_calibration/global-pinhole") / (
                stem + ".parquet"
            )
            cal_path = staging / cal_relative
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "timestamp_ns": 0,
                            "image_width": calibration.resolution[0],
                            "image_height": calibration.resolution[1],
                            "fx": matrix[0, 0],
                            "fy": matrix[1, 1],
                            "cx": matrix[0, 2],
                            "cy": matrix[1, 2],
                            "status": "valid",
                            "fail_reason": None,
                        }
                    ],
                    schema=CAL_SCHEMA,
                ),
                cal_path,
            )
            additions["provenance"].append(
                {
                    "provenance_id": provenance_id,
                    "origin": "derived",
                    "method_id": METHOD,
                    "code_version": code_version,
                    "config_digest": digest,
                    "source_refs": [
                        {
                            "kind": "wmdata_stream",
                            "namespace": namespace,
                            "object_id": s["stream_id"],
                        }
                        for s in (rgb, cal_stream)
                    ],
                }
            )
            for is_video, relative, content, schema in (
                (True, video_relative, "rgb_video", "rgb/frames@v1"),
                (False, cal_relative, "camera_calibration", PINHOLE),
            ):
                stream_id = stem + ("-rgb" if is_video else "-calibration")
                stream = {
                    **rgb,
                    "stream_id": stream_id,
                    "schema_id": schema,
                    "modality": "rgb" if is_video else "camera_calibration",
                    "pixel_domain_id": pixel_id,
                    "provenance_id": provenance_id,
                    "sample_count": rgb["sample_count"] if is_video else 1,
                    "timestamp_origin": rgb["timestamp_origin"]
                    if is_video
                    else "trajectory_anchor",
                }
                additions["streams"].append(stream)
                path = staging / relative
                additions["files"].append(
                    {
                        **{k: None for k in dataset.tables["files"].column_names},
                        "file_id": next_file_id,
                        "relative_path": relative.as_posix(),
                        "storage_type": "video" if is_video else "parquet",
                        "content_type": content,
                        "format_version": "mp4_h264_global_pinhole_v1"
                        if is_video
                        else "parquet_aligned_v1",
                        "byte_size": path.stat().st_size,
                        "checksum": file_checksum(path),
                        **(info if is_video else {}),
                    }
                )
                extent = {k: None for k in dataset.tables["extents"].column_names}
                extent.update(
                    stream_id=stream_id,
                    file_id=next_file_id,
                    logical_sample_start=0,
                    logical_sample_count=stream["sample_count"],
                )
                if is_video:
                    extent.update(
                        video_pts_start=pts[0],
                        video_frame_pts=pts,
                        video_timestamp_ns=source_extent["video_timestamp_ns"],
                    )
                else:
                    extent.update(row_group_id=0)
                additions["extents"].append(extent)
                next_file_id += 1
            results.append(
                {
                    "source_stream": rgb["stream_id"],
                    "camera_frame_id": rgb["camera_frame_id"],
                    "pixel_domain_id": pixel_id,
                    "video": video_relative.as_posix(),
                    "calibration": cal_relative.as_posix(),
                    "frames": len(pts),
                    "K": matrix.tolist(),
                }
            )
        write_dataset_version(input_root, staging, dataset_version, **additions)
        validation_status = "NOT_RUN"
        staging.rename(output_root)
        receipt = {
            "stage": "complete",
            "output_root": str(output_root),
            "configuration": config,
            "validation_status": validation_status,
            "videos": results,
            "added_streams": len(additions["streams"]),
            "source_streams": len(dataset.streams),
        }
        write_json(work_root / "status.json", receipt)
        return receipt
    except Exception as exc:
        write_json(
            work_root / "status.json",
            {"stage": "failed", "error": str(exc), "completed_videos": results},
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "input-root",
        "output-root",
        "work-root",
        "dataset-version",
        "code-version",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--focal", type=float, default=480.0)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    args = vars(parser.parse_args(argv))
    print(json.dumps(export_dataset(**args)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
