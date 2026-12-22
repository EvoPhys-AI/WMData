from __future__ import annotations

from copy import deepcopy
from dataclasses import make_dataclass
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_motion_blur import run
from wmdata_motion_blur.validate import validate_motion_blur_dataset


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): run.sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def build_base(root: Path, *, moving: bool = True) -> None:
    (root / "meta").mkdir(parents=True)
    (root / "dataset.json").write_bytes(run.canonical({
        "wmdata_version": "1.0", "dataset_id": "synthetic-stereo", "dataset_version": "v1",
        "storage_profile": "wmdata_base_storage_v1"}))
    write_table(root / "meta" / "trajectories.parquet", [
        {"trajectory_index": 0, "trajectory_id": "trajectory-0", "status": "ready"}])
    streams, provenance, files, extents = [], [], [], []
    count = 31
    times = np.arange(count) * 0.1
    timestamps = (np.arange(count, dtype=np.int64) * 100_000_000 + 200_000_000_000).tolist()
    for camera in ("left", "right"):
        yaw = np.clip(times - 0.8, 0, 0.4) * 160 if moving and camera == "left" else times * 0
        radians = np.radians(yaw)
        pose9 = [[0., 0., 0., float(np.cos(a)), float(np.sin(a)), 0.,
                  float(-np.sin(a)), float(np.cos(a)), 0.] for a in radians]
        for modality in ("rgb", "camera_pose", "camera_calibration"):
            stream_id = f"{modality}-{camera}"
            relative = f"data/{modality}/{camera}." + ("mp4" if modality == "rgb" else "parquet")
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if modality == "rgb":
                # Unit tests exercise metadata/report mapping, not a fabricated decoder.
                path.write_bytes(b"mock-full-video-" + camera.encode())
            elif modality == "camera_pose":
                pq.write_table(pa.table({"timestamp_ns": pa.array(timestamps, type=pa.int64()),
                                         "pose9": pa.array(pose9, type=pa.list_(pa.float32(), 9)),
                                         "status": pa.array(["valid"] * count),
                                         "fail_reason": pa.array([None] * count, type=pa.string())}), path)
            else:
                # Explicit synthetic intrinsics for this fixture's 32 x 24 pixel domain.
                pq.write_table(pa.table({
                    "timestamp_ns": pa.array([0], type=pa.int64()),
                    "image_width": pa.array([32], type=pa.int32()),
                    "image_height": pa.array([24], type=pa.int32()),
                    "fx": pa.array([24.0], type=pa.float64()),
                    "fy": pa.array([24.0], type=pa.float64()),
                    "cx": pa.array([15.5], type=pa.float64()),
                    "cy": pa.array([11.5], type=pa.float64()),
                    "status": pa.array(["valid"]),
                    "fail_reason": pa.array([None], type=pa.string()),
                }), path)
            sample_count = 1 if modality == "camera_calibration" else count
            streams.append({"stream_id": stream_id, "trajectory_index": 0, "modality": modality,
                            "schema_id": {"rgb": "rgb/frames@v1", "camera_pose": "camera_pose/pose9@v1",
                                          "camera_calibration": "camera_calibration/pinhole@v1"}[modality],
                            "sample_count": sample_count,
                            "timestamp_origin": "trajectory_anchor" if modality == "camera_calibration" else "sensor_capture",
                            "provenance_id": "prov-" + stream_id, "camera_frame_id": camera,
                            "pixel_domain_id": camera + "-pixels" if modality != "camera_pose" else None,
                            "side": None})
            provenance.append({"provenance_id": "prov-" + stream_id, "origin": "exact_conversion",
                               "method_id": "test/conversion@v1", "source_refs": [
                                   {"kind": "external_object", "namespace": "test-source",
                                    "object_id": stream_id, "checksum": None}]})
            video = {"video_codec": "h264", "video_width": 32, "video_height": 24,
                     "video_pixel_format": "yuv420p", "video_time_base_num": 1,
                     "video_time_base_den": 10, "video_gop_size": 1}
            files.append({"file_id": stream_id, "relative_path": relative,
                          "storage_type": "video" if modality == "rgb" else "parquet",
                          "content_type": "rgb_video" if modality == "rgb" else modality,
                          "format_version": "example_h264_v1" if modality == "rgb" else "parquet_aligned_v1",
                          "byte_size": path.stat().st_size, "checksum": "sha256:" + run.sha256(path),
                          **{k: v if modality == "rgb" else None for k, v in video.items()}})
            extents.append({"stream_id": stream_id, "logical_sample_start": 0,
                            "logical_sample_count": sample_count, "file_id": stream_id,
                            "row_group_id": 0 if modality != "rgb" else None,
                            "row_offset_in_group": None,
                            "video_pts_start": 0 if modality == "rgb" else None,
                            "video_frame_pts": list(range(count)) if modality == "rgb" else None,
                            "video_timestamp_ns": timestamps if modality == "rgb" else None})
    for name, rows in (("streams", streams), ("provenance", provenance), ("files", files), ("extents", extents)):
        write_table(root / "meta" / f"{name}.parquet", rows)


def video_report(item: dict, *, accepted: bool = True) -> dict:
    pts = item["video_pts_s"]
    decisions = []
    for candidate in item["candidates"]:
        indices = [i for i, t in enumerate(pts) if candidate["start_s"] <= t < candidate["end_s"]]
        first = indices[len(indices) // 2]
        evidence = {"start_s": pts[first], "end_s": pts[first + 2]} if accepted else None
        decisions.append({"candidate": candidate, "accepted": accepted, "evidence": evidence,
                          "interval_summary": {"frame_count": len(indices)}})
    return {"relative_path": item["relative_path"], "motion_blur_status": "detected" if accepted else "not_detected",
            "first_frame_pts_s": item["first_frame_pts_s"],
            "unknown_reason": None, "quality_trace": {"frame_timestamps_s": pts,
                "frame_end_timestamps_s": pts[1:] + [item["duration_s"]]}, "decisions": decisions}


def detector_config() -> dict:
    return {"quality": {"resize_short_edge": 448, **{name + "_sha256": value
                         for name, value in run.FROZEN_MODELS.items()}}, "temporal": run.FROZEN_TEMPORAL,
            "visual_evidence": run.FROZEN_VISUAL, "cvcuda_cpu_fallback": run.FROZEN_FALLBACK}


def prepare_report(base: Path, candidates: Path):
    run.prepare(base, candidates)
    document, items = run.load_candidates(base, candidates)
    report = {"candidate_report_sha256": run.sha256(candidates), "base_input": document["base_input"],
              "detector_code_version": "sha256:" + "a" * 64, "config": detector_config(),
              "videos": [video_report(item) for item in items if item["candidates"]]}
    report_path = candidates.with_name("report.json")
    report_path.write_bytes(run.canonical(report))
    return base, candidates, document, items, report_path


@pytest.fixture
def prepared(tmp_path: Path):
    base = tmp_path / "base"
    build_base(base)
    return prepare_report(base, tmp_path / "evidence" / "candidates.json")


def do_integrate(prepared, tmp_path: Path):
    base, candidates, _, _, report_path = prepared
    return run.integrate(base, candidates, report_path, tmp_path / "dataset",
                         "test1", tmp_path / "import-evidence")


def test_dataset_stereo_labels_and_reuse_leave_base_unchanged(prepared, tmp_path):
    base, candidates, _, items, _ = prepared
    before = tree(base)
    result = do_integrate(prepared, tmp_path)
    assert result["motion_blur_stream_count"] == 2
    assert result["labels"]["true"] == 2
    assert result["labels"] == {"true": 2, "false": 60, "unknown": 0}
    summaries = run.read_json(Path(result["label_summary"]))["streams"]
    assert summaries["rgb-right"] == {
        "sample_count": 31, "pose_gate_negative": 31, "visual_evaluated": 0,
        "visual_negative": 0, "visual_positive": 0, "unknown": 0,
        "unknown_reasons": {"before_pose_coverage": 0, "after_pose_coverage": 0, "pose_coverage_gap": 0},
        "unknown_ranges": []}
    left = summaries["rgb-left"]
    assert left["visual_positive"] == 2
    assert left["visual_evaluated"] == left["visual_negative"] + 2
    assert left["pose_gate_negative"] + left["visual_evaluated"] == 31
    dataset = tmp_path / "dataset"
    assert validate_motion_blur_dataset(base, dataset).ok
    assert run.read_json(dataset / "dataset.json")["dataset_version"] == "test1"
    assert not (dataset / "annotation-set.json").exists()
    assert not (dataset / "extensions").exists()
    streams = pq.read_table(dataset / "meta/streams.parquet").to_pylist()
    assert len({s["stream_id"] for s in streams}) == 8
    assert {s["stream_id"] for s in streams if s["modality"] != "quality"} == {
        "rgb-left", "rgb-right", "camera_pose-left", "camera_pose-right",
        "camera_calibration-left", "camera_calibration-right"}
    files = pq.read_table(dataset / "meta/files.parquet").to_pylist()
    assert len({f["relative_path"] for f in files}) == 8
    for row in files:
        if row["content_type"] != run.CONTENT_TYPE:
            assert run.sha256(dataset / row["relative_path"]) == run.sha256(base / row["relative_path"])
            continue
        payload = pq.read_table(dataset / row["relative_path"])
        assert payload.column_names == ["timestamp_ns", "motion_blur"]
        assert payload["timestamp_ns"].to_pylist() == items[0]["timestamp_ns"]
    dataset_before = tree(dataset)
    run.prepare(base, candidates)
    assert do_integrate(prepared, tmp_path) == result
    assert tree(dataset) == dataset_before
    assert tree(base) == before


def test_no_candidates_requires_no_detector_and_is_all_false(tmp_path):
    base, candidates = tmp_path / "base", tmp_path / "evidence/candidates.json"
    build_base(base, moving=False)
    assert run.prepare(base, candidates)["candidate_videos"] == 0
    result = run.integrate(base, candidates, None, tmp_path / "dataset", "v2", tmp_path / "run")
    assert result["labels"] == {"true": 0, "false": 62, "unknown": 0}


def test_v2_results_coexist_with_unchanged_legacy_v1_streams(tmp_path):
    base, legacy = tmp_path / "base", tmp_path / "legacy"
    build_base(base, moving=False)
    _, items = run.candidate_document(base)
    rows = {name: [] for name in ("streams", "provenance", "files", "extents")}
    for item in items:
        rgb = item["rgb"]
        stream_id = "legacy-" + rgb["stream_id"]
        relative = f"data/quality/motion_blur/{stream_id}.parquet"
        path = legacy / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        # A saved v1 static recording has no visual candidates: all unknown.
        pq.write_table(pa.table({"timestamp_ns": pa.array(item["timestamp_ns"], type=pa.int64()),
                                 "motion_blur": ["unknown"] * rgb["sample_count"]}), path)
        rows["streams"].append({**rgb, "stream_id": stream_id, "modality": "quality",
                                "schema_id": "quality/motion_blur@v1", "provenance_id": stream_id})
        rows["provenance"].append({"provenance_id": stream_id, "origin": "derived",
                                   "method_id": "evophys/motion_blur_pose_gated_visual@v1",
                                   "code_version": "legacy-code", "config_digest": "legacy-config",
                                   "source_refs": [{"kind": "wmdata_stream", "namespace": "wmdata:synthetic-stereo:v1",
                                                    "object_id": stream, "checksum": None}
                                                   for stream in (rgb["stream_id"], item["pose"]["stream_id"])]})
        rows["files"].append({"file_id": stream_id, "relative_path": relative, "storage_type": "parquet",
                              "content_type": run.CONTENT_TYPE, "format_version": "parquet_aligned_v1",
                              "byte_size": path.stat().st_size, "checksum": "sha256:" + run.sha256(path)})
        rows["extents"].append({"stream_id": stream_id, "file_id": stream_id, "row_group_id": 0,
                                "logical_sample_start": 0, "logical_sample_count": rgb["sample_count"]})
    run.dataset_output.write_dataset_version(base, legacy, "legacy", **rows)
    assert run.validate_dataset(legacy).ok
    before = tree(legacy)
    prepared = prepare_report(legacy, tmp_path / "evidence/candidates.json")
    result = do_integrate(prepared, tmp_path)
    assert result["labels"] == {"true": 0, "false": 62, "unknown": 0}
    output = tmp_path / "dataset"
    assert validate_motion_blur_dataset(legacy, output).ok
    streams = pq.read_table(output / "meta/streams.parquet").to_pylist()
    assert sum(s["schema_id"] == "quality/motion_blur@v1" for s in streams) == 2
    assert sum(s["schema_id"] == "quality/motion_blur@v2" for s in streams) == 2
    for row in rows["files"]:
        relative = row["relative_path"]
        assert (output / relative).read_bytes() == (legacy / relative).read_bytes()
        assert pq.read_table(output / relative)["motion_blur"].to_pylist() == ["unknown"] * 31
    assert tree(legacy) == before


def test_same_version_is_rejected_before_writing(prepared, tmp_path):
    base, candidates, _, _, report = prepared
    with pytest.raises(ValueError, match="must differ"):
        run.integrate(base, candidates, report, tmp_path / "dataset", "v1", tmp_path / "run")
    assert not (tmp_path / "dataset.incomplete").exists()
    assert not (tmp_path / "run").exists()


def test_existing_motion_blur_is_preserved_and_not_selected_as_new(prepared, tmp_path):
    do_integrate(prepared, tmp_path)
    source = tmp_path / "dataset"
    before = tree(source)
    again = prepare_report(source, tmp_path / "next-evidence/candidates.json")
    result = run.integrate(source, again[1], again[-1], tmp_path / "dataset-next",
                           "test2", tmp_path / "next-import")
    assert result["motion_blur_stream_count"] == 2
    rows = pq.read_table(tmp_path / "dataset-next/meta/streams.parquet").to_pylist()
    assert sum(row["schema_id"] == run.SCHEMA_ID for row in rows) == 4
    assert validate_motion_blur_dataset(source, tmp_path / "dataset-next").ok
    assert tree(source) == before


@pytest.mark.parametrize("mutation", ["label", "timestamp", "rgb_reference", "pose_reference"])
def test_dataset_audit_rejects_wrong_payload_or_input_binding(prepared, tmp_path, mutation):
    do_integrate(prepared, tmp_path)
    output = tmp_path / "dataset"
    if mutation in {"label", "timestamp"}:
        files = pq.read_table(output / "meta/files.parquet").to_pylist()
        row = next(row for row in files if row["content_type"] == run.CONTENT_TYPE)
        path = output / row["relative_path"]
        table = pq.read_table(path)
        column = "motion_blur" if mutation == "label" else "timestamp_ns"
        values = table[column].to_pylist()
        values[0] = "uncertain" if mutation == "label" else values[0] + 1
        index = table.schema.get_field_index(column)
        table = table.set_column(index, column, pa.array(values, type=table[column].type))
        pq.write_table(table, path)
        row.update(byte_size=path.stat().st_size, checksum="sha256:" + run.sha256(path))
        write_table(output / "meta/files.parquet", files)
    else:
        rows = pq.read_table(output / "meta/provenance.parquet").to_pylist()
        row = next(row for row in rows if row.get("method_id") == run.METHOD_ID)
        ref = next(ref for ref in row["source_refs"] if ref["kind"] == "wmdata_stream"
                   and ref["object_id"].startswith("rgb-" if mutation == "rgb_reference" else "camera_pose-"))
        ref["object_id"] = ref["object_id"].replace("left", "right")
        write_table(output / "meta/provenance.parquet", rows)
    report = validate_motion_blur_dataset(prepared[0], output)
    assert not report.ok


def test_config_digest_is_shared_across_inputs_but_reports_remain_traceable(tmp_path):
    configs, reports = set(), set()
    for index in range(2):
        base = tmp_path / f"base-{index}"
        build_base(base)
        candidates = tmp_path / f"evidence-{index}" / "candidates.json"
        run.prepare(base, candidates)
        document, items = run.load_candidates(base, candidates)
        report = {"candidate_report_sha256": run.sha256(candidates), "base_input": document["base_input"],
                  "detector_code_version": "sha256:" + "a" * 64, "config": detector_config(),
                  "videos": [video_report(item, accepted=index == 0) for item in items if item["candidates"]]}
        report_path = candidates.with_name("report.json")
        report_path.write_bytes(run.canonical(report))
        report_checksum = "sha256:" + run.sha256(report_path)
        reports.add(report_checksum)
        output = tmp_path / f"dataset-{index}"
        run.integrate(base, candidates, report_path, output, "v2", tmp_path / f"import-{index}")
        for row in pq.read_table(output / "meta/provenance.parquet").to_pylist():
            if row["method_id"] != run.METHOD_ID:
                continue
            configs.add(row["config_digest"])
            assert row["method_id"] == run.METHOD_ID
            assert row["origin"] == "derived"
            assert all(ref["namespace"] == "wmdata:synthetic-stereo:v2"
                       for ref in row["source_refs"] if ref["kind"] == "wmdata_stream")
            assert {"kind": "external_object", "namespace": "motion-blur-detector-report",
                    "object_id": str(report_path), "checksum": report_checksum} in row["source_refs"]
    assert len(reports) == 2
    assert len(configs) == 1


@pytest.mark.parametrize("mutation", ["missing_video", "missing_decision", "failed_video", "failed_decision", "unknown_reason",
                                     "range", "nonfinite", "pts", "count", "candidate_id", "unknown_video"])
def test_bad_reports_never_publish_false(prepared, tmp_path, mutation):
    _, _, _, _, report_path = prepared
    report = run.read_json(report_path)
    video = report["videos"][0]
    if mutation == "missing_video":
        report["videos"] = []
    elif mutation == "missing_decision":
        video["decisions"] = []
    elif mutation == "failed_video":
        video["motion_blur_status"] = "failed"
    elif mutation == "failed_decision":
        video["decisions"][0]["status"] = "failed"
    elif mutation == "unknown_reason":
        video["unknown_reason"] = "insufficient_visual_evidence"
    elif mutation == "range":
        video["decisions"][0]["evidence"]["end_s"] = 300.0
    elif mutation == "nonfinite":
        video["quality_trace"]["frame_timestamps_s"][0] = float("nan")
    elif mutation == "pts":
        video["quality_trace"]["frame_timestamps_s"][1] += 0.01
    elif mutation == "count":
        video["decisions"][0]["interval_summary"]["frame_count"] += 1
    elif mutation == "candidate_id":
        video["decisions"][0]["candidate"]["candidate_id"] = "another-camera"
    elif mutation == "unknown_video":
        report["videos"].append({"relative_path": "another-camera.mp4"})
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        do_integrate(prepared, tmp_path)
    assert not (tmp_path / "dataset").exists()
    assert not (tmp_path / "dataset.incomplete").exists()


@pytest.mark.parametrize("changed", ["video", "pose", "metadata", "candidates", "report"])
def test_changed_input_cannot_reuse_completed_dataset(prepared, tmp_path, changed):
    base, candidates, _, _, report_path = prepared
    do_integrate(prepared, tmp_path)
    snapshot = tree(tmp_path / "dataset")
    if changed == "video":
        path = base / "data/rgb/left.mp4"
        data = path.read_bytes() + b"changed"
        path.unlink()  # Replace a source object without modifying shared hardlinks.
        path.write_bytes(data)
    elif changed == "pose":
        path = base / "data/camera_pose/left.parquet"
        data = path.read_bytes() + b"changed"
        path.unlink()
        path.write_bytes(data)
    elif changed == "metadata":
        manifest = run.read_json(base / "dataset.json")
        manifest["dataset_version"] = "v2"
        (base / "dataset.json").write_bytes(run.canonical(manifest))
    elif changed == "candidates":
        value = run.read_json(candidates)
        value["videos"][0]["candidates"][0]["start_s"] += 0.01
        candidates.write_bytes(run.canonical(value))
    else:
        value = run.read_json(report_path)
        value["config"]["unrelated_extra"] = "changed"
        report_path.write_bytes(run.canonical(value))
    with pytest.raises(ValueError):
        do_integrate(prepared, tmp_path)
    assert tree(tmp_path / "dataset") == snapshot


def test_interrupted_import_resumes_without_rewriting_finished_payload(prepared, tmp_path, monkeypatch):
    real_install = run.install
    written = []

    def interrupt(path, data, scratch):
        if "data/quality" in path.as_posix():
            if written:
                raise InterruptedError("simulated interruption")
            real_install(path, data, scratch)
            written.append(path)
        else:
            real_install(path, data, scratch)

    monkeypatch.setattr(run, "install", interrupt)
    with pytest.raises(InterruptedError):
        do_integrate(prepared, tmp_path)
    assert written[0].is_file()
    inode = written[0].stat().st_ino
    assert not (tmp_path / "dataset").exists()
    monkeypatch.setattr(run, "install", real_install)
    do_integrate(prepared, tmp_path)
    published = tmp_path / "dataset" / written[0].relative_to(tmp_path / "dataset.incomplete")
    assert published.stat().st_ino == inode


def test_corrupt_completed_payload_is_refused(prepared, tmp_path):
    do_integrate(prepared, tmp_path)
    payload = next((tmp_path / "dataset/data/quality/motion_blur").rglob("*.parquet"))
    payload.write_bytes(payload.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="conflicts"):
        do_integrate(prepared, tmp_path)


def test_changed_completed_provenance_is_refused_without_repair(prepared, tmp_path):
    do_integrate(prepared, tmp_path)
    path = tmp_path / "dataset/meta/provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    next(row for row in rows if row["method_id"] == run.METHOD_ID)["config_digest"] = "sha256:" + "b" * 64
    write_table(path, rows)
    before = tree(tmp_path / "dataset")
    with pytest.raises(ValueError, match="provenance conflicts"):
        do_integrate(prepared, tmp_path)
    assert tree(tmp_path / "dataset") == before


def test_outputs_inside_base_and_unowned_stage_are_rejected(prepared, tmp_path):
    base, candidates, _, _, report_path = prepared
    with pytest.raises(ValueError, match="outside.*the Base"):
        run.prepare(base, base / "evidence.json")
    with pytest.raises(ValueError, match="outside.*the Base"):
        run.integrate(base, candidates, report_path, base / "dataset", "v2", tmp_path / "run")
    (tmp_path / "dataset.incomplete").mkdir()
    with pytest.raises(ValueError, match="without matching run evidence"):
        do_integrate(prepared, tmp_path)


def test_pose_gate_frozen_threshold_and_padding():
    times = np.arange(30) * 0.1
    def poses(speed):
        angles = np.radians(times * speed)
        return [[0, 0, 0, np.cos(a), np.sin(a), 0, -np.sin(a), np.cos(a), 0] for a in angles]
    assert run.frozen_pose_candidates(poses(80), times, 3.0) == []
    candidate, = run.frozen_pose_candidates(poses(100), times, 3.0)
    assert candidate["start_s"] == 0
    assert candidate["end_s"] == 3.0
    assert candidate["peak_speed_deg_s"] == pytest.approx(100)


def test_disjoint_segments_do_not_mark_gap_as_blur(prepared):
    item = next(i for i in prepared[3] if i["candidates"])
    report = video_report(item)
    pts = item["video_pts_s"]
    candidate = item["candidates"][0]
    indices = [i for i, t in enumerate(pts) if candidate["start_s"] <= t < candidate["end_s"]]
    first, last = indices[1], indices[-2]
    report["decisions"][0]["evidence"] = {"segments": [
        {"start_s": pts[first], "end_s": pts[first + 1]},
        {"start_s": pts[last], "end_s": pts[last + 1]}]}
    labels = run.labels_for_video(item, report)
    assert labels[first] == labels[last] == "true"
    assert labels[first + 1] == "false"


def test_successful_negative_and_pose_gate_cover_all_supported_frames(prepared):
    item = next(i for i in prepared[3] if i["candidates"])
    labels = run.labels_for_video(item, video_report(item, accepted=False))
    assert labels == ["false"] * 31
    assert 0 < run.label_summary(item, labels)["visual_evaluated"] < 31


def test_candidate_cannot_label_frames_without_pose_coverage(prepared):
    item = deepcopy(next(i for i in prepared[3] if i["candidates"]))
    item["pose_coverage"]["segments"] = [{"rgb_frame_start": 8, "rgb_frame_stop": 13}]
    with pytest.raises(ValueError, match="outside valid pose coverage"):
        run.labels_for_video(item, video_report(item))


@pytest.fixture
def fake_detector(prepared, tmp_path, monkeypatch):
    source = tmp_path / "video_preprocess"
    folder = source / "motion_blur"
    folder.mkdir(parents=True)
    for name in ("config", "pipeline", "detector", "models"):
        (folder / f"{name}.py").write_text(f"# fake {name} for control-flow tests\n")
    value = detector_config()
    checksums = {}
    for name in ("encoder", "regressor"):
        path = tmp_path / (name + ".pth")
        path.write_bytes(b"fake model bytes: " + name.encode())
        checksums[name] = run.sha256(path)
        value["quality"][name + "_weights"] = str(path)
        value["quality"][name + "_sha256"] = checksums[name]
    monkeypatch.setattr(run, "FROZEN_MODELS", checksums)
    Config = make_dataclass("Config", [(name, dict) for name in value])
    config = Config(**value)
    Candidate = make_dataclass("Candidate", [("start_s", float), ("end_s", float), ("candidate_id", str)])
    items = {item["relative_path"]: item for item in prepared[3]}
    monkeypatch.setattr(run, "first_video_pts", lambda path: items[path.relative_to(prepared[0]).as_posix()]["first_frame_pts_s"])
    calls = []
    def score(base, document, config, *, scorer):
        relative = document["videos"][0]["relative_path"]
        calls.append(relative)
        return {"videos": [{"relative_path": relative}]}
    def evaluate(record, candidates, config):
        item = items[record["relative_path"]]
        pts = item["video_pts_s"]
        return SimpleNamespace(trace=SimpleNamespace(frame_starts_s=pts,
            frame_ends_s=pts[1:] + [item["duration_s"]]), results=[
                SimpleNamespace(candidate=c, segments=[], is_motion_blurred=False,
                    interval_frame_count=sum(c.start_s <= t < c.end_s for t in pts)) for c in candidates])
    modules = {
        "config": SimpleNamespace(__file__=str(folder / "config.py"), load_motion_blur_config=lambda path: config),
        "pipeline": SimpleNamespace(score_candidate_videos=score, ArniqaCsiqScorer=lambda config: object(),
            refine_borderline_cvcuda_scores=lambda scores, candidates, **kwargs: (scores, {})),
        "detector": SimpleNamespace(detect_motion_blur=evaluate),
        "models": SimpleNamespace(MotionBlurCandidate=Candidate),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, "video_preprocess.motion_blur." + name, module)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("# config loaded by fake module\n")
    return source, config_path, calls


def test_detect_bridge_and_complete_resume(prepared, tmp_path, fake_detector):
    base, candidates, document, items, _ = prepared
    source, config_path, calls = fake_detector
    output = tmp_path / "detector/report.json"
    first = run.detect(base, candidates, source, config_path, output)
    assert first["reused"] is False and len(calls) == 1
    report = run.read_json(output)
    labels = run.report_labels(document, items, report, candidates)
    assert "false" in labels["rgb-left"]
    assert set(labels["rgb-right"]) == {"false"}
    assert run.detect(base, candidates, source, config_path, output)["reused"] is True
    assert len(calls) == 1


@pytest.mark.parametrize("changed", ["code", "model"])
def test_detector_runtime_changes_refuse_reuse(prepared, tmp_path, fake_detector, changed):
    base, candidates = prepared[:2]
    source, config_path, calls = fake_detector
    output = tmp_path / "detector/report.json"
    run.detect(base, candidates, source, config_path, output)
    target = source / "motion_blur/detector.py" if changed == "code" else tmp_path / "encoder.pth"
    target.write_bytes(target.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="conflicts|checksum mismatch"):
        run.detect(base, candidates, source, config_path, output)
    assert len(calls) == 1


def test_detection_interruption_reuses_completed_video(prepared, tmp_path, fake_detector, monkeypatch):
    base, candidates = prepared[:2]
    source, config_path, calls = fake_detector
    output = tmp_path / "detector/report.json"
    real_install = run.install
    def interrupt(path, data, scratch):
        if path == output:
            raise InterruptedError("simulated interruption before combined report")
        real_install(path, data, scratch)
    monkeypatch.setattr(run, "install", interrupt)
    with pytest.raises(InterruptedError):
        run.detect(base, candidates, source, config_path, output)
    assert len(calls) == 1 and not output.exists()
    monkeypatch.setattr(run, "install", real_install)
    run.detect(base, candidates, source, config_path, output)
    assert len(calls) == 1


def test_detection_interruption_after_report_publish_recovers_receipt(prepared, tmp_path, fake_detector, monkeypatch):
    base, candidates = prepared[:2]
    source, config_path, calls = fake_detector
    output = tmp_path / "detector/report.json"
    real_install = run.install
    def interrupt(path, data, scratch):
        if path.name == "complete.json":
            raise InterruptedError("simulated interruption before receipt")
        real_install(path, data, scratch)
    monkeypatch.setattr(run, "install", interrupt)
    with pytest.raises(InterruptedError):
        run.detect(base, candidates, source, config_path, output)
    assert len(calls) == 1 and output.exists()
    monkeypatch.setattr(run, "install", real_install)
    run.detect(base, candidates, source, config_path, output)
    assert len(calls) == 1


def test_frozen_detector_settings_are_required(prepared, tmp_path):
    report_path = prepared[-1]
    report = run.read_json(report_path)
    report["config"]["visual_evidence"]["quality_drop_min"] = 0.001
    report_path.write_bytes(run.canonical(report))
    with pytest.raises(ValueError, match="frozen v1"):
        do_integrate(prepared, tmp_path)


def test_missing_completed_dataset_file_is_not_recreated(prepared, tmp_path):
    do_integrate(prepared, tmp_path)
    payload = next((tmp_path / "dataset/data/quality/motion_blur").rglob("*.parquet"))
    payload.unlink()
    with pytest.raises(ValueError, match="published Dataset"):
        do_integrate(prepared, tmp_path)
    assert not payload.exists()


def test_different_timestamp_origins_and_asynchronous_pose_are_supported(tmp_path):
    base = tmp_path / "base"
    build_base(base)
    streams = pq.read_table(base / "meta/streams.parquet").to_pylist()
    files = pq.read_table(base / "meta/files.parquet").to_pylist()
    for stream in streams:
        if stream["modality"] == "rgb":
            stream["timestamp_origin"] = "container_pts"
        elif stream["modality"] == "camera_pose":
            stream["timestamp_origin"] = "synchronized_capture"
    write_table(base / "meta/streams.parquet", streams)
    for row in files:
        if row["content_type"] != "camera_pose":
            continue
        path = base / row["relative_path"]
        table = pq.read_table(path)
        timestamps = [200_000_000_000 + i * 100_470_000 for i in range(table.num_rows)]
        table = table.set_column(0, "timestamp_ns", pa.array(timestamps, type=pa.int64()))
        pq.write_table(table, path)
        row.update(checksum="sha256:" + run.sha256(path), byte_size=path.stat().st_size)
    write_table(base / "meta/files.parquet", files)
    prepared = prepare_report(base, tmp_path / "evidence/candidates.json")
    before = tree(base)
    assert do_integrate(prepared, tmp_path)["labels"]["true"] == 2
    assert tree(base) == before


def test_nonzero_first_pts_is_normalized_per_camera_and_still_verified(tmp_path):
    base = tmp_path / "base"
    build_base(base)
    files = pq.read_table(base / "meta/files.parquet").to_pylist()
    for row in files:
        if row["content_type"] == "rgb_video":
            row.update(video_time_base_num=1, video_time_base_den=1_000_000)
    write_table(base / "meta/files.parquet", files)
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for extent in extents:
        if extent["stream_id"].startswith("rgb-"):
            first = 131_000 if extent["stream_id"] == "rgb-left" else 263_000
            extent["video_pts_start"] = first
            extent["video_frame_pts"] = [first + i * 100_000 for i in range(31)]
    write_table(base / "meta/extents.parquet", extents)
    prepared = prepare_report(base, tmp_path / "evidence/candidates.json")
    items = prepared[3]
    assert [item["first_frame_pts_s"] for item in items] == pytest.approx([0.131, 0.263])
    assert all(item["video_pts_s"][0] == 0 for item in items)
    assert do_integrate(prepared, tmp_path)["labels"]["true"] == 2
    item = items[0]
    report = video_report(item)
    report["quality_trace"]["frame_timestamps_s"] = [p + 0.131 for p in item["video_pts_s"]]
    with pytest.raises(ValueError, match="frame count/PTS"):
        run.labels_for_video(item, report)
    report = video_report(item)
    report["first_frame_pts_s"] = 0
    with pytest.raises(ValueError, match="first decoded PTS"):
        run.labels_for_video(item, report)


def test_canonical_candidates_map_by_exact_frame_membership_not_pts_equality(tmp_path):
    base = tmp_path / "base"
    build_base(base)
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for extent in extents:
        if extent["stream_id"].startswith("rgb-"):
            extent["video_frame_pts"] = np.cumsum([0] + [1, 2] * 15).tolist()
    write_table(base / "meta/extents.parquet", extents)
    prepared = prepare_report(base, tmp_path / "evidence/candidates.json")
    item = prepared[3][0]
    canonical_times = (np.array(item["timestamp_ns"]) - item["timestamp_ns"][0]) / 1e9
    decoder_pts = np.array(item["video_pts_s"])
    assert np.max(np.abs(canonical_times - decoder_pts)) > 1
    for candidate in item["candidates"]:
        original = candidate["canonical_interval_s"]
        expected = (canonical_times >= original["start_s"]) & (canonical_times < original["end_s"])
        mapped = (decoder_pts >= candidate["start_s"]) & (decoder_pts < candidate["end_s"])
        assert np.array_equal(expected, mapped)
    labels = run.labels_for_video(item, video_report(item, accepted=False))
    assert labels == ["false"] * 31
    assert run.label_summary(item, labels)["visual_evaluated"] == int(expected.sum())


def test_matching_origin_labels_do_not_excuse_disjoint_canonical_times(tmp_path):
    base = tmp_path / "base"
    build_base(base)
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for extent in extents:
        if extent["stream_id"].startswith("rgb-"):
            extent["video_timestamp_ns"] = [t + 100_000_000_000 for t in extent["video_timestamp_ns"]]
    write_table(base / "meta/extents.parquet", extents)
    with pytest.raises(ValueError, match="pose timestamps do not overlap"):
        run.prepare(base, tmp_path / "evidence/candidates.json")


def test_shifted_locator_is_rejected_before_detector_inference(prepared, tmp_path, fake_detector, monkeypatch):
    base, candidates = prepared[:2]
    source, config_path, calls = fake_detector
    monkeypatch.setattr(run, "first_video_pts", lambda path: 0.131)
    with pytest.raises(ValueError, match="first decoded PTS"):
        run.detect(base, candidates, source, config_path, tmp_path / "detector/report.json")
    assert not calls


def test_pts_conversion_exactly_matches_decoder_fraction_arithmetic(tmp_path):
    base = tmp_path / "base"
    build_base(base)
    ticks = [131 + 33 * i for i in range(31)]
    files = pq.read_table(base / "meta/files.parquet").to_pylist()
    for row in files:
        if row["content_type"] == "rgb_video":
            row.update(video_time_base_num=1, video_time_base_den=1000)
    write_table(base / "meta/files.parquet", files)
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for extent in extents:
        if extent["stream_id"].startswith("rgb-"):
            extent.update(video_pts_start=ticks[0], video_frame_pts=ticks)
    write_table(base / "meta/extents.parquet", extents)
    _, items = run.candidate_document(base)
    expected = np.array([float(tick * Fraction(1, 1000)) for tick in ticks])
    expected -= expected[0]
    assert all(np.array_equal(item["video_pts_s"], expected) for item in items)


def test_one_ulp_candidate_shift_with_equal_frame_count_is_rejected(prepared):
    ticks = [131 + 33 * i for i in range(31)]
    old = np.array(ticks, dtype=float) * 0.001
    old -= old[0]
    decoded = np.array([float(tick * Fraction(1, 1000)) for tick in ticks])
    decoded -= decoded[0]
    item = deepcopy(prepared[3][0])
    item.update(video_pts_s=old.tolist(), duration_s=float(old[-1] + 0.033), first_frame_pts_s=0.131,
                candidates=[{"candidate_id": "rounding", "start_s": old[17], "end_s": old[21]}])
    expected_mask = (old >= old[17]) & (old < old[21])
    actual_mask = (decoded >= old[17]) & (decoded < old[21])
    assert np.flatnonzero(expected_mask).tolist() == [17, 18, 19, 20]
    assert np.flatnonzero(actual_mask).tolist() == [18, 19, 20, 21]
    assert expected_mask.sum() == actual_mask.sum() == 4
    assert np.max(np.abs(decoded - old)) < 1e-6
    report = video_report(item, accepted=False)
    report["quality_trace"] = {"frame_timestamps_s": decoded.tolist(),
                               "frame_end_timestamps_s": decoded[1:].tolist() + [item["duration_s"]]}
    with pytest.raises(ValueError, match="frame membership"):
        run.labels_for_video(item, report)
    item["video_pts_s"] = decoded.tolist()
    item["candidates"][0].update(start_s=decoded[17], end_s=decoded[21])
    labels = run.labels_for_video(item, video_report(item, accepted=False))
    assert labels == ["false"] * 31
    assert run.label_summary(item, labels)["visual_evaluated"] == 4


def test_accepted_segment_uses_actual_decoded_frame_indices(prepared):
    item = deepcopy(prepared[3][0])
    pts = np.array(item["video_pts_s"])
    decoded = pts.copy()
    decoded[[10, 14]] = np.nextafter(decoded[[10, 14]], np.inf)
    item["candidates"] = [{"candidate_id": "segment-rounding", "start_s": 0.85, "end_s": 1.55}]
    report = video_report(item)
    report["quality_trace"] = {"frame_timestamps_s": decoded.tolist(),
                               "frame_end_timestamps_s": decoded[1:].tolist() + [item["duration_s"]]}
    report["decisions"][0]["evidence"] = {"start_s": float(decoded[10]), "end_s": float(decoded[14])}
    old_mask = (pts >= decoded[10]) & (pts < decoded[14])
    assert np.flatnonzero(old_mask).tolist() == [11, 12, 13, 14]
    labels = run.labels_for_video(item, report)
    assert [i for i, label in enumerate(labels) if label == "true"] == [10, 11, 12, 13]


@pytest.mark.parametrize("moving", [True, False])
def test_partial_pose_coverage_never_labels_unobserved_head_or_tail(tmp_path, moving):
    base = tmp_path / "base"
    build_base(base, moving=moving)
    streams = pq.read_table(base / "meta/streams.parquet").to_pylist()
    files = pq.read_table(base / "meta/files.parquet").to_pylist()
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for stream in streams:
        if stream["modality"] == "camera_pose":
            stream["sample_count"] = 5
    for row in files:
        if row["content_type"] == "camera_pose":
            path = base / row["relative_path"]
            # Pose samples at RGB indices 8..12 only; the moving left camera
            # still crosses the frozen gate and its padding covers both ends.
            table = pq.read_table(path).slice(8, 5)
            pq.write_table(table, path)
            row.update(checksum="sha256:" + run.sha256(path), byte_size=path.stat().st_size)
    for extent in extents:
        if extent["stream_id"].startswith("camera_pose-"):
            extent["logical_sample_count"] = 5
    for name, rows in (("streams", streams), ("files", files), ("extents", extents)):
        write_table(base / "meta" / f"{name}.parquet", rows)
    prepared = prepare_report(base, tmp_path / "evidence/candidates.json")
    document, items = prepared[2:4]
    before = tree(base)
    for item, audit in zip(items, document["inventory"]):
        coverage = audit["pose_coverage"]
        assert coverage["rgb_frame_start"] == 8 and coverage["rgb_frame_stop"] == 13
        assert coverage["start_timestamp_ns"] == item["timestamp_ns"][8]
        assert coverage["end_timestamp_ns"] == item["timestamp_ns"][12]
        if item["candidates"]:
            original = item["candidates"][0]["canonical_interval_s"]
            assert original["start_s"] < 0.8 and original["end_s"] > 1.2
            labels = run.labels_for_video(item, video_report(item, accepted=False))
            assert [i for i, label in enumerate(labels) if label == "false"] == list(range(8, 13))
        else:
            assert run.labels_for_video(item, None) == ["unknown"] * 8 + ["false"] * 5 + ["unknown"] * 18
    assert bool(document["videos"]) == moving
    result = do_integrate(prepared, tmp_path)
    for summary in run.read_json(Path(result["label_summary"]))["streams"].values():
        assert summary["unknown"] == 26
        assert summary["unknown_reasons"] == {
            "before_pose_coverage": 8, "after_pose_coverage": 18, "pose_coverage_gap": 0}
        assert summary["unknown_ranges"] == [
            {"rgb_frame_start": 0, "rgb_frame_stop": 8, "reason": "before_pose_coverage"},
            {"rgb_frame_start": 13, "rgb_frame_stop": 31, "reason": "after_pose_coverage"}]
    for path in (tmp_path / "dataset/data/quality/motion_blur").rglob("*.parquet"):
        labels = pq.read_table(path)["motion_blur"].to_pylist()
        assert labels[:8] == ["unknown"] * 8
        assert labels[13:] == ["unknown"] * 18
    assert tree(base) == before


def test_genego_sized_tail_timestamp_residual_is_unknown_without_extrapolation(tmp_path):
    base = tmp_path / "base"
    build_base(base, moving=False)
    files = pq.read_table(base / "meta/files.parquet").to_pylist()
    for row in files:
        if row["content_type"] != "camera_pose":
            continue
        path = base / row["relative_path"]
        table = pq.read_table(path)
        timestamps = table["timestamp_ns"].to_pylist()
        # The real GenEgo canary's final RGB is 19,952 ns after its last pose.
        timestamps[-1] -= 19_952
        table = table.set_column(0, "timestamp_ns", pa.array(timestamps, type=pa.int64()))
        pq.write_table(table, path)
        row.update(checksum="sha256:" + run.sha256(path), byte_size=path.stat().st_size)
    write_table(base / "meta/files.parquet", files)
    candidates = tmp_path / "evidence/candidates.json"
    assert run.prepare(base, candidates)["candidate_videos"] == 0
    document = run.read_json(candidates)
    assert all(item["pose_coverage"]["rgb_frame_stop"] == 30 for item in document["inventory"])
    result = run.integrate(base, candidates, None, tmp_path / "dataset", "v2", tmp_path / "run")
    assert result["labels"] == {"true": 0, "false": 60, "unknown": 2}
    for summary in run.read_json(Path(result["label_summary"]))["streams"].values():
        assert summary["unknown_reasons"]["after_pose_coverage"] == 1
        assert summary["pose_gate_negative"] == 30


def replace_poses(base: Path, timestamps: list[int], statuses: list[str], poses: list) -> None:
    streams = pq.read_table(base / "meta/streams.parquet").to_pylist()
    files = pq.read_table(base / "meta/files.parquet").to_pylist()
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for stream in streams:
        if stream["modality"] == "camera_pose":
            stream["sample_count"] = len(timestamps)
    for row in files:
        if row["content_type"] != "camera_pose":
            continue
        path = base / row["relative_path"]
        # Nullable variable-size lists avoid the legacy Arrow fixed-list/null
        # storage bug. The producer still verifies every valid pose has size 9.
        table = pa.table({"timestamp_ns": pa.array(timestamps, type=pa.int64()),
                          "pose9": pa.array(poses, type=pa.list_(pa.float32())),
                          "status": pa.array(statuses), "fail_reason": pa.array([
                              None if status == "valid" else "invalid_source_pose" for status in statuses],
                              type=pa.string())})
        pq.write_table(table, path)
        row.update(checksum="sha256:" + run.sha256(path), byte_size=path.stat().st_size)
    for extent in extents:
        if extent["stream_id"].startswith("camera_pose-"):
            extent["logical_sample_count"] = len(timestamps)
    for name, rows in (("streams", streams), ("files", files), ("extents", extents)):
        write_table(base / "meta" / f"{name}.parquet", rows)


@pytest.mark.parametrize("moving", [True, False])
def test_failed_poses_split_gate_and_keep_gap_unknown(tmp_path, monkeypatch, moving):
    base = tmp_path / "base"
    build_base(base)
    statuses = ["fail" if 12 <= i < 16 else "valid" for i in range(31)]
    angles = np.radians(np.arange(31) * (12 if moving else 0))
    poses = [None if status == "fail" else [0, 0, 0, np.cos(a), np.sin(a), 0, -np.sin(a), np.cos(a), 0]
             for status, a in zip(statuses, angles)]
    replace_poses(base, [200_000_000_000 + i * 100_000_000 for i in range(31)], statuses, poses)
    calls, real_gate = [], run.frozen_pose_candidates
    def gate(poses, times, duration):
        calls.append(times.tolist())
        return real_gate(poses, times, duration)
    monkeypatch.setattr(run, "frozen_pose_candidates", gate)
    prepared = prepare_report(base, tmp_path / "evidence/candidates.json")
    before = tree(base)
    assert calls and all(max(times) <= 1.1 or min(times) >= 1.6 for times in calls)
    for item in prepared[3]:
        coverage = item["pose_coverage"]
        assert coverage["invalid_pose_sample_count"] == 4
        assert [(s["rgb_frame_start"], s["rgb_frame_stop"]) for s in coverage["segments"]] == [(0, 12), (16, 31)]
        assert len(item["candidates"]) == (2 if moving else 0)
        labels = run.labels_for_video(item, video_report(item, accepted=False) if moving else None)
        assert labels[12:16] == ["unknown"] * 4
        assert [i for i, label in enumerate(labels) if label == "false"] == list(range(12)) + list(range(16, 31))
        summary = run.label_summary(item, labels)
        assert summary["unknown_reasons"] == {
            "before_pose_coverage": 0, "after_pose_coverage": 0, "pose_coverage_gap": 4}
        assert summary["unknown_ranges"] == [
            {"rgb_frame_start": 12, "rgb_frame_stop": 16, "reason": "pose_coverage_gap"}]
        assert summary["visual_evaluated"] == (27 if moving else 0)
        assert summary["pose_gate_negative"] == (0 if moving else 27)
    do_integrate(prepared, tmp_path)
    for path in (tmp_path / "dataset/data/quality/motion_blur").rglob("*.parquet"):
        assert pq.read_table(path)["motion_blur"].to_pylist()[12:16] == ["unknown"] * 4
    assert tree(base) == before


@pytest.mark.parametrize("single_valid", [False, True])
def test_no_usable_valid_pose_segment_is_rejected(tmp_path, single_valid):
    base = tmp_path / "base"
    build_base(base)
    statuses = ["valid" if single_valid and i == 15 else "fail" for i in range(31)]
    identity = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    replace_poses(base, [200_000_000_000 + i * 100_000_000 for i in range(31)], statuses,
                  [identity if s == "valid" else None for s in statuses])
    with pytest.raises(ValueError, match="any usable valid segment"):
        run.prepare(base, tmp_path / "evidence/candidates.json")
    assert not (tmp_path / "evidence/candidates.json").exists()


def test_gen2_failed_prefix_leaves_first_rgb_unknown(tmp_path):
    base = tmp_path / "base"
    build_base(base, moving=False)
    extents = pq.read_table(base / "meta/extents.parquet").to_pylist()
    for extent in extents:
        if extent["stream_id"].startswith("rgb-"):
            extent["video_timestamp_ns"] = [7_187_129 + i * 100_000_000 for i in range(31)]
    write_table(base / "meta/extents.parquet", extents)
    # Exact failed-prefix times and first-valid time from the Gen2 canary;
    # two valid static poses suffice to isolate the coverage regression.
    timestamps = [0, 1_247_000, 2_495_000, 3_742_000, 4_989_000, 6_236_000,
                  7_483_000, 8_730_000, 9_912_000, 3_100_000_000]
    identity = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    replace_poses(base, timestamps, ["fail"] * 8 + ["valid"] * 2, [None] * 8 + [identity] * 2)
    candidates = tmp_path / "evidence/candidates.json"
    assert run.prepare(base, candidates)["candidate_videos"] == 0
    document = run.read_json(candidates)
    for item in document["inventory"]:
        assert item["pose_coverage"]["invalid_pose_sample_count"] == 8
        assert item["pose_coverage"]["rgb_frame_start"] == 1
        assert item["pose_coverage"]["covered_rgb_frame_count"] == 30
    result = run.integrate(base, candidates, None, tmp_path / "dataset", "v2", tmp_path / "run")
    assert result["labels"] == {"true": 0, "false": 60, "unknown": 2}
    for summary in run.read_json(Path(result["label_summary"]))["streams"].values():
        assert summary["unknown_reasons"]["before_pose_coverage"] == 1
        assert summary["pose_gate_negative"] == 30
