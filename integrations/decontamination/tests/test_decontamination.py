"""Unit and adversarial red-team regression tests for WMData benchmark decontamination."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_decontamination import (
    DecontaminationRegistry,
    DecontaminationTable,
    ExclusionLayer,
    TrajectoryCandidate,
    audit_wmdata_package,
    cli,
    deterministic_holdout_split,
    extract_identity_keys,
)


def _load_core_fixture():
    root_repo = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("core_fixture", root_repo / "tests/test_validator.py")
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    return fixture


def _cand(
    cid: str,
    rec_id: str,
    *,
    session_id: str = "sess-default",
    source_path: str = "",
    capture_ts: str = "",
    held_out: bool = False,
) -> TrajectoryCandidate:
    return TrajectoryCandidate(
        candidate_id=cid,
        recording_id=rec_id,
        session_id=session_id,
        canonical_id=rec_id,
        source_path=source_path,
        capture_timestamp_utc=capture_ts,
        is_held_out_split=held_out,
    )


def test_four_layer_anti_join_and_session_window_overlap(tmp_path: Path) -> None:
    lotustea = tmp_path / "lotustea_manifest.jsonl"
    lotustea.write_text(
        json.dumps(
            {
                "case_id": "blocks_cup_lid_10_1",
                "recording_id": "xr-aaaa1111bbbb2222cccc3333",
                "capture_timestamp_utc": "2026-10-12T14:25:30",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    worldoracle = tmp_path / "worldoracle.json"
    worldoracle.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "wo_pour_01",
                        "source_id": "12345678-90ab-cdef-1234-567890abcdef",
                    },
                    {
                        "case_id": "wo_stack_02",
                        "source_id": "dddd4444eeee5555ffff",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    aliases = tmp_path / "aliases.json"
    aliases.write_text(
        json.dumps(
            [
                {"alias": "renamed_take_hop1", "canonical_id": "dddd4444eeee5555ffff"},
                {"alias": "renamed_take_hop2", "canonical_id": "renamed_take_hop1"},
            ]
        ),
        encoding="utf-8",
    )

    reg = DecontaminationRegistry(session_window_seconds=1800)
    reg.load_benchmark_manifest(lotustea, benchmark_name="lotustea")
    reg.load_benchmark_manifest(worldoracle, benchmark_name="worldoracle")
    reg.load_alias_table(aliases)

    candidates = [
        _cand("clean_01", "rec_9999888877776666abcd", capture_ts="2026-10-15T09:00:00"),
        _cand("clean_02", "scannet_scene0412_00"),
        _cand("leak_split", "rec_1111222233334444ef01", held_out=True),
        _cand("leak_missing_session", "rec_valid_id", session_id=""),
        _cand("leak_hash", "wrapper_take", source_path="/archive/xr-aaaa1111bbbb2222cccc3333/rgb.mp4"),
        _cand("leak_uuid", "capture_12345678-90ab-cdef-1234-567890abcdef_v2"),
        _cand("leak_session_window", "rec_same_room_10min_later", capture_ts="2026-10-12T14:35:00"),
        _cand("leak_alias_hop1", "renamed_take_hop1"),
        _cand("leak_alias_hop2", "renamed_take_hop2"),
    ]

    # Layer 4: perceptual DINOv2 near-duplicate screening
    flagged = reg.exclude_perceptual_near_duplicates(
        ["clean_01", "clean_02"],
        [[1.0, 0.0, 0.0], [0.0, 0.995, 0.099]],
        [[0.0, 1.0, 0.0]],
        cosine_threshold=0.96,
    )
    assert flagged == ["clean_02"]

    table = DecontaminationTable(tmp_path / "engine", prefer_duckdb=False, require_session_metadata=True)
    table.write_candidates(candidates, registry=reg)
    table.write_exclusion_registry(reg)

    clean = table.query_clean_candidates()
    assert clean.column("candidate_id").to_pylist() == ["clean_01"]

    excluded = {row["candidate_id"] for row in table.audit_excluded_candidates()}
    assert excluded == {
        "clean_02",
        "leak_split",
        "leak_missing_session",
        "leak_hash",
        "leak_uuid",
        "leak_session_window",
        "leak_alias_hop1",
        "leak_alias_hop2",
    }


def test_fail_closed_and_generic_stems_ignored(tmp_path: Path) -> None:
    reg = DecontaminationRegistry()
    with pytest.raises(FileNotFoundError):
        reg.load_benchmark_manifest(tmp_path / "missing.json", benchmark_name="missing")

    csv_manifest = tmp_path / "bench.csv"
    csv_manifest.write_text(
        "case_id,recording_id,video_path\n"
        "case_01,09843864-8921-4016-bba3-a859d5ff9933,/bench/case_01/rgb.mp4\n",
        encoding="utf-8",
    )
    assert reg.load_benchmark_manifest(csv_manifest, benchmark_name="csv_bench") > 0
    assert reg.check_text_excluded("09843864-8921-4016-bba3-a859d5ff9933")[0] is True
    assert reg.check_text_excluded("rgb")[0] is False
    assert reg.check_text_excluded("t00000-left")[0] is False
    for cam_stem in (
        "left_camera",
        "right_camera",
        "head_camera",
        "front_camera",
        "top_camera",
        "wrist_camera",
    ):
        assert reg.check_text_excluded(cam_stem)[0] is False

    empty_engine = DecontaminationTable(tmp_path / "empty_engine")
    empty_engine.write_candidates([_cand("c1", "r1")])
    with pytest.raises(FileNotFoundError):
        empty_engine.query_clean_candidates()
    empty_engine.write_exclusion_registry(DecontaminationRegistry())
    with pytest.raises(RuntimeError, match="empty"):
        empty_engine.query_clean_candidates()


def test_audit_wmdata_package_fail_closed_session_metadata_and_cli(tmp_path: Path) -> None:
    fixture = _load_core_fixture()
    pkg = tmp_path / "pkg"
    fixture._build_dataset(pkg)

    bench = tmp_path / "bench.json"
    bench.write_text(
        json.dumps(
            [
                {
                    "case_id": "unrelated_benchmark_recording_123456",
                    "source": "synthetic",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Raw _build_dataset has no parent_recording_id / participant_group_id / source_recording_id:
    # must fail closed (exit 2) by default without substituting dataset_id="synthetic"!
    exit_strict = cli.main(
        [
            "audit-package",
            "--dataset",
            str(pkg),
            "--benchmark",
            f"public_bench={bench}",
            "--work-dir",
            str(tmp_path / "work_strict"),
            "--output",
            str(tmp_path / "report_strict.json"),
        ]
    )
    assert exit_strict == 2
    strict_report = json.loads((tmp_path / "report_strict.json").read_text(encoding="utf-8"))
    assert strict_report["clean_trajectories"] == 0
    assert strict_report["excluded_matches"][0]["matched_key"] == "incomplete_session_metadata"

    # Explicit --allow-incomplete-session-metadata allows missing session metadata,
    # and generic "source": "synthetic" in benchmark manifest must NOT wipe out dataset_id="synthetic".
    exit_allowed = cli.main(
        [
            "audit-package",
            "--dataset",
            str(pkg),
            "--benchmark",
            f"public_bench={bench}",
            "--allow-incomplete-session-metadata",
            "--work-dir",
            str(tmp_path / "work_allowed"),
            "--output",
            str(tmp_path / "report_allowed.json"),
        ]
    )
    assert exit_allowed == 0
    report = json.loads((tmp_path / "report_allowed.json").read_text(encoding="utf-8"))
    assert report["clean_trajectories"] == report["total_trajectories"] == 1

    # Populate Core 1.0 session metadata and verify default strict audit passes cleanly
    traj_path = pkg / "meta/trajectories.parquet"
    fixture._write_parquet(
        traj_path,
        pa.Table.from_pylist(
            [
                {
                    "trajectory_index": 0,
                    "trajectory_id": "trajectory-0",
                    "status": "ready",
                    "source_recording_id": "rec-clean-000",
                    "parent_recording_id": "parent-session-000",
                    "participant_group_id": "lab-room-a",
                }
            ]
        ),
    )
    exit_clean_core = cli.main(
        [
            "audit-package",
            "--dataset",
            str(pkg),
            "--benchmark",
            f"public_bench={bench}",
            "--work-dir",
            str(tmp_path / "work_clean_core"),
        ]
    )
    assert exit_clean_core == 0

    # Register the package's trajectory_id in the benchmark manifest
    bench_hit = tmp_path / "bench_hit.json"
    bench_hit.write_text(json.dumps(["trajectory-0"]), encoding="utf-8")
    reg_hit = DecontaminationRegistry()
    reg_hit.load_benchmark_manifest(bench_hit, benchmark_name="contaminated_bench")
    contaminated = audit_wmdata_package(pkg, reg_hit, work_dir=tmp_path / "work_hit")
    assert contaminated["clean_trajectories"] == 0
    assert len(contaminated["excluded_matches"]) >= 1

    assert deterministic_holdout_split("public", "rec_42") == deterministic_holdout_split("public", "rec_42")


def test_core10_per_trajectory_join_prevents_cross_trajectory_provenance_and_file_leakage(
    tmp_path: Path,
) -> None:
    """P0-1: Trajectory 0's provenance/files/session IDs must never leak into Trajectory 1."""
    fixture = _load_core_fixture()
    pkg = tmp_path / "multi_traj_pkg"
    fixture._build_dataset(pkg)

    fixture._write_parquet(
        pkg / "meta/trajectories.parquet",
        pa.Table.from_pylist(
            [
                {
                    "trajectory_index": 0,
                    "trajectory_id": "traj-tainted-0",
                    "status": "ready",
                    "source_recording_id": "src-rec-00",
                    "parent_recording_id": "parent-sess-00",
                    "participant_group_id": "group-00",
                },
                {
                    "trajectory_index": 1,
                    "trajectory_id": "traj-clean-1",
                    "status": "ready",
                    "source_recording_id": "src-rec-01",
                    "parent_recording_id": "parent-sess-01",
                    "participant_group_id": "group-01",
                },
            ]
        ),
    )

    fixture._write_parquet(
        pkg / "meta/provenance.parquet",
        pa.Table.from_pylist(
            [
                {
                    "provenance_id": "prov-t0",
                    "origin": "exact_conversion",
                    "method_id": "conv/rgb@v1",
                    "code_version": None,
                    "config_digest": None,
                    "source_refs": [
                        {
                            "kind": "external_object",
                            "namespace": "holoassist",
                            "object_id": "eval_leaked_object_aaaa1111bbbb2222",
                            "uri": "s3://raw-bucket/holoassist/ep_tainted_000/left_camera.mp4",
                            "checksum": None,
                        }
                    ],
                },
                {
                    "provenance_id": "prov-t1",
                    "origin": "exact_conversion",
                    "method_id": "conv/rgb@v1",
                    "code_version": None,
                    "config_digest": None,
                    "source_refs": [
                        {
                            "kind": "external_object",
                            "namespace": "holoassist",
                            "object_id": "train_clean_object_9999888877776666",
                            "uri": "s3://raw-bucket/holoassist/ep_clean_001/left_camera.mp4",
                            "checksum": None,
                        }
                    ],
                },
            ]
        ),
    )

    fixture._write_parquet(
        pkg / "meta/streams.parquet",
        pa.Table.from_pylist(
            [
                {
                    "stream_id": "rgb-t0",
                    "trajectory_index": 0,
                    "modality": "rgb",
                    "schema_id": "rgb/frames@v1",
                    "sample_count": 4,
                    "timestamp_origin": "sensor_capture",
                    "provenance_id": "prov-t0",
                    "camera_frame_id": "cam-0",
                    "pixel_domain_id": "pix-0",
                    "side": None,
                },
                {
                    "stream_id": "rgb-t1",
                    "trajectory_index": 1,
                    "modality": "rgb",
                    "schema_id": "rgb/frames@v1",
                    "sample_count": 4,
                    "timestamp_origin": "sensor_capture",
                    "provenance_id": "prov-t1",
                    "camera_frame_id": "cam-0",
                    "pixel_domain_id": "pix-0",
                    "side": None,
                },
            ]
        ),
    )

    fixture._write_parquet(
        pkg / "meta/files.parquet",
        pa.Table.from_pylist(
            [
                {
                    "file_id": 10,
                    "relative_path": "data/rgb/ep_file_only_t0/left_camera.mp4",
                    "storage_type": "video",
                    "content_type": "rgb_video",
                    "format_version": "v1",
                    "byte_size": 128,
                    "checksum": "sha256:" + "1" * 64,
                },
                {
                    "file_id": 20,
                    "relative_path": "data/rgb/ep_file_only_t1/left_camera.mp4",
                    "storage_type": "video",
                    "content_type": "rgb_video",
                    "format_version": "v1",
                    "byte_size": 128,
                    "checksum": "sha256:" + "2" * 64,
                },
            ]
        ),
    )

    fixture._write_parquet(
        pkg / "meta/extents.parquet",
        pa.Table.from_pylist(
            [
                {
                    "stream_id": "rgb-t0",
                    "logical_sample_start": 0,
                    "logical_sample_count": 4,
                    "file_id": 10,
                },
                {
                    "stream_id": "rgb-t1",
                    "logical_sample_start": 0,
                    "logical_sample_count": 4,
                    "file_id": 20,
                },
            ]
        ),
    )

    # Case 1: Benchmark matches Trajectory 0's provenance URI / object_id and has generic source="holoassist"
    manifest_prov = tmp_path / "bench_prov0.jsonl"
    manifest_prov.write_text(
        json.dumps(
            {
                "case_id": "lt_case_99",
                "source": "holoassist",
                "video_path": "/eval/holoassist/ep_tainted_000/left_camera.mp4",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    reg1 = DecontaminationRegistry()
    reg1.load_benchmark_manifest(manifest_prov, benchmark_name="lotustea")
    rep1 = audit_wmdata_package(pkg, reg1, work_dir=tmp_path / "audit_prov0")
    assert rep1["total_trajectories"] == 2
    assert rep1["clean_trajectories"] == 1
    assert rep1["clean_candidate_ids"] == ["synthetic:1:traj-clean-1"]

    # Case 2: Benchmark matches Trajectory 1's participant_group_id ("group-01")
    manifest_group = tmp_path / "bench_group1.json"
    manifest_group.write_text(json.dumps([{"case_id": "wo_1", "participant_group_id": "group-01"}]), encoding="utf-8")
    reg2 = DecontaminationRegistry()
    reg2.load_benchmark_manifest(manifest_group, benchmark_name="worldoracle")
    rep2 = audit_wmdata_package(pkg, reg2, work_dir=tmp_path / "audit_group1")
    assert rep2["clean_candidate_ids"] == ["synthetic:0:traj-tainted-0"]

    # Case 3: Benchmark matches Trajectory 1's per-trajectory file path episode dir ("ep_file_only_t1")
    manifest_file = tmp_path / "bench_file1.json"
    manifest_file.write_text(
        json.dumps([{"case_id": "wmb_1", "file_path": "/bench/ep_file_only_t1/wrist_camera.mp4"}]),
        encoding="utf-8",
    )
    reg3 = DecontaminationRegistry()
    reg3.load_benchmark_manifest(manifest_file, benchmark_name="worldmembench")
    rep3 = audit_wmdata_package(pkg, reg3, work_dir=tmp_path / "audit_file1")
    assert rep3["clean_candidate_ids"] == ["synthetic:0:traj-tainted-0"]


def test_perceptual_dinov2_fail_closed_small_norm_and_generic_cid_exclusion(tmp_path: Path) -> None:
    """P0-2: Layer 4 must fail closed on degenerate inputs, avoid 1e-8 clamping bias, and block generic cids."""
    reg = DecontaminationRegistry()

    # Empty eval_embeddings must fail closed even when candidate_ids is non-empty or empty
    with pytest.raises(ValueError, match="eval_embeddings"):
        reg.exclude_perceptual_near_duplicates(["c1"], [[1.0, 0.0]], [])
    with pytest.raises(ValueError, match="eval_embeddings"):
        reg.exclude_perceptual_near_duplicates([], np.empty((0, 2)), np.empty((0, 2)))

    # Invalid cosine_threshold bounds
    for bad_thresh in (0.0, -0.1, 1.0001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cosine_threshold"):
            reg.exclude_perceptual_near_duplicates(["c1"], [[1.0, 0.0]], [[1.0, 0.0]], cosine_threshold=bad_thresh)

    # Shape / dimension / length mismatches
    with pytest.raises(ValueError):
        reg.exclude_perceptual_near_duplicates(["c1"], [1.0, 0.0], [[1.0, 0.0]])
    with pytest.raises(ValueError):
        reg.exclude_perceptual_near_duplicates(["c1"], [[1.0, 0.0, 0.0]], [[1.0, 0.0]])
    with pytest.raises(ValueError):
        reg.exclude_perceptual_near_duplicates(["c1", "c2"], [[1.0, 0.0]], [[1.0, 0.0]])

    # Non-finite values and zero / <= 1e-12 L2 norms must fail closed
    with pytest.raises(ValueError, match="non-finite"):
        reg.exclude_perceptual_near_duplicates(["c1"], [[np.nan, 1.0]], [[1.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        reg.exclude_perceptual_near_duplicates(["c1"], [[1.0, 0.0]], [[np.inf, 0.0]])
    with pytest.raises(ValueError, match="norm"):
        reg.exclude_perceptual_near_duplicates(["c1"], [[0.0, 0.0]], [[1.0, 0.0]])
    with pytest.raises(ValueError, match="norm"):
        reg.exclude_perceptual_near_duplicates(["c1"], [[1.0, 0.0]], [[1e-13, 0.0]])

    # Small non-zero vectors (1e-9 > 1e-12) must normalize without +1e-8 clamping bias (exact cos = 1.0)
    # Candidate IDs named "anchor" and "video" (in GENERIC_STEMS!) must still be excluded via cid|<id>!
    flagged = reg.exclude_perceptual_near_duplicates(
        ["anchor", "video", "rgb"],
        [[1e-9, 0.0], [0.0, 2e-9], [-1e-9, 0.0]],
        [[3e-9, 0.0], [0.0, 5e-9]],
        cosine_threshold=0.999999,
    )
    assert flagged == ["anchor", "video"]

    candidates = [
        _cand("anchor", "rec_clean_a"),
        _cand("video", "rec_clean_b"),
        _cand("rgb", "rec_clean_c"),
    ]
    for prefer_duckdb in (False, True):
        engine = DecontaminationTable(
            tmp_path / f"generic_cid_{prefer_duckdb}",
            prefer_duckdb=prefer_duckdb,
            require_session_metadata=True,
        )
        engine.write_candidates(candidates, registry=reg)
        engine.write_exclusion_registry(reg)
        clean_ids = engine.query_clean_candidates().column("candidate_id").to_pylist()
        assert clean_ids == ["rgb"]
        excluded_rows = {r["candidate_id"]: r for r in engine.audit_excluded_candidates()}
        assert set(excluded_rows) == {"anchor", "video"}
        assert excluded_rows["anchor"]["matched_layer"] == ExclusionLayer.PERCEPTUAL_NEAR_DUP.value
        assert excluded_rows["anchor"]["matched_key"] == "cid|anchor"


def test_cli_perceptual_embeddings_wiring_and_cross_process_epochs(tmp_path: Path) -> None:
    """P0-2 & P0-3: CLI --eval-embeddings / --candidate-embeddings and persisted benchmark_epochs.parquet."""
    fixture = _load_core_fixture()
    pkg = tmp_path / "pkg_emb"
    fixture._build_dataset(pkg)
    fixture._write_parquet(
        pkg / "meta/trajectories.parquet",
        pa.Table.from_pylist(
            [
                {
                    "trajectory_index": 0,
                    "trajectory_id": "traj-dup",
                    "status": "ready",
                    "source_recording_id": "rec-dup-0",
                    "parent_recording_id": "sess-dup-0",
                    "capture_timestamp_utc": "2026-10-15T12:00:00Z",
                },
                {
                    "trajectory_index": 1,
                    "trajectory_id": "traj-window-leak",
                    "status": "ready",
                    "source_recording_id": "rec-win-1",
                    "parent_recording_id": "sess-win-1",
                    "capture_timestamp_utc": "2026-10-12T14:40:00Z",
                },
                {
                    "trajectory_index": 2,
                    "trajectory_id": "traj-survivor",
                    "status": "ready",
                    "source_recording_id": "rec-surv-2",
                    "parent_recording_id": "sess-surv-2",
                    "capture_timestamp_utc": "2026-10-15T18:00:00Z",
                },
            ]
        ),
    )

    # Benchmark manifest uses numeric millisecond epoch for 2026-10-12T14:25:30Z (1791815130000 ms)
    bench = tmp_path / "bench_epoch.jsonl"
    bench.write_text(
        json.dumps({"case_id": "bench_case_epoch", "timestamp": 1791815130000}) + "\n",
        encoding="utf-8",
    )

    # Process 1: build-registry writes exclusion_keys.parquet + benchmark_epochs.parquet
    reg_parquet = tmp_path / "reg_dir" / "exclusion_keys.parquet"
    assert (
        cli.main(
            [
                "build-registry",
                "--benchmark",
                f"epoch_bench={bench}",
                "--output",
                str(reg_parquet),
            ]
        )
        == 0
    )
    assert reg_parquet.is_file()
    assert (tmp_path / "reg_dir" / "benchmark_epochs.parquet").is_file()

    # Prepare DINOv2 embeddings (.npy eval + .npz candidate with trajectory_id mapping)
    eval_npy = tmp_path / "eval_embs.npy"
    np.save(eval_npy, np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    cand_npz = tmp_path / "cand_embs.npz"
    np.savez(
        cand_npz,
        ids=np.array(["traj-dup", "traj-window-leak", "traj-survivor"]),
        embeddings=np.array(
            [
                [0.99, 0.05, 0.0],  # cosine > 0.96 -> Layer 4 match!
                [0.0, 1.0, 0.0],    # orthogonal visually, but +14.5 min from benchmark epoch -> Layer 2 match!
                [0.0, 0.0, 1.0],    # clean on all 4 layers!
            ],
            dtype=np.float32,
        ),
    )

    # Process 2: audit-package loads pre-compiled --registry and enforces both 1800s session window and Layer 4!
    report_path = tmp_path / "audit_cross_proc.json"
    rc = cli.main(
        [
            "audit-package",
            "--dataset",
            str(pkg),
            "--registry",
            str(reg_parquet),
            "--session-window-seconds",
            "1800",
            "--eval-embeddings",
            str(eval_npy),
            "--candidate-embeddings",
            str(cand_npz),
            "--cosine-threshold",
            "0.96",
            "--work-dir",
            str(tmp_path / "work_cross_proc"),
            "--output",
            str(report_path),
        ]
    )
    assert rc == 2
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["clean_candidate_ids"] == ["synthetic:2:traj-survivor"]
    layers_by_cid = {row["candidate_id"]: row["matched_layer"] for row in rep["excluded_matches"]}
    assert layers_by_cid["synthetic:0:traj-dup"] == ExclusionLayer.PERCEPTUAL_NEAR_DUP.value
    assert layers_by_cid["synthetic:1:traj-window-leak"] == ExclusionLayer.BENCHMARK_ID_OR_SESSION.value


@pytest.mark.parametrize(
    "order_mode",
    ["cand_with_reg_first", "excl_first_with_reg", "cand_no_reg_first", "excl_first_no_reg"],
)
def test_timestamps_timezones_unix_epochs_and_table_call_order(
    tmp_path: Path, order_mode: str
) -> None:
    """P0-3: Timezone offsets, compact ISO, s/ms/ns epochs, and arbitrary write_candidates/write_exclusion_registry order."""
    manifest = tmp_path / "tz_epochs.jsonl"
    # 2026-10-12T22:25:30+08:00 == 2026-10-12T14:25:30Z (epoch 1791815130)
    # 2026-11-01T08:00:00Z == 1793520000 s == 1793520000000000000 ns
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"case_id": "tz_case", "captured_at": "2026-10-12T22:25:30+0800"}),
                json.dumps({"case_id": "ns_case", "epoch_ns": 1793520000000000000}),
                json.dumps({"case_id": "compact_case", "start_time": "20261205T031500Z"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # UTC-normalized dt key must be extracted when +08:00 / +0800 offset is present
    tz_keys = extract_identity_keys("2026-10-12T22:25:30+08:00")
    assert ("dt", "dt|20261012|142530") in tz_keys
    assert ("dt", "dt|20261012|222530") not in tz_keys
    assert ("dt", "dt|20261205|031500") in extract_identity_keys("clip_20261205T031500Z_raw")

    reg = DecontaminationRegistry(session_window_seconds=1800)
    reg.load_benchmark_manifest(manifest, benchmark_name="tz_bench")

    candidates = [
        # 10 min after 2026-10-12T14:25:30Z in UTC -> MUST be excluded!
        _cand("video", "rec_tz_hit", capture_ts="2026-10-12T14:35:30.250Z"),
        # Local 22:30Z is 8h04m after 22:25:30+08:00 -> MUST NOT falsely match!
        _cand("clean_utc_2230", "rec_tz_safe", capture_ts="2026-10-12T22:30:00Z"),
        # 5 min before ns_case (1793520000 - 300 = 1793519700) -> MUST be excluded!
        _cand("anchor", "rec_ns_hit", capture_ts="1793519700"),
        # 15 min after compact_case 20261205T031500Z -> MUST be excluded!
        _cand("leak_compact", "rec_20261205T033000Z"),
    ]

    engine = DecontaminationTable(tmp_path / f"order_{order_mode}", require_session_metadata=True)
    if order_mode == "cand_with_reg_first":
        engine.write_candidates(candidates, registry=reg)
        engine.write_exclusion_registry(reg)
    elif order_mode == "excl_first_with_reg":
        engine.write_exclusion_registry(reg)
        engine.write_candidates(candidates, registry=reg)
    elif order_mode == "cand_no_reg_first":
        engine.write_candidates(candidates)
        engine.write_exclusion_registry(reg)
    else:
        engine.write_exclusion_registry(reg)
        engine.write_candidates(candidates)

    clean = engine.query_clean_candidates().column("candidate_id").to_pylist()
    assert clean == ["clean_utc_2230"]


def test_path_fields_and_multihop_cross_namespace_alias_closure(tmp_path: Path) -> None:
    """P0-3 & P1-1: Generic camera filenames never poison paths; multi-hop path->UUID->hex->take_id converges in any order."""
    bench = tmp_path / "path_bench.jsonl"
    bench.write_text(
        json.dumps(
            {
                "case_id": "bench_only_case_01",
                "source": "holoassist",
                "video_path": "/datasets/holoassist/ep_bench_room07/left_camera.mp4",
                "file_path": "/datasets/ego/12345678-90ab-cdef-1234-567890abcdef/wrist_camera.mp4",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Deliberately reverse-ordered 4-hop cross-namespace alias chain:
    # UUID in path -> compact hex in path -> hex in take string -> path episode dir -> final take_id
    alias_rows = [
        {"alias": "final_renamed_take_v4", "canonical_id": "stage3_episode_dir_77"},
        {
            "alias": "xr_aaaa1111bbbb2222cccc3333_repack",
            "canonical_id": "/repacked/holoassist/stage3_episode_dir_77/head_camera.mp4",
        },
        {
            "alias": "/staging/1234567890abcdef1234567890abcdef/front_camera.mp4",
            "canonical_id": "/ingest/aaaa1111bbbb2222cccc3333/top_camera.mp4",
        },
    ]
    alias_file = tmp_path / "cross_aliases.json"
    alias_file.write_text(json.dumps(alias_rows), encoding="utf-8")

    # Verify determinism regardless of whether aliases are loaded BEFORE or AFTER benchmark manifest!
    reg_after = DecontaminationRegistry()
    reg_after.load_benchmark_manifest(bench, benchmark_name="path_bench")
    reg_after.load_alias_table(alias_file)

    reg_before = DecontaminationRegistry()
    reg_before.load_alias_table(alias_file)
    reg_before.load_benchmark_manifest(bench, benchmark_name="path_bench")

    assert reg_before.excluded_key_set == reg_after.excluded_key_set

    # Multi-hop target and intermediate nodes are excluded
    assert reg_before.check_text_excluded("final_renamed_take_v4")[0] is True
    assert reg_before.check_text_excluded("/train/ep_bench_room07/right_camera.mp4")[0] is True

    # Unrelated episodes sharing /datasets/holoassist/ and generic camera filenames are NOT poisoned!
    for clean_path in (
        "/datasets/holoassist/ep_clean_room99/left_camera.mp4",
        "/datasets/holoassist/ep_clean_room99/right_camera.mp4",
        "/datasets/holoassist/ep_clean_room99/head_camera.mp4",
        "/datasets/holoassist/ep_clean_room99/front_camera.mp4",
        "/datasets/holoassist/ep_clean_room99/top_camera.mp4",
        "/datasets/holoassist/ep_clean_room99/wrist_camera.mp4",
    ):
        assert reg_before.check_text_excluded(clean_path)[0] is False
