"""Small real-file checks for unified Dataset production (no model inference)."""

import copy
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from test_validator import _add_pinhole_calibration, _build_dataset, _file_row, _refresh_file_metadata, _tree_digest
from wmdata_standard import validate_dataset
from wmdata_standard.contracts import registered_schemas, storage_contract
from wmdata_standard.dataset_output import _align_nested_type_order, _append, write_dataset_version


@pytest.fixture(params=["quality/motion_blur@v1", "quality/motion_blur@v2"])
def result(tmp_path, request):
    base, output = tmp_path / "input", tmp_path / "output"
    _build_dataset(base)
    relative = "data/quality/motion_blur/file-00000.parquet"
    path = output / relative
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({
        "timestamp_ns": pa.array([0, 250_000_000, 500_000_000, 750_000_000], type=pa.int64()),
        "motion_blur": ["unknown", "true", "false", "unknown"],
    }), path)
    rows = dict(
        streams=[dict(stream_id="blur", trajectory_index=0, modality="quality",
                      schema_id=request.param, sample_count=4, timestamp_origin="sensor_capture",
                      provenance_id="prov-blur", camera_frame_id="camera-0", pixel_domain_id="pixels-0", side=None)],
        provenance=[dict(provenance_id="prov-blur", origin="derived", method_id="quality/detector@v1",
                         code_version="test-code", config_digest="test-config",
                         source_refs=[dict(kind="wmdata_stream", namespace="wmdata:synthetic:v1",
                                           object_id="rgb-0", checksum=None)])],
        files=[_file_row(10, relative, "parquet", "quality/motion_blur", "parquet_aligned_v1", path)],
        extents=[dict(stream_id="blur", logical_sample_start=0, logical_sample_count=4,
                      file_id=10, row_group_id=0, row_offset_in_group=None, video_pts_start=None)],
    )
    return base, output, path, rows


def test_unified_dataset_preserves_inputs_and_is_resumable(result):
    base, output, _, rows = result
    before = _tree_digest(base)
    write_dataset_version(base, output, "v2", **rows)
    report = validate_dataset(output, deep=True)
    assert report.ok, report.errors
    assert report.stats["stream_count"] == 5
    assert {p.name for p in output.iterdir()} == {"dataset.json", "meta", "data"}
    assert (output / "data/hand/source/landmarks.parquet").read_bytes() == (base / "data/hand/landmarks.parquet").read_bytes()
    provenance = pq.read_table(output / "meta/provenance.parquet").to_pylist()
    assert provenance[-1]["source_refs"][0]["namespace"] == "wmdata:synthetic:v2"
    first = _tree_digest(output)
    write_dataset_version(base, output, "v2", **rows)
    assert _tree_digest(output) == first
    assert _tree_digest(base) == before


def test_append_normalizes_nested_struct_field_order_to_existing_schema():
    source_ref = pa.struct([
        pa.field("checksum", pa.string()),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("namespace", pa.string(), nullable=False),
        pa.field("object_id", pa.string(), nullable=False),
    ])
    schema = pa.schema([pa.field("source_refs", pa.list_(source_ref), nullable=False)])
    existing = pa.Table.from_pylist([{
        "source_refs": [{
            "checksum": None,
            "kind": "external_object",
            "namespace": "source:test",
            "object_id": "old",
        }],
    }], schema=schema)
    addition = [{
        "source_refs": [{
            "kind": "wmdata_stream",
            "namespace": "wmdata:test:v2",
            "object_id": "rgb-0",
            "checksum": None,
        }],
    }]

    merged = _append(existing, addition)

    assert [field.name for field in merged.schema.field("source_refs").type.value_type] == [
        "checksum", "kind", "namespace", "object_id",
    ]
    assert merged.to_pylist()[1]["source_refs"] == [{
        "checksum": None,
        "kind": "wmdata_stream",
        "namespace": "wmdata:test:v2",
        "object_id": "rgb-0",
    }]


def test_nested_type_alignment_handles_arrow_alphabetized_struct_fields():
    reference = pa.list_(pa.struct([
        pa.field("kind", pa.string(), nullable=False),
        pa.field("namespace", pa.string(), nullable=False),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("checksum", pa.string()),
    ]))
    inferred = pa.list_(pa.struct([
        pa.field("checksum", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("namespace", pa.string()),
        pa.field("object_id", pa.string()),
    ]))

    aligned = _align_nested_type_order(reference, inferred)

    assert [field.name for field in aligned.value_type] == [
        "kind", "namespace", "object_id", "checksum",
    ]


@pytest.mark.parametrize("mutation,error", [
    ("version", "new dataset_version"),
    ("stream_id", "collides"),
    ("file_id", "collides"),
    ("source_namespace", "actual input"),
    ("source_id", "actual input"),
    ("fitted", "origin=derived"),
    ("traversal", "unsafe payload"),
])
def test_writer_rejects_invalid_new_result_before_copying_inputs(result, mutation, error):
    base, output, _, rows = result
    rows = copy.deepcopy(rows)
    version = "v2"
    if mutation == "version": version = "v1"
    if mutation == "stream_id": rows["streams"][0]["stream_id"] = "hand-0"
    if mutation == "file_id": rows["files"][0]["file_id"] = 1
    if mutation == "source_namespace": rows["provenance"][0]["source_refs"][0]["namespace"] = "wrong"
    if mutation == "source_id": rows["provenance"][0]["source_refs"][0]["object_id"] = "missing"
    if mutation == "fitted": rows["provenance"][0]["origin"] = "fitted"
    if mutation == "traversal": rows["files"][0]["relative_path"] = "../input/data/hand/landmarks.parquet"
    before = _tree_digest(base)
    with pytest.raises(ValueError, match=error):
        write_dataset_version(base, output, version, **rows)
    assert _tree_digest(base) == before
    assert not (output / "dataset.json").exists()


@pytest.mark.parametrize("mutation,error", [
    ("camera", "camera/pixel"), ("namespace", "exactly one RGB"),
    ("missing_ref", "unknown Dataset Stream"), ("pose_ref", "exactly one RGB"),
    ("label", "schema enum"), ("score", "columns must be exactly"),
    ("timestamp", "not exactly equal"), ("extra_file", "absent from files"),
])
def test_dataset_validator_rejects_bad_quality(result, mutation, error):
    base, output, payload, rows = result
    write_dataset_version(base, output, "v2", **rows)
    if mutation in {"camera", "namespace", "missing_ref", "pose_ref"}:
        name = "streams" if mutation == "camera" else "provenance"
        path = output / f"meta/{name}.parquet"
        values = pq.read_table(path).to_pylist()
        if mutation == "camera": values[-1]["pixel_domain_id"] = "wrong-pixels"
        if mutation == "namespace": values[-1]["source_refs"][0]["namespace"] = "wmdata:synthetic:wrong"
        if mutation == "missing_ref": values[-1]["source_refs"][0]["object_id"] = "missing"
        if mutation == "pose_ref": values[-1]["source_refs"][0]["object_id"] = "pose-0"
        pq.write_table(pa.Table.from_pylist(values), path)
    elif mutation == "extra_file":
        (output / "data/unregistered.bin").write_bytes(b"extra")
    else:
        table = pq.read_table(payload)
        if mutation == "label": table = table.set_column(1, "motion_blur", pa.array(["unknown", "maybe", "false", "true"]))
        if mutation == "score": table = table.append_column("score", pa.array([0.0] * 4))
        if mutation == "timestamp": table = table.set_column(0, "timestamp_ns", pa.array([0, 250_000_001, 500_000_000, 750_000_000]))
        pq.write_table(table, payload)
        _refresh_file_metadata(output, 10, payload)
    report = validate_dataset(output, deep=True)
    assert not report.ok
    assert any(error in message for message in report.errors), report.errors


def test_same_schema_hand_results_are_independent_streams(tmp_path):
    base, output = tmp_path / "input", tmp_path / "output"
    _build_dataset(base, calibration=False)
    _add_pinhole_calibration(base)
    path = output / "data/hand/fast-garland/file-00000.parquet"
    path.parent.mkdir(parents=True)
    shutil.copyfile(base / "data/hand/landmarks.parquet", path)
    streams = pq.read_table(base / "meta/streams.parquet").to_pylist()
    source_hand = next(row for row in streams if row["modality"] == "hand")
    hand = {**source_hand, "stream_id": "derived-hand", "provenance_id": "prov-derived-hand"}
    prov = dict(provenance_id="prov-derived-hand", origin="derived", method_id="hand/fast-garland@v1",
                code_version="test", config_digest="test", source_refs=[
                    dict(kind="wmdata_stream", namespace="wmdata:synthetic:v1", object_id=identity, checksum=None)
                    for identity in ("rgb-0", "pose-0", "calibration-0")])
    write_dataset_version(base, output, "v2", streams=[hand], provenance=[prov],
                          files=[_file_row(10, path.relative_to(output).as_posix(), "parquet", "hand_landmarks", "parquet_aligned_v1", path)],
                          extents=[dict(stream_id="derived-hand", logical_sample_start=0, logical_sample_count=4,
                                        file_id=10, row_group_id=0, row_offset_in_group=None, video_pts_start=None)])
    report = validate_dataset(output, deep=True)
    assert report.ok, report.errors
    hands = [row for row in pq.read_table(output / "meta/streams.parquet").to_pylist() if row["modality"] == "hand"]
    assert len(hands) == 2 and len({row["schema_id"] for row in hands}) == 1
    path = output / "meta/provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[-1]["source_refs"] = rows[-1]["source_refs"][:2]
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(output)
    assert not report.ok and any("matching camera_calibration" in error for error in report.errors)


@pytest.mark.parametrize("schema_id", ["quality/motion_blur@v1", "quality/motion_blur@v2"])
def test_quality_registry_contract_is_central_and_flat(schema_id):
    contract = registered_schemas()["schemas"][schema_id]
    assert contract["modality"] == "quality"
    assert contract["additional_payload_fields"] is False
    assert contract["fields"][1]["allowed_values"] == ["true", "false", "unknown"]
    assert storage_contract()["required_stream_content_types"][contract["schema_id"]] == ["quality/motion_blur"]


def test_writer_rejects_symlink_metadata_without_touching_input(result):
    base, output, _, rows = result
    before = _tree_digest(base)
    (output / "meta").symlink_to(base / "meta", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        write_dataset_version(base, output, "v2", **rows)
    assert _tree_digest(base) == before
