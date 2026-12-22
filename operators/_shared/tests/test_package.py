import json
import pytest
import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_operator_support.package import disjoint, validate_result
from label_fixture import CONTRACT, METHOD_ID, produce


def test_work_and_sibling_staging_overlap_rejected(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        disjoint(tmp_path / "source", tmp_path / "output", tmp_path / "output.incomplete/work")


def test_source_containing_output_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        disjoint(tmp_path / "source", tmp_path / "source/output", tmp_path / "work")


def test_unknown_is_not_collapsed_and_payload_tampering_is_detected(quality_source, tmp_path):
    base, fixture = quality_source
    output = tmp_path / "output"
    produce(base, output, "v2", tmp_path / "work", {})
    files = pq.read_table(output / "meta/files.parquet").to_pylist()
    result = next(f for f in files if f["content_type"] == CONTRACT["storage"]["content_type"])
    path = output / result["relative_path"]
    table = pq.read_table(path)
    assert table["image_static_candidate"][0].as_py() == "unknown"
    # Update checksum so a dedicated semantic check, rather than stale hash, catches it.
    labels = table["image_static_candidate"].to_pylist()
    labels[0] = "maybe"
    table = table.set_column(table.schema.get_field_index("image_static_candidate"), "image_static_candidate", pa.array(labels))
    pq.write_table(table, path)
    fixture._refresh_file_metadata(output, result["file_id"], path)
    with pytest.raises(ValueError, match="true/false/unknown"):
        validate_result(base, output, CONTRACT, METHOD_ID)
