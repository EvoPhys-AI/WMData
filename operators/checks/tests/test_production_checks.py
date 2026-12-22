"""Exercise migrated checks on real package files and tampered results."""
import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_qc_review.common import PackageReader
from wmdata_operator_support.package import rows_for
from wmdata_checks.catalog import CHECKS
from wmdata_checks.publication import produce, validate


def fixture(root):
    path = Path(__file__).resolve().parents[3] / "tests/test_validator.py"
    spec = importlib.util.spec_from_file_location("checks_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._build_dataset(root)
    return module


def test_real_package_checked_published_and_recomputed(tmp_path):
    source, output, work = (tmp_path / name for name in ("source", "output", "work"))
    helpers = fixture(source)
    before = helpers._tree_digest(source)
    config = {"operators": [key for key in CHECKS if key != "wrist_consistency"], "backend": "cpu"}
    receipt = produce(source, output, "checks-v1", work, config)
    assert receipt["validation"]["status"] == "pass"
    assert helpers._tree_digest(source) == before
    candidate = PackageReader(output)
    added = [stream for stream in candidate.streams if stream["schema_id"].startswith("evophys/quality/")]
    assert {stream["schema_id"] for stream in added} == {CHECKS[key].schema_id for key in config["operators"]}
    assert all(set(row.values()) - {row["timestamp_ns"]} <= {"true", "false", "unknown"}
               for stream in added for row in rows_for(candidate, stream))
    assert validate(source, output)["semantic_recomputed"]


def test_changed_input_rejected_before_recompute(tmp_path):
    source, output, work = (tmp_path / name for name in ("source", "output", "work"))
    fixture(source)
    produce(source, output, "checks-v1", work, {"operators": ["capture_gap"], "backend": "cpu"})
    descriptor = source / "dataset.json"
    descriptor.write_text(descriptor.read_text() + " ")
    with pytest.raises(ValueError, match="input bytes changed"):
        validate(source, output)


def test_invalid_order_fails_closed():
    from wmdata_operator_support.package import timestamps
    with pytest.raises(ValueError, match="strictly increasing"):
        timestamps([{"timestamp_ns": 2}, {"timestamp_ns": 2}])
