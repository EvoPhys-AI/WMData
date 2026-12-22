"""Exercise the real CPU operators on a tiny standard-conforming video Dataset."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source(tmp_path):
    fixture = load(ROOT / "tests/test_validator.py", "pipeline_fixture")
    base = tmp_path / "source"
    fixture._build_dataset(base)
    return base, fixture


def test_cpu_pipeline_publishes_both_annotations_and_resumes(source, tmp_path, monkeypatch):
    from wmdata_standard import validate_dataset
    pipeline = load(ROOT / "pipelines/annotate.py", "annotation_pipeline")
    base, fixture = source
    before = fixture._tree_digest(base)
    output, work = tmp_path / "final", tmp_path / "work"
    steps = pipeline.plan(base, output, work, "annotated-v1",
                          ROOT / "pipelines/configs/rgb_and_blur.json")
    sources = [ROOT / "src", *sorted((ROOT / "operators").glob("*/src")),
               ROOT / "integrations/reviewers/qc/src",
               ROOT / "integrations/reviewers/assets/src"]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, sources)))
    result = pipeline.execute(steps, work)
    assert result["output"] == str(output)
    report = validate_dataset(output, deep=True)
    assert report.ok, report.errors
    streams = pq.read_table(output / "meta/streams.parquet").to_pylist()
    assert {s["schema_id"] for s in streams} >= {
        "evophys/quality/rgb_near_black@v1",
        "evophys/quality/rgb_near_white@v1", "evophys/quality/rgb_stripe@v1",
        "quality/motion_blur@v2", "hand/landmarks21@v1",
    }
    assert fixture._tree_digest(base) == before
    manifest = json.loads((output / "dataset.json").read_text())
    assert manifest["dataset_version"] == "annotated-v1"
    assert (work / "datasets/01-checks/dataset.json").is_file()
    def unexpected_run(*args, **kwargs):
        raise AssertionError("completed steps must not run again")
    monkeypatch.setattr(pipeline.subprocess, "run", unexpected_run)
    assert all(step["reused"] for step in pipeline.execute(steps, work)["steps"])
    assert fixture._tree_digest(base) == before


def test_plan_does_not_write_and_rejects_removed_operator(source, tmp_path):
    pipeline = load(ROOT / "pipelines/annotate.py", "planning_pipeline")
    base, _ = source
    output, work = tmp_path / "out", tmp_path / "work"
    plan = pipeline.plan(base, output, work, "v2", ROOT / "pipelines/configs/annotation.json")
    assert [p["operator"] for p in plan] == ["checks", "motion_blur", "checks"]
    assert plan[0]["command"][1:4] == ["-m", "wmdata_checks.cli", "run"]
    assert not output.exists() and not work.exists()
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"steps": [{"operator": "hand_quality", "config": "unused"}]}))
    with pytest.raises(ValueError, match="unsupported operator"):
        pipeline.plan(base, output, work, "v2", invalid)


def test_plan_rejects_output_inside_original_dataset(source, tmp_path):
    pipeline = load(ROOT / "pipelines/annotate.py", "disjoint_pipeline")
    base, _ = source
    with pytest.raises(ValueError, match="disjoint"):
        pipeline.plan(base, base / "new-version", tmp_path / "work", "v2",
                      ROOT / "pipelines/configs/annotation.json")


def test_checks_digest_tracks_packaged_resources_without_run_py(tmp_path, monkeypatch):
    pipeline = load(ROOT / "pipelines/annotate.py", "digest_pipeline")
    source = tmp_path / "operators/checks/src/wmdata_checks"
    source.mkdir(parents=True)
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    files = [source / "backend.py", source / "defaults.json", source / "kernel.cu"]
    for path in files:
        path.write_text("initial")
    previous = pipeline.code_digest("checks")
    for path in files:
        path.write_text("changed")
        current = pipeline.code_digest("checks")
        assert current != previous, path
        previous = current
