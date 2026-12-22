"""Input and private output probes do not bypass publication semantics."""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_operator_support import package
import label_fixture
import wmdata_standard.validator as validator


def observations(reader):
    video = next(row for row in reader.files if row["storage_type"] == "video")
    extent = next(row for row in reader.extents if row["file_id"] == video["file_id"])
    return {"streams": [{"codec_name": video["video_codec"], "width": video["video_width"],
                         "height": video["video_height"], "pix_fmt": video["video_pixel_format"],
                         "time_base": f"{video['video_time_base_num']}/{video['video_time_base_den']}"}],
            "frames": [{"pts": pts, "key_frame": 1} for pts in extent["video_frame_pts"]]}


def evaluate(reader, config):
    target = reader.streams_by_id["rgb-0"]
    rows = [{"timestamp_ns": row["timestamp_ns"],
             **{field: "unknown" for field in label_fixture.CONTRACT["label_fields"]}}
            for row in package.rows_for(reader, target)]
    return [package.Result(target, rows)], []


def publish(source, output, work, evaluator=evaluate, **kwargs):
    return package.publish(source, output, "v2", work, {}, label_fixture.CONTRACT, label_fixture.METHOD_ID,
                           Path(label_fixture.__file__), evaluator, **kwargs)


def test_input_and_output_probes_are_separate_and_preserve_source(quality_source, tmp_path, monkeypatch):
    source, _ = quality_source
    before = {path.relative_to(source): path.read_bytes()
              for path in source.rglob("*") if path.is_file()}
    value = observations(package.PackageReader(source))
    seen = []

    def input_probe(path):
        seen.append(("input", path))
        return value

    def output_probe(path):
        seen.append(("output", path))
        return value

    def forbidden(*args, **kwargs):
        pytest.fail("explicit publication probes must not use ffprobe")

    monkeypatch.setattr(validator.subprocess, "run", forbidden)
    output = tmp_path / "output"
    receipt = publish(source, output, tmp_path / "work", input_video_probe=input_probe,
                      output_video_probe=output_probe)
    assert seen == [("input", source / "data/rgb/video.mp4"),
                    ("output", tmp_path / "output.incomplete/data/rgb/video.mp4")]
    assert receipt["validation"]["source_preservation"] == "pass"
    assert receipt["validation"]["alignment"] == "pass"
    assert all(counts == {"unknown": 4} for counts in receipt["validation"]["labels"].values())
    assert before == {path.relative_to(source): path.read_bytes()
                      for path in source.rglob("*") if path.is_file()}
    assert not (tmp_path / "output.incomplete").exists()


@pytest.mark.parametrize(("input_enabled", "output_enabled"), [(False, False), (True, False), (False, True)])
def test_only_explicit_probes_reach_the_corresponding_core_check(
        quality_source, tmp_path, monkeypatch, input_enabled, output_enabled):
    source, _ = quality_source
    value = observations(package.PackageReader(source))
    input_probe = lambda path: value
    output_probe = lambda path: value
    original = package.validate_dataset
    seen = []

    def observed(root, **kwargs):
        seen.append((root, kwargs))
        return original(root, **kwargs)

    monkeypatch.setattr(package, "validate_dataset", observed)
    output = tmp_path / "output"
    publish(source, output, tmp_path / "work",
            input_video_probe=input_probe if input_enabled else None,
            output_video_probe=output_probe if output_enabled else None)
    assert [root for root, kwargs in seen] == [source, tmp_path / "output.incomplete"]
    assert ("video_probe" in seen[0][1]) is input_enabled
    assert ("video_probe" in seen[1][1]) is output_enabled
    if input_enabled:
        assert seen[0][1]["video_probe"] is input_probe
    if output_enabled:
        assert seen[1][1]["video_probe"] is output_probe


def test_none_preserves_legacy_validator_call_signatures(quality_source, tmp_path, monkeypatch):
    source, _ = quality_source
    original_core = package.validate_dataset
    original_result = package.validate_result

    def core(root, *, deep, ffprobe_timeout_seconds):
        return original_core(root, deep=deep, ffprobe_timeout_seconds=ffprobe_timeout_seconds)

    def result(source_root, output_root, contract, method_id, *, ffprobe_timeout_seconds):
        return original_result(source_root, output_root, contract, method_id,
                               ffprobe_timeout_seconds=ffprobe_timeout_seconds)

    monkeypatch.setattr(package, "validate_dataset", core)
    monkeypatch.setattr(package, "validate_result", result)
    assert publish(source, tmp_path / "output", tmp_path / "work")["validation"]["alignment"] == "pass"


@pytest.mark.parametrize(("field", "value", "message"), [
    ("image_static_candidate", "maybe", "true/false/unknown"),
    ("timestamp_ns", 800_000_000, "timestamps must exactly match"),
])
def test_custom_probes_retain_label_and_alignment_checks(quality_source, tmp_path, field, value, message):
    source, _ = quality_source
    probe_value = observations(package.PackageReader(source))

    def invalid(reader, config):
        results, diagnostics = evaluate(reader, config)
        results[0].rows[-1][field] = value
        return results, diagnostics

    with pytest.raises(ValueError, match=message):
        publish(source, tmp_path / "output", tmp_path / "work", evaluator=invalid,
                input_video_probe=lambda path: probe_value, output_video_probe=lambda path: probe_value)
    assert not (tmp_path / "output").exists()


def test_custom_output_probe_retains_source_preservation_check(quality_source, tmp_path, monkeypatch):
    source, _ = quality_source
    value = observations(package.PackageReader(source))
    original = package.validate_result

    def changed(source_root, output_root, contract, method_id, **kwargs):
        path = output_root / "meta/trajectories.parquet"
        table = pq.read_table(path)
        table = table.set_column(table.schema.get_field_index("trajectory_id"), "trajectory_id",
                                 pa.array(["changed-trajectory"]))
        path.unlink()
        pq.write_table(table, path)
        return original(source_root, output_root, contract, method_id, **kwargs)

    monkeypatch.setattr(package, "validate_result", changed)
    with pytest.raises(ValueError, match="source Trajectories changed"):
        publish(source, tmp_path / "output", tmp_path / "work",
                input_video_probe=lambda path: value, output_video_probe=lambda path: value)
    assert package.PackageReader(source).trajectories[0]["trajectory_id"] == "trajectory-0"
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("reject", [False, True])
def test_semantic_hook_runs_after_both_probes_before_publication(quality_source, tmp_path, reject):
    source, _ = quality_source
    value = observations(package.PackageReader(source))
    output, work = tmp_path / "output", tmp_path / "work"
    seen = []

    def input_probe(path):
        seen.append("input_probe")
        return value

    def output_probe(path):
        seen.append("output_probe")
        return value

    def semantic_check(source_root, staged_root, config):
        assert seen == ["input_probe", "output_probe"]
        assert source_root == source
        assert staged_root == tmp_path / "output.incomplete"
        assert staged_root.is_dir() and not output.exists()
        assert not (work / "operator_receipt.json").exists()
        assert config == {}
        seen.append("semantic_check")
        if reject:
            raise ValueError("semantic check rejected the staged labels")

    options = dict(input_video_probe=input_probe, output_video_probe=output_probe,
                   precommit_validate=semantic_check)
    if reject:
        with pytest.raises(ValueError, match="semantic check rejected"):
            publish(source, output, work, **options)
        assert not output.exists()
        assert not (work / "operator_receipt.json").exists()
    else:
        publish(source, output, work, **options)
        assert output.is_dir()
        assert (work / "operator_receipt.json").is_file()
    assert seen == ["input_probe", "output_probe", "semantic_check"]
