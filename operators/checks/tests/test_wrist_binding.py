"""A wrist check must compare independent source data, never a derived estimator with itself."""
from wmdata_checks.wrist_bindings import plan
import pytest


def stream(identifier, schema, provenance, side):
    return {"stream_id": identifier, "schema_id": schema, "provenance_id": provenance,
            "trajectory_index": 0, "side": side}


def test_inferred_landmarks_are_not_independent_reference():
    streams = [stream("derived-hand", "hand/landmarks21@v1", "derived", "left"),
               stream("derived-wrist", "hand/wrist_pose@v1", "wrist", "left")]
    provenance = [{"provenance_id": "derived", "method_id": "hand/fast-garland@v1"},
                  {"provenance_id": "wrist", "method_id": "evophys/fastgarland_wilor_temporal_wrist_pose@v1"}]
    result = plan(streams, provenance)
    assert result["config"] is None
    assert result["pending"][0]["native_candidates"] == 0


def test_native_and_inferred_wrist_bind_explicitly():
    streams = [stream("native", "hand/landmarks21@v1", "source", "left"),
               stream("derived-wrist", "hand/wrist_pose@v1", "wrist", "left")]
    provenance = [{"provenance_id": "source", "method_id": "evophys/openxr-landmarks21@v1"},
                  {"provenance_id": "wrist", "method_id": "evophys/fastgarland_wilor_temporal_wrist_pose@v1"}]
    result = plan(streams, provenance)
    assert not result["pending"]
    assert result["config"]["hand"]["hand"]["wrist_landmark_pairs"] == [
        {"landmark_stream_id": "native", "wrist_stream_id": "derived-wrist"}]


@pytest.mark.parametrize("native", [False, True])
def test_reference_recipe_uses_public_catalog_and_explicit_bindings(monkeypatch, tmp_path, native):
    from types import SimpleNamespace
    from wmdata_checks import checks_plan
    from wmdata_checks.catalog import CHECKS
    from wmdata_checks.runtime import parameters

    streams = []
    for side in ("left", "right"):
        streams.extend([
            stream("derived-hand-" + side, "hand/landmarks21@v1", "derived", side),
            stream("derived-wrist-" + side, "hand/wrist_pose@v1", "wrist", side),
        ])
        if native:
            streams.append(stream("native-" + side, "hand/landmarks21@v1", "native", side))
    provenance = [
        {"provenance_id": "derived", "method_id": "hand/fast-garland@v1"},
        {"provenance_id": "wrist", "method_id": "evophys/fastgarland_wilor_temporal_wrist_pose@v1"},
        {"provenance_id": "native", "method_id": "evophys/openxr-landmarks21@v1"},
    ]
    monkeypatch.setattr(checks_plan, "PackageReader", lambda source: SimpleNamespace(
        streams=streams, provenance=provenance))
    result = checks_plan.prepare_checks(tmp_path, ["derived-wrist-left", "derived-wrist-right"], True)
    config = parameters({**result["config"], "backend": "cpu"})
    assert "pose_jump" in CHECKS
    assert "pose_jump" not in config["operators"]
    assert len(config["operators"]) == (14 if native else 13)
    assert ("wrist_consistency" in config["operators"]) == native
    assert result["reused"] == []
