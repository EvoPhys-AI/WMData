"""Real-CUDA parity gates; run only on a freshly allocated idle GPU."""

import copy
import os
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from wmdata_checks.hand._shared.profile import prepare_profile as cpu_prepare_profile
from quality_test_support import evaluate_checks as cpu_evaluate_checks
from wmdata_checks.hand._shared.parameters import parameters
from wmdata_qc_review.common import LANDMARK_SCHEMA, WRIST_SCHEMA
from wmdata_standard.contracts import registered_schemas


pytestmark = pytest.mark.skipif(os.environ.get('WMDATA_RUN_CUDA') != '1',
    reason='set WMDATA_RUN_CUDA=1 on an idle NVIDIA GPU with the gpu extra')


REPO = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("hand_cuda_controls", Path(__file__).with_name("build_hand_examples.py"))
CONTROLS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTROLS)
SCHEMA = {"fields": [{"name": "positions_ref", "logical_type": "float32[21,3]", "null_when_status": "fail"}]}


@pytest.fixture(scope="module")
def gpu():
    import cupy as cp
    from types import SimpleNamespace
    from quality_test_support import cuda_evaluate_checks
    from wmdata_checks.hand.hand_unavailable.cuda import prepare_profile
    quality = SimpleNamespace(evaluate_checks=cuda_evaluate_checks, prepare_profile=prepare_profile)
    assert cp.cuda.runtime.getDeviceCount() == 1
    assert cp.cuda.runtime.getDevice() == 0
    return quality


def equivalent(actual, expected, path="root"):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            equivalent(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            equivalent(a, b, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-6), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def check(gpu, profiles, policy, validity=()):
    expected = cpu_evaluate_checks(profiles, validity, policy)
    actual = gpu.evaluate_checks(profiles, validity, policy)
    equivalent(actual, expected)
    json.dumps(actual, allow_nan=False)
    return actual


def profile(count=25, *, times=None, offset=None):
    rows = []
    for i, timestamp in enumerate(range(0, count * 20_000_000, 20_000_000) if times is None else times):
        points = CONTROLS.base_hand()
        if offset is not None:
            points[:, 0] += offset[i]
        rows.append(dict(timestamp_ns=int(timestamp), status="valid", fail_reason=None, positions_ref=points.tolist()))
    stream = dict(stream_id="landmarks", schema_id=LANDMARK_SCHEMA, side="left", trajectory_index=0,
                  provenance_id="source", timestamp_origin="sensor_capture")
    result, validity = cpu_prepare_profile(stream, rows, SCHEMA)
    result["provenance"] = dict(origin="native", method_id=None, provenance_id="source")
    return result, validity


@pytest.mark.parametrize("case", CONTROLS.make_cases(), ids=lambda case: case["case_id"])
def test_all_declared_cpu_controls(gpu, case):
    policy = parameters({})
    if "configuration" in case:
        policy["hand"].update(case["configuration"])
    schemas = registered_schemas()["schemas"]
    profiles, validity = [], []
    for entry in case["inputs"]:
        cpu, expected = cpu_prepare_profile(entry["stream"], entry["rows"], schemas[entry["stream"]["schema_id"]])
        actual, checks = gpu.prepare_profile(entry["stream"], entry["rows"], schemas[entry["stream"]["schema_id"]])
        equivalent(checks, expected)
        equivalent(actual["missing_events"], cpu["missing_events"])
        actual["provenance"] = entry["provenance"]
        profiles.append(actual)
        validity.extend(checks)
    check(gpu, profiles, policy, validity)


@pytest.mark.parametrize("kind", ["spike", "step", "smooth", "acceleration", "finger"])
def test_motion_and_palm_fingertip_evidence(gpu, kind):
    positions = np.zeros(25)
    if kind == "spike":
        positions[12] = .3
    elif kind == "step":
        positions[12:] = .3
    elif kind == "smooth":
        positions = np.arange(25) * .2
    elif kind == "acceleration":
        positions = (np.arange(25) * .02) ** 2 * 100
    hand, validity = profile(offset=positions)
    if kind == "finger":
        hand["geometry"][12].points_ref[4, 0] += .2
    before = [sample.points_ref.copy() for sample in hand["geometry"]]
    check(gpu, [hand], parameters({}), validity)
    for sample, original in zip(hand["geometry"], before):
        np.testing.assert_array_equal(sample.points_ref, original)


@pytest.mark.parametrize("source,gate", [("native", .04), ("fastgarland", .03), ("unknown", .04)])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_strict_source_speed_boundaries(gpu, source, gate, direction):
    distance = np.nextafter(gate, -np.inf if direction < 0 else np.inf) if direction else gate
    hand, validity = profile(offset=[0.] * 12 + [distance] * 13)
    if source == "unknown":
        hand["provenance"] = None
    elif source == "fastgarland":
        hand["provenance"] = dict(origin="derived", method_id="hand/fast-garland@v1", provenance_id="source")
    check(gpu, [hand], parameters({}), validity)


@pytest.mark.parametrize("distance", [np.nextafter(.02, 0), .02, np.nextafter(.02, np.inf)])
def test_displacement_threshold_nextafter(gpu, distance):
    hand, validity = profile(times=np.arange(25) * 5_000_000, offset=[0.] * 12 + [distance] * 13)
    check(gpu, [hand], parameters({}), validity)


@pytest.mark.parametrize("count", [7, 8, 133, 134])
def test_ragged_even_odd_and_dense_baselines(gpu, count):
    hand, validity = profile(count, times=np.arange(count) * 1_000_000,
                             offset=[0.] * (count // 2) + [.3] * (count - count // 2))
    check(gpu, [hand], parameters({}), validity)


@pytest.mark.parametrize("epsilon", [0., 5e-8, 2e-7])
def test_constant_mad_and_isclose_guard(gpu, epsilon):
    offset = np.arange(25) * .02
    offset[12] += epsilon * .02
    hand, validity = profile(offset=offset)
    policy = parameters({"hand": {"motion_min_displacement_m": .00001, "motion_speed_warning_mps": .1}})
    check(gpu, [hand], policy, validity)


@pytest.mark.parametrize("kind", ["missing", "segment", "reset", "gap_equal", "gap_above", "nonfinite", "incomplete"])
def test_boundary_reason_order(gpu, kind):
    hand, validity = profile(offset=[0.] * 12 + [.3] * 13)
    policy = parameters({})
    if kind == "missing":
        hand["geometry"][11].points_ref[:] = np.nan
    elif kind == "segment":
        hand["rows"][12]["segment_id"] = "new"
    elif kind == "reset":
        policy["hand"]["stream_overrides"] = {"landmarks": {"segment_start_timestamps_ns": [240_000_000]}}
    elif kind in ("gap_equal", "gap_above"):
        extra = 80_000_000 + (kind == "gap_above")
        hand, validity = profile(times=[i * 20_000_000 + (extra if i >= 12 else 0) for i in range(25)],
                                 offset=[0.] * 12 + [.3] * 13)
    elif kind == "nonfinite":
        hand["geometry"][12].points_ref[8, 1] = np.inf
    else:
        sample = hand["geometry"][12]
        hand["geometry"] = hand["geometry"][:12] + (type(sample)(sample.timestamp_ns, "valid", np.zeros((20, 3)), None, None),) + hand["geometry"][13:]
    check(gpu, [hand], policy, validity)


@pytest.mark.parametrize("change", [0., .008, .01, np.nextafter(.01, np.inf), .08])
def test_bone_absolute_relative_and_diagnostics(gpu, change):
    hand, validity = profile(3)
    hand["geometry"][1].points_ref[4, 1] += change
    check(gpu, [hand], parameters({}), validity)


@pytest.mark.parametrize("length", [0., np.nextafter(.0001, 0), .0001, np.nextafter(.0001, np.inf)])
def test_bone_degenerate_threshold(gpu, length):
    hand, validity = profile(3)
    for sample in hand["geometry"]:
        sample.points_ref[0] = [0., 0., 0.]
        sample.points_ref[1] = [length, 0., 0.]
    check(gpu, [hand], parameters({}), validity)


@pytest.mark.parametrize("case", ["nan", "inf", "shape", "ragged", "string", "missing_column", "fail_null", "fail_payload", "status"])
def test_prepare_profile_validity_exact(gpu, case):
    hand, _ = profile(4)
    rows = copy.deepcopy(hand["rows"])
    if case in ("nan", "inf"):
        rows[1]["positions_ref"][8][0] = float(case)
    elif case == "shape":
        rows[1]["positions_ref"] = [[0., 0., 0.]]
    elif case == "ragged":
        rows[1]["positions_ref"] = [[0.], [0., 1.]]
    elif case == "string":
        rows[1]["positions_ref"] = [["0"] * 3] * 21
    elif case == "missing_column":
        del rows[1]["positions_ref"]
    elif case in ("fail_null", "fail_payload"):
        rows[1]["status"] = "fail"
        if case == "fail_null":
            rows[1]["positions_ref"] = None
    else:
        rows[1]["status"] = "other"
    expected, checks = cpu_prepare_profile(hand["stream"], rows, SCHEMA)
    actual, results = gpu.prepare_profile(hand["stream"], rows, SCHEMA)
    equivalent(results, checks)
    equivalent(actual["missing_events"], expected["missing_events"])
    for a, b in zip(actual["geometry"], expected["geometry"]):
        assert a.timestamp_ns == b.timestamp_ns and a.status == b.status
        if b.points_ref is None:
            assert a.points_ref is None
        else:
            np.testing.assert_array_equal(a.points_ref, b.points_ref)


def test_wrist_position_only_and_exact_time_union(gpu):
    hand, validity = profile(4)
    stream = {**hand["stream"], "stream_id": "wrist", "schema_id": WRIST_SCHEMA}
    rows = [dict(timestamp_ns=i * 20_000_000, status="valid", wrist_pose9=hand["rows"][i]["positions_ref"][0] + [1., 0., 0., 0., 1., 0.]) for i in range(4)]
    rows[0]["wrist_pose9"][0] += .02
    rows[1]["wrist_pose9"][0] += np.nextafter(.02, np.inf)
    rows[2]["wrist_pose9"][3:] = [np.nan] * 6
    hand["rows"][2]["positions_ref"][8] = [np.nan] * 3
    rows[3]["timestamp_ns"] += 1
    wrist = dict(stream=stream, rows=rows, geometry=(), provenance=hand["provenance"])
    # Other schema geometry still contains one native sample per source row.
    wrist["geometry"] = tuple(type(hand["geometry"][0])(r["timestamp_ns"], "valid", None, None, None) for r in rows)
    check(gpu, [hand, wrist], parameters({"hand": {"enable_wrist_consistency": True}}), validity)


def test_empty_and_duplicate_timestamps(gpu):
    hand, validity = profile(0)
    check(gpu, [hand], parameters({}), validity)
    hand, _ = profile(2)
    sample = hand["geometry"][1]
    hand["geometry"] = (hand["geometry"][0], type(sample)(0, "valid", sample.points_ref, None, None))
    with pytest.raises(ValueError, match="timestamps"):
        gpu.evaluate_checks([hand], [], parameters({}))
