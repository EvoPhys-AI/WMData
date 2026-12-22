"""Select the reference quality checks and independent wrist bindings."""
from pathlib import Path
from wmdata_checks.catalog import CHECKS
from wmdata_qc_review.common import PackageReader
from .wrist_bindings import plan


# Keep the reference recipe explicit. Adding an operator to the public catalog
# must not silently change an existing training-data recipe.
REFERENCE_CHECKS = (
    "rgb_near_black", "rgb_near_white", "rgb_stripe", "overexposure",
    "pose_static", "image_static", "capture_gap", "hand_unavailable",
    "hand_motion", "hand_bone", "hand_out_of_frame", "wrist_consistency",
    "joint_static", "image_pose_conflict",
)
DERIVED_LANDMARK_METHODS = {
    "hand/wilor_temporal@v1",
    "evophys/wilor_temporal_landmarks21@v1",
    "hand/fast-garland@v1",
    "evophys/fastgarland_wilor_temporal_landmarks21@v1",
}


def prepare_checks(source, new_wrist_stream_ids, force_checks):
    """Build a fixed recipe; completed-stage reuse belongs to the caller."""
    if force_checks is not True:
        raise ValueError("reuse completed annotation stages; checks planning requires force_checks=True")
    if any(name not in CHECKS for name in REFERENCE_CHECKS):
        raise ValueError("installed checks catalog does not support the reference recipe")
    source = Path(source)
    reader = PackageReader(source)
    wrist_ids = set(new_wrist_stream_ids)
    selected = [s for s in reader.streams if s["schema_id"] != "hand/wrist_pose@v1" or s["stream_id"] in wrist_ids]
    binding = plan(selected, reader.provenance)
    provenance_by_id = {p["provenance_id"]: p for p in reader.provenance}
    native = [
        s for s in selected
        if s["schema_id"] == "hand/landmarks21@v1"
        and provenance_by_id[s["provenance_id"]]["method_id"] not in DERIVED_LANDMARK_METHODS
    ]
    if native or binding["config"] is not None:
        if binding["config"] is None or binding["pending"]:
            raise ValueError("native hand and inferred wrist bindings are incomplete or ambiguous")
        hand_config = binding["config"]["hand"]
        hand_config.pop("hand_stream_ids")
        disabled = set()
    else:
        pending = binding["pending"]
        trajectories = {row["trajectory"] for row in pending}
        if (
            not trajectories
            or {(row["trajectory"], row["side"]) for row in pending}
            != {(trajectory, side) for trajectory in trajectories for side in ("left", "right")}
            or any(row["native_candidates"] != 0 or row["inferred_wrist_candidates"] != 1 for row in pending)
        ):
            raise ValueError("inferred wrist bindings must cover both sides of every trajectory")
        binding["wrist_consistency"] = "not_applicable_without_independent_source"
        disabled = {"wrist_consistency"}
        hand_config = {"hand": {"enable_wrist_consistency": False}}
    hand_config["hand"]["motion_source_methods"] = {
        "evophys/openxr-landmarks21@v1": "native",
        "evophys/spatial-openxr-landmarks21@v1": "native",
        "egodex/fingergroupsfix-to-landmarks21@v1": "native",
        "egoverse/mano-keypoints-to-landmarks21@v1": "native",
        "evophys/h2o_cam0_landmarks_to_reference@v1": "native",
        "evophys/holoassist_hand_landmarks21_reference_frame@v1": "native",
    }
    config = dict(operators=[name for name in REFERENCE_CHECKS if name not in disabled], hand=hand_config)
    return dict(reader=reader, config=config, binding=binding, reused=[])
