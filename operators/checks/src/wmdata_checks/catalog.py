"""Logical operator catalog; distinct from the Dataset schema registry."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from importlib.resources import files


@dataclass(frozen=True)
class Check:
    operator_id: str
    field: str
    domain: str
    description: str
    features: tuple[str, ...]
    default: bool = True
    composite: bool = False

    @property
    def schema_id(self):
        return f"evophys/quality/{self.operator_id}@v1"

    @property
    def method_id(self):
        return f"evophys/check_{self.operator_id}@v1"

    def contract(self):
        return json.loads(files("wmdata_checks").joinpath("schemas", self.operator_id + ".json").read_text())


_CHECKS = (
    Check("rgb_near_black", "near_black_exception", "vision", "Near-black RGB frame lacking usable scene structure", ("rgb_extremes",)),
    Check("rgb_near_white", "near_white_exception", "vision", "Near-white RGB frame lacking usable scene structure", ("rgb_extremes",)),
    Check("rgb_stripe", "color_stripe_candidate", "vision", "Extended horizontal or vertical scanline color-banding candidate", ("rgb_extremes", "rgb_scanlines")),
    Check("overexposure", "overexposure_candidate", "vision", "Large-area native-pixel highlight clipping candidate", ("rgb_clipping",)),
    Check("pose_static", "pose_static_candidate", "vision", "Sustained low-motion interval on camera pose", ("pose_edges",)),
    Check("image_static", "image_static_candidate", "vision", "Sustained low frame-difference interval on RGB video", ("image_edges",)),
    Check("capture_gap", "capture_gap_candidate", "vision", "Anomalous inter-sample timestamp gap on capture clock", ("rgb_timestamps",)),
    Check("pose_jump", "pose_jump_candidate", "pose", "Single-step SE(3) camera pose discontinuity candidate", ("pose_series",)),
    Check("hand_unavailable", "hand_unavailable", "hand", "Hand observation missing or failed on target sample", ("hand_payload",)),
    Check("hand_motion", "motion_outlier", "hand", "Provenance-aware wrist velocity/displacement jump candidate", ("hand_profile", "hand_source")),
    Check("hand_bone", "bone_length_jump", "hand", "Adjacent-sample hand bone-length discontinuity candidate", ("hand_profile",)),
    Check("hand_out_of_frame", "hand_out_of_frame", "hand", "Per-camera per-side hand landmark frustum exit candidate", ("hand_projection",)),
    Check("wrist_consistency", "wrist_landmark_inconsistent", "hand", "Synchronous native-hand vs. inferred-wrist position mismatch", ("hand_pair",), default=False),
    Check("joint_static", "joint_static_candidate", "vision", "Joint camera-pose and RGB-frame staticness on contiguous edges", ("pose_edges", "image_edges"), composite=True),
    Check("image_pose_conflict", "image_static_pose_moving_candidate", "vision", "Sustained static RGB image while camera pose reports motion", ("pose_edges", "image_edges"), composite=True),
)
CHECKS = {spec.operator_id: spec for spec in _CHECKS}


def describe():
    return [{**asdict(spec), "schema_id": spec.schema_id,
             "method_id": spec.method_id,
             "backends": ["cpu", "cuda"],
             "cuda_execution": ("cpu_pose_series_cpu_metadata" if spec.domain == "pose" else
                 "cuda_pose_fp64_cpu_boundary_cpu_metadata" if spec.operator_id == "pose_static" else
                 "cuda_int64_cpu_metadata" if spec.operator_id == "capture_gap" else
                 "nvdec_cuda_pixels_cuda_pose_fp64_cpu_boundary_cpu_metadata" if "pose_edges" in spec.features else
                 "nvdec_cuda_pixels_cpu_metadata" if spec.domain == "vision" else "cuda_geometry_cpu_metadata")}
            for spec in _CHECKS]
