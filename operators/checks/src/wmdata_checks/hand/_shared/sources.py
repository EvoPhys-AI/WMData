"""Resolve motion-threshold groups from audited provenance, never Stream IDs."""
from __future__ import annotations


# Exact producer identities verified against their conversion contracts. A new
# method/version stays unknown until explicitly mapped or added after review.
METHOD_SOURCES = {
    "hand/wilor_temporal@v1": ("wilor_derived", {"derived", "fitted"}),
    "evophys/wilor_temporal_landmarks21@v1": ("wilor_derived", {"derived", "fitted"}),
    "evophys/wilor_temporal_wrist_pose@v1": ("wilor_derived", {"derived", "fitted"}),
    # Backward-compatible legacy aliases retained for pre-release packages.
    "hand/fast-garland@v1": ("fastgarland", {"derived", "fitted"}),
    "evophys/fastgarland_wilor_temporal_landmarks21@v1": ("fastgarland", {"derived", "fitted"}),
    "evophys/fastgarland_wilor_temporal_wrist_pose@v1": ("fastgarland", {"derived", "fitted"}),
    "egodex/fingergroupsfix-to-landmarks21@v1": ("native", {"exact_conversion"}),
    "egoverse/mano-keypoints-to-landmarks21@v1": ("native", {"exact_conversion"}),
    "evophys/openxr-landmarks21@v1": ("native", {"exact_conversion"}),
    "evophys/spatial-openxr-landmarks21@v1": ("native", {"exact_conversion"}),
    "evophys/h2o_cam0_landmarks_to_reference@v1": ("native", {"exact_conversion"}),
    "evophys/holoassist_hand_landmarks21_reference_frame@v1": ("native", {"exact_conversion"}),
}
SOURCE_CLASSES = {"native", "wilor_derived", "fastgarland", "unknown"}


def motion_source(profile, policy):
    stream = profile["stream"]
    provenance = profile.get("provenance") or {}
    method, origin = provenance.get("method_id"), provenance.get("origin")
    source, basis = "unknown", "missing_provenance"
    override = policy["hand"].get("stream_overrides", {}).get(stream["stream_id"], {})
    methods = policy["hand"].get("motion_source_methods", {})
    if "motion_source_class" in override:
        source, basis = override["motion_source_class"], "explicit_stream_source_class"
    elif isinstance(method, str) and method in methods:
        source, basis = methods[method], "explicit_provenance_method"
    elif isinstance(method, str) and method in METHOD_SOURCES:
        candidate, allowed_origins = METHOD_SOURCES[method]
        # Check a recognized method before origin=native so conflicting metadata
        # cannot silently assign a reconstructed hand stream the native threshold.
        source, basis = (
            (candidate, "audited_method_and_origin")
            if isinstance(origin, str) and origin in allowed_origins
            else ("unknown", "conflicting_method_origin")
        )
    elif origin == "native":
        source, basis = "native", "native_origin"
    elif provenance:
        basis = "unrecognized_provenance_method"
    return {
        "source_class": source,
        "basis": basis,
        "provenance_id": stream.get("provenance_id"),
        "origin": origin,
        "method_id": method,
    }
