"""Bind native hand observations to independently inferred wrist positions."""
NATIVE_METHODS = {
    "evophys/openxr-landmarks21@v1",
    "evophys/spatial-openxr-landmarks21@v1",
    "egodex/fingergroupsfix-to-landmarks21@v1",
    "egoverse/mano-keypoints-to-landmarks21@v1",
    "evophys/h2o_cam0_landmarks_to_reference@v1",
    "evophys/holoassist_hand_landmarks21_reference_frame@v1",
}
WRIST_METHODS = {
    "evophys/wilor_temporal_wrist_pose@v1",
    "evophys/fastgarland_wilor_temporal_wrist_pose@v1",
}
WRIST_METHOD = "evophys/wilor_temporal_wrist_pose@v1"


def plan(streams, provenance):
    by_id = {row["provenance_id"]: row for row in provenance}
    hands = [
        s for s in streams
        if s["schema_id"] == "hand/landmarks21@v1"
        and by_id[s["provenance_id"]]["method_id"] in NATIVE_METHODS
    ]
    wrists = [
        s for s in streams
        if s["schema_id"] == "hand/wrist_pose@v1"
        and by_id[s["provenance_id"]]["method_id"] in WRIST_METHODS
    ]
    groups = sorted({(s["trajectory_index"], s["side"]) for s in hands + wrists})
    pairs, pending = [], []
    for trajectory, side in groups:
        a = [s for s in hands if (s["trajectory_index"], s["side"]) == (trajectory, side)]
        b = [s for s in wrists if (s["trajectory_index"], s["side"]) == (trajectory, side)]
        if len(a) == len(b) == 1:
            pairs.append(dict(landmark_stream_id=a[0]["stream_id"], wrist_stream_id=b[0]["stream_id"]))
        else:
            pending.append(dict(trajectory=trajectory, side=side, native_candidates=len(a), inferred_wrist_candidates=len(b)))
    config = None
    if pairs:
        config = dict(
            operators=["wrist_consistency"],
            backend="cuda",
            hand=dict(
                hand_stream_ids=[sid for pair in pairs for sid in pair.values()],
                hand=dict(wrist_landmark_pairs=pairs, enable_wrist_consistency=False),
            ),
        )
    return dict(
        config=config,
        pending=pending,
        independent_source_pairing=True,
        timeline_contract="Exact timestamps only; unmatched observations remain unknown",
    )
