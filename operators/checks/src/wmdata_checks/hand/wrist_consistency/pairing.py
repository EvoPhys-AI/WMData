"""Bind same-side wrist and landmark streams using explicit IDs or provenance."""
from __future__ import annotations

from wmdata_qc_review.common import LANDMARK_SCHEMA, WRIST_SCHEMA


def consistency_enabled(policy):
    return bool(policy["hand"].get("enable_wrist_consistency", False)
                or policy["hand"].get("wrist_landmark_pairs", []))


def select_pairs(profiles, policy):
    """Explicit audited IDs or an unambiguous same-side/trajectory provenance."""
    if not consistency_enabled(policy):
        return [], list(profiles)
    by_id = {p["stream"]["stream_id"]: p for p in profiles}
    pairs, used = [], set()
    for config in policy["hand"].get("wrist_landmark_pairs", []):
        ids = (config["landmark_stream_id"], config["wrist_stream_id"])
        if not any(s in by_id for s in ids):
            continue
        if not all(s in by_id for s in ids):
            raise ValueError(f"explicit wrist/landmark pair is missing a Stream: {ids}")
        a, b = (by_id[s] for s in ids)
        if (a["stream"]["schema_id"] != LANDMARK_SCHEMA or b["stream"]["schema_id"] != WRIST_SCHEMA
                or a["stream"].get("side") not in ("left", "right")
                or any(a["stream"].get(k) != b["stream"].get(k) for k in ("side", "trajectory_index"))
                or any(s in used for s in ids)):
            raise ValueError(f"invalid or repeated wrist/landmark pair: {ids}")
        pairs.append((a, b, "explicit_stream_ids"))
        used.update(ids)
    remaining = [p for p in profiles if p["stream"]["stream_id"] not in used]
    # Explicit pairs enable only those pairs. Broader automatic pairing needs
    # its own opt-in, so one diagnostic pair cannot enable unrelated streams.
    if not policy["hand"].get("enable_wrist_consistency", False):
        return pairs, remaining
    for a in remaining:
        s = a["stream"]
        if s["schema_id"] != LANDMARK_SCHEMA or s.get("side") not in ("left", "right"):
            continue
        group = [p for p in remaining if s.get("provenance_id") and all(
            p["stream"].get(k) == s.get(k) for k in ("provenance_id", "side", "trajectory_index"))]
        landmarks = [p for p in group if p["stream"]["schema_id"] == LANDMARK_SCHEMA]
        wrists = [p for p in group if p["stream"]["schema_id"] == WRIST_SCHEMA]
        if len(landmarks) == len(wrists) == 1:
            pairs.append((a, wrists[0], "same_provenance"))
            used.update((s["stream_id"], wrists[0]["stream"]["stream_id"]))
    return pairs, [p for p in profiles if p["stream"]["stream_id"] not in used]
