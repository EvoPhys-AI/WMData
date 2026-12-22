"""Source-specific motion speed gate."""

def motion_speed_gate(source, policy, stream, rule):
    if source["source_class"] == "unknown":
        return None, "unresolved_source"
    override = policy["hand"].get("stream_overrides", {}).get(stream["stream_id"], {})
    if "motion_speed_warning_mps" in override:
        return rule["motion_speed_warning_mps"], "explicit_stream_speed"
    if source["source_class"] in {"wilor_derived", "fastgarland"}:
        basis = "wilor_derived_speed" if source["source_class"] == "wilor_derived" else "fastgarland_speed"
        return rule["motion_fastgarland_speed_warning_mps"], basis
    if source["source_class"] == "native":
        return rule["motion_speed_warning_mps"], "native_speed"
    return None, "unresolved_source"
