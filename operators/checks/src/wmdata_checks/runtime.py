"""Schedule selected logical checks; decoded frames are not retained as a cache."""
from __future__ import annotations

import math

from .catalog import CHECKS


def parameters(config):
    allowed = {"operators", "vision", "hand", "pose", "backend", "ffprobe_timeout_seconds"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("unknown check pipeline configuration key")
    ids = config.get("operators")
    if (not isinstance(ids, list) or not ids or any(not isinstance(x, str) or x not in CHECKS for x in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("operators must contain unique catalog IDs")
    backend = config.get("backend", "cpu")
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    timeout = config.get("ffprobe_timeout_seconds", 600.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("ffprobe_timeout_seconds must be finite and positive")
    plan = {"operators": ids, "backend": backend, "ffprobe_timeout_seconds": float(timeout)}
    for group in ("vision", "hand", "pose"):
        value = config.get(group, {})
        if not isinstance(value, dict):
            raise ValueError(group + " configuration must be an object")
        used = any(CHECKS[x].domain == group for x in ids)
        if value and not used:
            raise ValueError(group + " configuration supplied without a selected operator")
        # Plans stored before the pose group existed must stay canonical on revalidation.
        if used or group != "pose":
            plan[group] = value
    return plan


def evaluate(reader, config):
    plan = parameters(config)
    results, diagnostics = [], []
    vision = [x for x in plan["operators"] if CHECKS[x].domain == "vision"]
    hand = [x for x in plan["operators"] if CHECKS[x].domain == "hand"]
    pose = [x for x in plan["operators"] if CHECKS[x].domain == "pose"]
    if vision:
        from .vision import evaluate_vision
        produced, evidence = evaluate_vision(reader, vision, plan["vision"], backend=plan["backend"])
        results.extend(produced)
        diagnostics.extend(evidence)
    if hand:
        from .hand import evaluate_hand
        produced, evidence = evaluate_hand(reader, hand, plan["hand"], backend=plan["backend"])
        results.extend(produced)
        diagnostics.extend(evidence)
    if pose:
        from .pose import evaluate_pose
        produced, evidence = evaluate_pose(reader, pose, plan["pose"], backend=plan["backend"])
        results.extend(produced)
        diagnostics.extend(evidence)
    # Keep the batch v1 references slot empty for receipt compatibility.
    return results, diagnostics, []
