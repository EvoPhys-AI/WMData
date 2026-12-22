"""Build the six policy groups from explicitly resolved dataset-family bindings."""
import argparse
from copy import deepcopy
import json
from pathlib import Path


FAMILIES = ("xr_headset", "teleop_studio", "egodex", "egoverse", "holoassist")
REPEATS = {7: 1, 8: 2, 9: 6}


def equals(alias, value="true"):
    return {"equals": {"binding": alias, "value": value}}


def known_true(alias):
    return {"all": [equals(alias), {"not": equals(alias, "unknown")}]}


def rule(identifier, expression, aggregation=None):
    return {"id": identifier, "expression": expression,
            "aggregation": {"method": "any"} if aggregation is None else aggregation}


def make_policy(group, family, bindings):
    if family not in FAMILIES or group not in range(1, 7):
        raise ValueError("Expected one of the five families and policy group 1..6")
    policy = {"version": f"policy_group_{group}-{family}-v1", "bindings": {}, "rules": [],
              "hard": [], "soft": [], "context_required": [], "target_required": [],
              "unknown_target": "withhold"}
    if group == 1:
        return policy

    def add(identifier, expression, aliases, destination, aggregation=None):
        for alias in aliases:
            policy["bindings"][alias] = deepcopy(bindings[alias])
        policy["rules"].append(rule(identifier, expression, aggregation))
        policy[destination].append(identifier)

    for alias in ("rgb_near_black", "rgb_stripe"):
        add(alias, known_true(alias), [alias], "hard")
    if family in ("xr_headset", "teleop_studio"):
        add("capture_gap", equals("capture_gap"), ["capture_gap"], "soft")
    hands = ["hand_unavailable_left", "hand_unavailable_right"]
    add("both_hands_unavailable", {"all": [equals(alias) for alias in hands]}, hands,
        "hard" if group == 3 else "soft",
        {"method": "any"} if group == 4 else {"method": "fraction", "threshold": 0.5})
    if group >= 5:
        for check in ("hand_motion", "hand_bone"):
            aliases = [check + "_left", check + "_right"]
            add(check, {"any": [known_true(alias) for alias in aliases]}, aliases, "soft")
    if group == 6:
        for alias in ("image_pose_conflict", "rgb_near_white", "overexposure"):
            add(alias, equals(alias), [alias], "soft")
        add("motion_blur", {"any": [equals("motion_blur"), equals("motion_blur", "unknown")]},
            ["motion_blur"], "soft")
    return policy


def experiment_manifest(policy_root):
    rows = []
    for group in range(1, 10):
        base = REPEATS[group] if group in REPEATS else group
        rows.append({"experiment_id": f"policy_group_{group}", "policy_group": base,
                     "shuffle_seed": 20261024 if group in REPEATS else 20260913,
                     "policy_paths": {family: str(policy_root / family / f"policy_group_{base}.json")
                                      for family in FAMILIES},
                     "encoding_shared": True})
    return {"format": "policy_group_experiments_v1", "experiments": rows,
            "unknown_semantics": {
                "rgb_near_black,rgb_stripe,hand_motion,hand_bone": "unknown does not match",
                "motion_blur": "true or unknown matches",
                "other_enabled_rules": "three-valued; unresolved evidence is withheld"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bindings", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    supplied = json.loads(Path(args.bindings).read_text())
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        folder = output / family
        folder.mkdir(exist_ok=True)
        for group in range(1, 7):
            policy = make_policy(group, family, supplied[family])
            (folder / f"policy_group_{group}.json").write_text(json.dumps(policy, indent=2) + "\n")
    (output / "experiments.json").write_text(json.dumps(experiment_manifest(output), indent=2) + "\n")


if __name__ == "__main__":
    main()
