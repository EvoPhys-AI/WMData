"""Select six policies and nine experiment references from committed encodings."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


from wmtrain.common import read_json, write_json
from wmtrain.policy_groups import REPEATS, make_policy


def shard_jobs(jobs, shards, shard_index):
    if shards <= 0 or not 0 <= shard_index < shards:
        raise ValueError("shards must be positive and shard-index must be in [0, shards)")
    return jobs[shard_index::shards]


def select_job(job, job_root, output, family_bindings, context, *, reuse_quality_packages=False):
    from wmtrain.views import build_view

    job_root, output = Path(job_root), Path(output)
    receipt = read_json(job_root / "BATCH_JOB_COMPLETE.json")
    if receipt["status"] != "pass" or receipt["identity"]["job"] != job:
        raise ValueError("Committed encoding does not match the declared job")
    marker = output / "POLICY_GROUPS_COMPLETE.json"
    if marker.is_file():
        saved = read_json(marker)
        if (saved["job"] != job or saved["bindings"] != family_bindings
                or saved["context_config"] != context):
            raise ValueError("Completed policy group identity differs")
        for record in saved["groups"]:
            view = read_json(record["view"])
            if view["natural_window_counts"] != record["counts"]:
                raise ValueError("Completed policy view counts differ")
        return saved
    prepared = read_json(job_root / "prepared/index.json")
    package_cache = {} if reuse_quality_packages else None
    records, c_ids = [], {}
    for group in range(1, 7):
        policy = make_policy(group, job["family"], family_bindings)
        destination = output / f"policy_group_{group}"
        view_path = destination / "view.json"
        if destination.exists():
            view = read_json(view_path)
            if view["policy"] != policy or view["context_config"] != context:
                raise ValueError("Existing policy view differs; not overwritten")
            for name in ("A.json", "B.json", "C.json", "review.json", "summary.json"):
                if not (destination / name).is_file():
                    raise ValueError("Uncommitted policy view retained: " + str(destination))
        else:
            if reuse_quality_packages:
                view = build_view(prepared, policy, job_root / "latents", destination, context,
                                  package_cache=package_cache)
            else:
                view = build_view(prepared, policy, job_root / "latents", destination, context)
        c_ids[group] = [entry["window_id"] for entry in view["samples"]]
        records.append({"policy_group": group, "view": str(view_path.resolve()),
                        "counts": view["natural_window_counts"]})
    if c_ids[2] != c_ids[3]:
        raise ValueError("policy_group_2 and policy_group_3 must have identical Target C indices")
    experiments = []
    for group in range(1, 10):
        base = REPEATS[group] if group in REPEATS else group
        experiments.append({"experiment_id": f"policy_group_{group}",
                            "view": records[base - 1]["view"],
                            "shuffle_seed": 20261024 if group in REPEATS else 20260913})
    saved = {"format": "policy_group_job_groups_v1", "status": "pass", "job": job,
             "bindings": family_bindings, "context_config": context, "groups": records,
             "experiments": experiments, "vae_calls": 0, "target_2_3_identical": True,
             "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(marker, saved)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-config", required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--bindings", help="Explicit bindings keyed by dataset family")
    sources.add_argument("--job-bindings", help="Exact quality/target Stream IDs keyed by audited job ID")
    parser.add_argument("--context-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--state-output", help="Separate status/summary directory; defaults to --output")
    parser.add_argument("--reuse-quality-packages", action="store_true",
                        help="Reuse each job's validated metadata package across its six policies")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30.0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    config = read_json(args.batch_config)
    jobs = shard_jobs(config["jobs"], args.shards, args.shard_index)
    bindings = read_json(args.bindings if args.bindings is not None else args.job_bindings)
    context = read_json(args.context_config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_output = output if args.state_output is None else Path(args.state_output).resolve()
    state_output.mkdir(parents=True, exist_ok=True)
    completed = {}
    totals = {str(group): dict(A=0, B=0, C=0, withheld=0, total=0) for group in range(1, 7)}
    latest_job = None
    while True:
        changed = False
        for job in jobs:
            if job["id"] in completed:
                continue
            root = Path(config["output_root"]) / "jobs" / job["id"]
            if not (root / "BATCH_JOB_COMPLETE.json").is_file():
                continue
            key = job["family"] if args.bindings is not None else job["id"]
            saved = select_job(job, root, output / job["id"], bindings[key], context,
                               reuse_quality_packages=args.reuse_quality_packages)
            completed[job["id"]] = {"id": job["id"], "family": job["family"],
                                    "marker": str(output / job["id"] / "POLICY_GROUPS_COMPLETE.json"),
                                    "groups": saved["groups"]}
            for group in saved["groups"]:
                for category, count in group["counts"].items():
                    totals[str(group["policy_group"])][category] += count
            latest_job = job["id"]
            changed = True
            print(json.dumps({"event": "selected", "id": job["id"],
                              "completed": len(completed), "total": len(jobs)}), flush=True)
        if changed:
            write_json(state_output / "status.json", {"selected_jobs": len(completed),
                "total_jobs": len(jobs), "latest_job": latest_job,
                "group_counts": totals, "vae_calls": 0})
        if len(completed) == len(jobs) or not args.watch:
            break
        latest = Path(config["output_root"]) / "LATEST_ATTEMPT.json"
        if latest.is_file():
            attempt = read_json(latest)
            terminal = read_json(Path(attempt["path"]) / "summary.json")
            if terminal["status"] != "pass":
                write_json(state_output / "summary.json", {"status": "partial", "selected_jobs": len(completed),
                    "total_jobs": len(jobs), "jobs": list(completed.values()),
                    "group_counts": totals, "encoding_summary": str(Path(attempt["path"]) / "summary.json"),
                    "vae_calls": 0})
                raise RuntimeError("Encoding terminated with unresolved jobs; successful policy views are retained")
            if len(completed) != len(jobs):
                raise RuntimeError("Encoding reports success but some committed jobs are unavailable")
        time.sleep(args.interval)
    write_json(state_output / "summary.json", {"status": "pass" if len(completed) == len(jobs) else "partial",
        "selected_jobs": len(completed), "total_jobs": len(jobs),
        "jobs": list(completed.values()), "group_counts": totals, "vae_calls": 0})


if __name__ == "__main__":
    main()
