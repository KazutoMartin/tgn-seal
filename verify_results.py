"""Audit trusted training pickles. Pickle can execute code. Never use on untrusted files.

python verify_results.py results_attention
python verify_results.py --all --export json_summaries

Exit 1 indicates files or groups needing review, even when export succeeds.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from export_results_json import aggregate_experiment_runs, discover_and_group_runs


FINAL = ("test_ap", "new_node_test_ap", "max_gpu_memory_mb")
HISTORY = ("val_aps", "new_nodes_val_aps", "train_losses", "epoch_times",
           "total_epoch_times", "cache_hit_rates", "mean_extraction_ms",
           "mean_push_ms", "mean_drnl_ms", "epoch_max_gpu_memory_mb")
SCORES = ("val_aps", "new_nodes_val_aps", "train_losses", *FINAL[:2])
IGNORE = {"results_old", "results_tempdecay_leak"}


def validate(data):
    if not isinstance(data, dict):
        return "invalid", ["expected a dictionary"]
    missing = [k for k in FINAL if data.get(k) is None]
    errors = []
    n = np.asarray(data.get("epoch_times", [])).size
    if not n:
        errors.append("empty epoch history")
    for key in (*HISTORY, *FINAL):
        if key in missing:
            continue
        if key not in data:
            errors.append(f"missing {key}")
            continue
        a = np.asarray(data[key])
        shape = () if key in FINAL else (n,)
        if key == "cache_hit_rates" and a.shape == (0,):
            continue  # Caching disabled
        if missing and key == "total_epoch_times" and a.shape == (n - 1,):
            shape = a.shape  # Interim dump precedes the wall-clock append
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            errors.append(f"{key} must contain finite numbers with shape {shape}")
        elif (a < 0).any() or (key in ("epoch_times", "total_epoch_times") and (a == 0).any()):
            errors.append(f"invalid loss, timing or metric in {key}")
        elif ("ap" in key or key == "cache_hit_rates") and (a > 1).any():
            errors.append(f"{key} outside [0,1]")
    if missing:
        return "incomplete", ["missing final fields: " + ", ".join(missing), *errors]
    return ("invalid" if errors else "complete"), errors


def digest(value):
    def convert(x):
        if isinstance(x, (np.generic, np.ndarray)):
            return x.tolist()
        raise TypeError(type(x).__name__)
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=convert).encode()).hexdigest()


def audit(folder, limit, seen):
    groups = discover_and_group_runs(folder)
    review = not groups
    report, experiments = {}, {}
    for name, entries in groups.items():
        selected, records, histories, indices = [], [], {}, set()
        for index, path in entries:
            row = {"file": path.name, "run_idx": index, "used": False}
            records.append(row)
            try:
                raw = path.read_bytes()
                fingerprint = hashlib.sha256(raw).hexdigest()
                if fingerprint in seen["bytes"]:
                    row["identical_bytes_to"] = seen["bytes"][fingerprint]
                seen["bytes"].setdefault(fingerprint, str(path))
                data = pickle.loads(raw)
                row["status"], row["issues"] = validate(data)
                content = digest(data)
                if content in seen["content"]:
                    row["identical_values_to"] = seen["content"][content]
                seen["content"].setdefault(content, str(path))
                if row["status"] == "complete":
                    key = digest([data[k] for k in SCORES])
                    if key in histories:
                        row["same_scores_and_losses_as"] = histories[key]
                    if index in indices:
                        row["issues"].append("repeated run index")
                    if not row["issues"] and key not in histories and "identical_values_to" not in row:
                        histories[key] = path.name
                        indices.add(index)
                        if len(selected) < limit:
                            selected.append((index, path))
                            row["used"] = True
                        else:
                            row["extra"] = True
            except Exception as exc:
                row.update(status="invalid", issues=[f"{type(exc).__name__}: {exc}"])
            if not row["used"] and not row.get("extra"):
                review = True
                print(path, row)
        if len(selected) < limit:
            review = True
            print(f"{folder}/{name}: only {len(selected)}/{limit} usable runs")
        report[name] = records
        if selected:
            result = aggregate_experiment_runs(selected, max_runs=limit)
            result["num_runs_found_in_folder"] = len(entries)
            experiments[name] = result
    print(f"{folder}: {len(groups)} groups, {sum(map(len, groups.values()))} files")
    return review, report, experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true", help="Scan current results_* directories")
    parser.add_argument("--export", type=Path, help="Write verified summaries here and beside pickles")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.all:
        args.folders = sorted(p for p in Path.cwd().glob("results_*")
                              if p.is_dir() and p.name not in IGNORE)
    if not args.folders or args.runs < 1 or not all(p.is_dir() for p in args.folders):
        parser.error("Provide existing result folders or --all and a positive run count")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
    seen = {"bytes": {}, "content": {}}
    review, reports = False, {}
    for folder in args.folders:
        flagged, report, experiments = audit(folder, args.runs, seen)
        review |= flagged
        reports[str(folder)] = report
        if args.export:
            summary = dict(source_folder=str(folder.resolve()), max_runs_averaged=args.runs,
                           num_experiments=len(experiments), experiments=experiments,
                           selection="First complete runs by index with distinct validation AP, loss and test AP histories. See verification.json.")
            payload = json.dumps(summary, indent=2, allow_nan=False).encode()
            for dest in (folder, args.export):
                (dest / f"{folder.resolve().name}_verified.json").write_bytes(payload)
    if args.export:
        (args.export / "verification.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return int(review)


if __name__ == "__main__":
    raise SystemExit(main())
