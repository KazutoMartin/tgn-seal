"""Launch the seven CollegeMsg replacements concurrently on one GPU.

    python run_cc_ablation_missing.py --gpu 3 --dry-run
    python run_cc_ablation_missing.py --gpu 3

Outputs are staged under a new directory. No original pickle is replaced.
Use --output-dir with a new path for a separate attempt.
"""
import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

from verify_results import SCORES, digest, validate


ROOT = Path(__file__).resolve().parent
BASE = "CollegeMsg-trans-nocache-meanpool-bce-"
# (main folder, filename suffix, decay, replacement index -> first training seed)
CONFIGS = [
    ("results_attention", "attaggr", None, {1: 100, 4: 101}),
    ("results_tempdecay_new_0.55", "lastaggr-spatiotemporal-0.55", "0.55",
     {2: 102, 3: 103, 4: 104}),
    ("results_tempdecay_noleak_0.9", "lastaggr-spatiotemporal", "0.9",
     {3: 105, 4: 106}),
]


def history(path):
    with path.open("rb") as stream:
        data = pickle.load(stream)
    status, issues = validate(data)
    if status == "incomplete":
        return None
    if status != "complete":
        raise ValueError(f"{path}: {issues}")
    return digest([data[k] for k in SCORES])


def plan(output):
    for folder, suffix, decay, replacements in CONFIGS:
        prefix = BASE + suffix
        existing = set()
        missing = set()
        source = ROOT / folder
        if source.is_dir():
            for idx in range(5):
                name = f"{prefix}_{idx}" if idx else prefix
                path = source / f"{name}.pkl"
                key = history(path) if path.exists() else None
                if key is None or key in existing:
                    missing.add(idx)
                else:
                    existing.add(key)
            if missing != set(replacements):
                raise ValueError(f"{folder}: missing indices are now {sorted(missing)}. "
                                 "Review the replacement list before launching.")
        else:
            print(f"{folder} absent. Using previously verified indices {list(replacements)}.")

        for idx, seed in replacements.items():
            name = f"{prefix}_{idx}"
            cmd = [
                sys.executable, "-u", str(ROOT / "train_self_supervised.py"),
                "-d", "CollegeMsg", "--prefix", prefix, "--start_run", str(idx),
                "--seed", str(seed), "--n_runs", "1", "--n_epoch", "50",
                "--gpu", "0", "--output_dir", str(output), "--use_memory",
                "--embedding_module", "graph_attention", "--link_pred_module", "transformer",
                "--pooling", "mean", "--loss", "bce", "--n_hops", "2",
                "--drnl_version", "fast", "--aggregator", "last" if decay else "attention",
            ]
            if decay:
                cmd.extend(["--use_temporal_decay", "--lambda_decay", decay])
            yield name, cmd, existing


def launch(jobs, output, env):
    output.mkdir(parents=True, exist_ok=False)
    running = []
    failed = []
    try:
        for name, cmd, existing in jobs:
            with (output / f"{name}.log").open("x") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((proc, name, existing))
        for proc, name, existing in running:
            code = proc.wait()
            try:
                if code:
                    raise ValueError(f"training exited with code {code}")
                key = history(output / "results" / f"{name}.pkl")
                if key is None or key in existing:
                    raise ValueError("incomplete or repeated training history")
                existing.add(key)
                print(f"Verified {name}", flush=True)
            except Exception as exc:
                print(f"FAILED {name}: {exc}", file=sys.stderr)
                failed.append(name)
    finally:
        for proc, _, _ in running:
            if proc.poll() is None:
                proc.terminate()
        for proc, _, _ in running:
            proc.wait()
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=3, help="Physical GPU index (default 3)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "college_reruns")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"{output} already exists. Choose a new --output-dir to preserve it.")
    jobs = list(plan(output))
    # Mask all other GPUs. The selected physical device is cuda:0 in every child.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    print(f"CUDA_VISIBLE_DEVICES={args.gpu}, {len(jobs)} concurrent jobs, output {output}")
    for _, cmd, _ in jobs:
        print(subprocess.list2cmdline(cmd), flush=True)
    if args.dry_run:
        return 0
    probe = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if subprocess.run([sys.executable, "-c", probe], env=env, cwd=ROOT).returncode:
        parser.error(f"GPU {args.gpu} is unavailable. No training started.")
    return launch(jobs, output, env)


if __name__ == "__main__":
    raise SystemExit(main())
