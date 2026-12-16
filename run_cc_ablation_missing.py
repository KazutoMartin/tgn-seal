"""Launch the seven CollegeMsg replacements concurrently on one GPU.

    python run_cc_ablation_missing.py --gpu 3 --dry-run
    python run_cc_ablation_missing.py --gpu 3
    python run_cc_ablation_missing.py --verify-only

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

# First-epoch fingerprints of the eight distinct completed CollegeMsg histories.
# Keep these available on training hosts without the original results folders.
# A matching first epoch warrants review even if later GPU computations diverge.
ORIGINAL_STARTS = {
    "8ccb02405c4cbf10b128445e89b2ff09": "attention 0",
    "2300e2238969d3b6c838793544f3f235": "attention 2",
    "8dd00ed8c18492f6cb0387fe078245b8": "attention 3",
    "fc8dc619f9b18335394750456098fd80": "decay 0.55 run 0",
    "9f8cf67229788ad0cc0de7b3ac0fbc5c": "decay 0.55 run 1",
    "b19e7e35cb33ae66ced3390f44c1fbd1": "decay 0.9 run 0",
    "d8aa6f7e109b6a8796efcd5b9d4e52ae": "decay 0.9 run 1",
    "734cdbffd162518086f6501906ae816a": "decay 0.9 run 2",
}


def verify_replacement(path, idx, seed, starts):
    with path.open("rb") as stream:
        data = pickle.load(stream)
    status, issues = validate(data)
    if status != "complete":
        raise ValueError(f"{status}: {issues}")
    if data.get("run_idx") != idx or data.get("seed") != seed:
        raise ValueError(f"expected run {idx}, seed {seed}, got {data.get('run_idx')}, {data.get('seed')}")
    start = digest([float(data[k][0]) for k in SCORES[:3]])[:32]
    if start in starts:
        raise ValueError(f"first-epoch AP and loss match {starts[start]}. Review for possible replay.")
    starts[start] = path.name
    return digest([data[k] for k in SCORES])


def history(path):
    with path.open("rb") as stream:
        data = pickle.load(stream)
    status, issues = validate(data)
    if status == "incomplete":
        return None
    if status != "complete":
        raise ValueError(f"{path}: {issues}")
    return digest([data[k] for k in SCORES])


def plan(output, verify_only=False):
    for folder, suffix, decay, replacements in CONFIGS:
        prefix = BASE + suffix
        existing = set()
        missing = set()
        source = ROOT / folder
        if source.is_dir():
            for idx in range(5):
                if verify_only and idx in replacements:
                    continue  # The staged file may already have been copied here.
                name = f"{prefix}_{idx}" if idx else prefix
                path = source / f"{name}.pkl"
                key = history(path) if path.exists() else None
                if key is None or key in existing:
                    missing.add(idx)
                else:
                    existing.add(key)
            if not verify_only and missing != set(replacements):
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
            yield name, cmd, existing, idx, seed


def check_outputs(jobs, output, codes):
    starts = ORIGINAL_STARTS.copy()
    failed = []
    for name, _, existing, idx, seed in jobs:
        try:
            if codes.get(name):
                raise ValueError(f"training exited with code {codes[name]}")
            path = output / "results" / f"{name}.pkl"
            key = verify_replacement(path, idx, seed, starts)
            if key in existing:
                raise ValueError("repeated training history")
            existing.add(key)
            print(f"Verified {name} (seed {seed})", flush=True)
        except Exception as exc:
            print(f"FAILED {name}: {exc}", file=sys.stderr)
            failed.append(name)
    print(f"{len(jobs) - len(failed)}/{len(jobs)} replacements passed")
    return int(bool(failed))


def launch(jobs, output, env):
    output.mkdir(parents=True, exist_ok=False)
    running = []
    try:
        for name, cmd, *_ in jobs:
            with (output / f"{name}.log").open("x") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((proc, name))
        codes = {name: proc.wait() for proc, name in running}
        return check_outputs(jobs, output, codes)
    finally:
        for proc, _ in running:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in running:
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=3, help="Physical GPU index (default 3)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify-only", action="store_true", help="Check existing staged files without training")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "college_reruns")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    output = args.output_dir.resolve()
    if args.verify_only:
        return check_outputs(list(plan(output, verify_only=True)), output, {})
    if output.exists():
        parser.error(f"{output} already exists. Choose a new --output-dir to preserve it.")
    jobs = list(plan(output))
    # Mask all other GPUs. The selected physical device is cuda:0 in every child.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    print(f"CUDA_VISIBLE_DEVICES={args.gpu}, {len(jobs)} concurrent jobs, output {output}")
    for _, cmd, *_ in jobs:
        print(subprocess.list2cmdline(cmd), flush=True)
    if args.dry_run:
        return 0
    probe = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if subprocess.run([sys.executable, "-c", probe], env=env, cwd=ROOT).returncode:
        parser.error(f"GPU {args.gpu} is unavailable. No training started.")
    return launch(jobs, output, env)


if __name__ == "__main__":
    raise SystemExit(main())
