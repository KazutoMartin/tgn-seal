"""Launch all ten CollegeMsg ablation runs concurrently on one GPU."""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from run_college_loo_flat import send_ntfy_notification


ROOT = Path(__file__).resolve().parent
VARIANTS = [
    ("Recency decay", "bce-lastaggr-spatiotemporal-0.25",
     ["--loss", "bce", "--aggregator", "last"]),
    ("Combination C", "focal-attnaggr-spatiotemporal-l0.25",
     ["--loss", "focal", "--alpha", "0.5", "--aggregator", "attention"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="Physical GPU index for every run")
    parser.add_argument("--ntfy-topic", default="TGNTrainingStatus", help="ntfy.sh topic for run status")
    parser.add_argument("--dry-run", action="store_true", help="Print all commands and exit")
    parser.add_argument("--output-dir", type=Path, help="New directory for results and logs")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")

    output = (args.output_dir or ROOT / "college_decay_025" /
              datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    print(f"CollegeMsg | physical GPU {args.gpu} (cuda:0 in each run) | output {output}", flush=True)
    if not args.dry_run:
        probe = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
        if subprocess.run([sys.executable, "-c", probe], cwd=ROOT, env=env).returncode:
            message = f"CollegeMsg GPU {args.gpu} unavailable. No training started."
            send_ntfy_notification(args.ntfy_topic, message, "TGN GPU check failed", "x")
            parser.error(message)
        output.mkdir(parents=True, exist_ok=False)

    jobs = []
    for label, suffix, flags in VARIANTS:
        prefix = f"CollegeMsg-trans-nocache-meanpool-{suffix}"
        for seed in range(5):
            cmd = [
                sys.executable, "-u", str(ROOT / "train_self_supervised.py"),
                "-d", "CollegeMsg", "--gpu", "0", "--output_dir", str(output),
                "--prefix", prefix, "--start_run", str(seed), "--seed", str(seed),
                "--n_runs", "1", "--n_epoch", "50", "--use_memory",
                "--embedding_module", "graph_attention", "--link_pred_module", "transformer",
                "--pooling", "mean", "--n_hops", "2", "--drnl_version", "fast",
                "--use_temporal_decay", "--lambda_decay", "0.25", "--decay_scale", "86400",
                *flags,
            ]
            print(subprocess.list2cmdline(cmd), flush=True)
            log_path = output / f"{prefix}_seed{seed}.log"
            jobs.append((cmd, log_path, label, seed))
    if args.dry_run:
        return 0

    running = {}
    failures = 0
    try:
        for cmd, log_path, label, seed in jobs:
            with log_path.open("x") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[proc] = (log_path, label, seed)

        while running:
            for proc in list(running):
                code = proc.poll()
                if code is None:
                    continue
                log_path, label, seed = running.pop(proc)
                status = "completed" if code == 0 else f"failed (exit {code})"
                failures += int(code != 0)
                message = f"CollegeMsg {label}, lambda 0.25, seed {seed}, GPU {args.gpu}: {status}."
                print(f"{message} Log: {log_path}", flush=True)
                send_ntfy_notification(args.ntfy_topic, message, "TGN ablation", "x" if code else "white_check_mark")
            if running:
                time.sleep(1)
    finally:
        for proc in running:
            if proc.poll() is None:
                proc.terminate()
        for proc in running:
            proc.wait()
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
