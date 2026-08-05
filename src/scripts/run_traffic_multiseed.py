#!/usr/bin/env python3
"""Run traffic multi-seed experiments for metr-la, pems-bay, pems03, pems04."""
import subprocess
import threading
import time
import re
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_PARALLEL = 4
NUM_WORKERS = 4
EPOCHS = 50
BATCH_SIZE = 256
SEEDS = [0, 1, 2, 3, 4]
CONDA_ENV = "chronos_env"

DATASETS = [
    ("metr-la", False),
    ("pems-bay", False),
    ("pems03", True),
    ("pems04", False),
]

_print_lock = threading.Lock()

def log(msg):
    with _print_lock:
        print(msg, flush=True)

def run_job(variant, script, dataset, per_node, baseline, seed, job_idx, total):
    ds_tag = dataset.replace("-", "")
    logfile = f"/tmp/traffic_{variant}_{ds_tag}_seed{seed}.log"

    cmd = [
        "conda", "run", "--no-capture-output", "-n", CONDA_ENV,
        "python", "-u", os.path.join(BASE_DIR, "scripts", script),
        "--dataset", dataset,
        "--normalize",
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--num-workers", str(NUM_WORKERS),
        "--seed", str(seed),
        "--checkpoint-tag", f"seed{seed}",
    ]
    if per_node:
        cmd.append("--per-node-norm")
    if baseline:
        cmd.append("--baseline")

    log(f"[{job_idx:02d}/{total}] START {variant} {dataset} seed={seed}")
    t0 = time.time()

    try:
        with open(logfile, "w") as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                    cwd=BASE_DIR, timeout=1800)
        elapsed = time.time() - t0
        rc = result.returncode
        nmae = None
        with open(logfile) as f:
            for line in f:
                m = re.search(r'nMAE:\s+([\d.]+)', line)
                if m:
                    nmae = float(m.group(1))
        status = "✓" if rc == 0 else f"✗(rc={rc})"
        nmae_str = f"nMAE={nmae:.4f}" if nmae else "nMAE=?"
        log(f"[{job_idx:02d}/{total}] {status} {variant} {dataset} seed={seed} → {nmae_str}  ({elapsed:.0f}s)")
        return {"ok": rc == 0, "nmae": nmae, "elapsed": elapsed}
    except subprocess.TimeoutExpired:
        log(f"[{job_idx:02d}/{total}] TIMEOUT {variant} {dataset} seed={seed}")
        return {"ok": False, "nmae": None, "elapsed": 1800}
    except Exception as e:
        log(f"[{job_idx:02d}/{total}] ERROR: {e}")
        return {"ok": False, "nmae": None, "elapsed": 0}

def main():
    jobs = []
    for seed in SEEDS:
        for ds, per_node in DATASETS:
            jobs.append(("attn_baseline", "train_distill_attention.py", ds, per_node, True, seed))
            jobs.append(("attn_kdat", "train_distill_attention.py", ds, per_node, False, seed))

    total = len(jobs)
    print(f"{'='*60}")
    print(f"Traffic Multi-Seed: {total} jobs, {N_PARALLEL} parallel")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as executor:
        futures = {
            executor.submit(run_job, *job, idx+1, total): job
            for idx, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            results.append(future.result())

    ok = sum(1 for r in results if r["ok"])
    print(f"\n{'='*60}")
    print(f"Done: {ok}/{total} succeeded  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()