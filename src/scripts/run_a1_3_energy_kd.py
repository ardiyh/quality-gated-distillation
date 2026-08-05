#!/usr/bin/env python3
"""A1.3: Energy dataset expansion from Chronos-2 c12 cache.
Distill Student-Attn: dataset in {sdwpf, opsd-wind, solar-al}, alpha=0.5, beta=0, seed 0..4.
"""
import subprocess
import threading
import time
import re
import os
import json

BASE_DIR = "/workspace/STC-code"
N_PARALLEL = 4
NUM_WORKERS = 4
EPOCHS = 50
BATCH_SIZE = 256
CONDA_ENV = "chronos_env"

# (dataset, per_node_norm) -- matches run_multiseed_parallel.py conventions
DATASETS = [("sdwpf", False), ("solar-al", False), ("opsd-wind", True)]
ALPHA = 0.5
SEEDS = [0, 1, 2, 3, 4]

_print_lock = threading.Lock()

def log(msg):
    with _print_lock:
        print(msg, flush=True)

def run_job(dataset, per_node, alpha, seed, job_idx, total):
    ds_tag = dataset.replace("-", "")
    tag = f"chronos2c12_a{alpha}_seed{seed}"
    logfile = f"/tmp/a1_3_{ds_tag}_seed{seed}.log"
    cache_path = os.path.join(BASE_DIR, "results", "tsfm", f"cache_chronos2_{dataset}_c12.pt")

    cmd = [
        "conda", "run", "--no-capture-output", "-n", CONDA_ENV,
        "python", "-u", os.path.join(BASE_DIR, "scripts", "train_distill_attention.py"),
        "--dataset", dataset,
        "--normalize",
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--num-workers", str(NUM_WORKERS),
        "--seed", str(seed),
        "--alpha", str(alpha),
        "--beta", "0",
        "--teacher-source", "chronos2",
        "--chronos2-cache-path", cache_path,
        "--checkpoint-tag", tag,
    ]
    if per_node:
        cmd.append("--per-node-norm")

    log(f"[{job_idx:02d}/{total}] START {dataset} alpha={alpha} seed={seed}")
    t0 = time.time()
    try:
        with open(logfile, "w") as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=BASE_DIR, timeout=1800)
        elapsed = time.time() - t0
        rc = result.returncode
        metrics = {}
        with open(logfile) as f:
            content = f.read()
        for key in ["MAE", "RMSE", "MAPE", "nMAE"]:
            m = re.findall(rf'{key}:\s+([\d.]+)', content)
            if m:
                metrics[key.lower()] = float(m[-1])
        status = "OK" if rc == 0 else f"FAIL(rc={rc})"
        log(f"[{job_idx:02d}/{total}] {status} {dataset} alpha={alpha} seed={seed} -> {metrics}  ({elapsed:.0f}s)")
        return {"dataset": dataset, "alpha": alpha, "seed": seed, "ok": rc == 0, "metrics": metrics, "elapsed": elapsed, "logfile": logfile}
    except subprocess.TimeoutExpired:
        log(f"[{job_idx:02d}/{total}] TIMEOUT {dataset} alpha={alpha} seed={seed}")
        return {"dataset": dataset, "alpha": alpha, "seed": seed, "ok": False, "metrics": {}, "elapsed": 1800, "logfile": logfile}

def main():
    jobs = []
    for ds, per_node in DATASETS:
        for seed in SEEDS:
            jobs.append((ds, per_node, ALPHA, seed))
    total = len(jobs)
    print(f"=== A1.3: {total} jobs, {N_PARALLEL} parallel ===")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as executor:
        futures = {executor.submit(run_job, *job, idx + 1, total): job for idx, job in enumerate(jobs)}
        for future in as_completed(futures):
            results.append(future.result())

    ok = sum(1 for r in results if r["ok"])
    print(f"\n=== Done: {ok}/{total} succeeded ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")

    out_path = os.path.join(BASE_DIR, "results", "a1_3_energy_expansion_raw.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved raw results: {out_path}")

if __name__ == "__main__":
    main()
