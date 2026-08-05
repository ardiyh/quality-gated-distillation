#!/usr/bin/env python3
"""A2.5: Complete traffic multi-seed runs to n=5 per cell.

Only runs the seeds missing from results/multiseed_summary.json, inferred as
seeds 0..(n-1) already done (sequential run order), n..4 missing. Based on:
  metr-la:  base n=2 -> missing {2,3,4} | kdat n=1 -> missing {1,2,3,4}
  pems-bay: base n=2 -> missing {2,3,4} | kdat n=2 -> missing {2,3,4}
  pems03:   base n=2 -> missing {2,3,4} | kdat n=2 -> missing {2,3,4}
  pems04:   base n=2 -> missing {2,3,4} | kdat n=1 -> missing {1,2,3,4}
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

DATASETS = [("metr-la", False), ("pems-bay", False), ("pems03", False), ("pems04", False)]

# Load current summary to compute missing seeds precisely (in case it's re-run later)
with open(os.path.join(BASE_DIR, "results", "multiseed_summary.json")) as f:
    SUMMARY = json.load(f)

TARGET_N = 5

def missing_seeds(dataset, variant):
    n = SUMMARY.get(dataset, {}).get(variant, {}).get("n", 0)
    return list(range(n, TARGET_N))

_print_lock = threading.Lock()

def log(msg):
    with _print_lock:
        print(msg, flush=True)

def run_job(variant, dataset, per_node, baseline, seed, job_idx, total):
    ds_tag = dataset.replace("-", "")
    logfile = f"/tmp/traffic_{variant}_{ds_tag}_seed{seed}.log"

    cmd = [
        "conda", "run", "--no-capture-output", "-n", CONDA_ENV,
        "python", "-u", os.path.join(BASE_DIR, "scripts", "train_distill_attention.py"),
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
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=BASE_DIR, timeout=1800)
        elapsed = time.time() - t0
        rc = result.returncode
        nmae = None
        with open(logfile) as f:
            for line in f:
                m = re.search(r'nMAE:\s+([\d.]+)', line)
                if m:
                    nmae = float(m.group(1))
        status = "OK" if rc == 0 else f"FAIL(rc={rc})"
        nmae_str = f"nMAE={nmae:.4f}" if nmae is not None else "nMAE=?"
        log(f"[{job_idx:02d}/{total}] {status} {variant} {dataset} seed={seed} -> {nmae_str} ({elapsed:.0f}s)")
        return {"ok": rc == 0, "nmae": nmae, "elapsed": elapsed, "variant": variant, "dataset": dataset, "seed": seed}
    except subprocess.TimeoutExpired:
        log(f"[{job_idx:02d}/{total}] TIMEOUT {variant} {dataset} seed={seed}")
        return {"ok": False, "nmae": None, "elapsed": 1800, "variant": variant, "dataset": dataset, "seed": seed}

def main():
    jobs = []
    for ds, per_node in DATASETS:
        for seed in missing_seeds(ds, "attn_baseline"):
            jobs.append(("attn_baseline", ds, per_node, True, seed))
        for seed in missing_seeds(ds, "attn_kdat"):
            jobs.append(("attn_kdat", ds, per_node, False, seed))

    total = len(jobs)
    print(f"=== A2.5: {total} missing jobs, {N_PARALLEL} parallel ===")
    for j in jobs:
        print(f"  planned: {j[0]} {j[1]} seed={j[4]}")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as executor:
        futures = {executor.submit(run_job, *job, idx + 1, total): job for idx, job in enumerate(jobs)}
        for future in as_completed(futures):
            results.append(future.result())

    ok = sum(1 for r in results if r["ok"])
    print(f"\n=== Done: {ok}/{total} succeeded ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")

if __name__ == "__main__":
    main()
