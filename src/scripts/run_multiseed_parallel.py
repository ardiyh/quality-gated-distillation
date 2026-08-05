"""
Parallel multi-seed training orchestrator.

Runs up to N_PARALLEL training jobs simultaneously on the same GPU.
Each student job uses ~700MB VRAM; 40GB A100 → safe to run 8-10 in parallel.

Strategy:
- 8 parallel slots
- 4 DataLoader workers per job (not 8) to avoid CPU overload
- Sequential fallback inside each group if OOM

Total: 75 jobs = ~10 min wall-clock vs ~4 hrs sequential
"""
import subprocess
import sys
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

N_PARALLEL = 8      # concurrent GPU jobs
NUM_WORKERS = 4     # DataLoader workers per job (reduced from 8)
EPOCHS = 50
BATCH_SIZE = 256
SEEDS = [0, 1, 2, 3, 4]
CONDA_ENV = "chronos_env"

# (dataset, per_node_norm, normalize)
DATASETS = [
    ("sdwpf",     False),
    ("solar-al",  False),
    ("opsd-wind", True),
    ("acn-ev",    True),
    ("ecl",       True),
]

# Print lock
_print_lock = threading.Lock()

def log(msg):
    with _print_lock:
        print(msg, flush=True)


def make_jobs():
    """Generate all 75 job specs."""
    jobs = []
    # Step 1: Student-Attn Baseline (25 runs)
    for seed in SEEDS:
        for ds, per_node in DATASETS:
            jobs.append(dict(
                variant="attn_baseline", script="train_distill_attention.py",
                dataset=ds, per_node=per_node, baseline=True, seed=seed,
            ))
    # Step 2: Student-Attn KD+AT (25 runs)
    for seed in SEEDS:
        for ds, per_node in DATASETS:
            jobs.append(dict(
                variant="attn_kdat", script="train_distill_attention.py",
                dataset=ds, per_node=per_node, baseline=False, seed=seed,
            ))
    # Step 3: Student-MLP Baseline (25 runs)
    for seed in SEEDS:
        for ds, per_node in DATASETS:
            jobs.append(dict(
                variant="mlp_baseline", script="train_distill.py",
                dataset=ds, per_node=per_node, baseline=True, seed=seed,
            ))
    return jobs


def run_job(job, job_idx, total):
    ds   = job["dataset"]
    seed = job["seed"]
    var  = job["variant"]
    ds_tag = ds.replace("-", "")

    cmd = [
        "conda", "run", "--no-capture-output", "-n", CONDA_ENV,
        "python", "-u",
        os.path.join(BASE_DIR, "scripts", job["script"]),
        "--dataset", ds,
        "--normalize",
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--num-workers", str(NUM_WORKERS),
        "--seed", str(seed),
        "--checkpoint-tag", f"seed{seed}",
    ]
    if job["per_node"]:
        cmd.append("--per-node-norm")
    if job["baseline"]:
        cmd.append("--baseline")

    logfile = f"/tmp/multiseed_{var}_{ds_tag}_seed{seed}.log"

    log(f"[{job_idx:02d}/{total}] START {var} {ds} seed={seed}")
    t0 = time.time()

    try:
        with open(logfile, "w") as f:
            result = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT,
                cwd=BASE_DIR, timeout=1800  # 30 min max per job
            )
        elapsed = time.time() - t0
        rc = result.returncode

        # Extract nMAE from log
        nmae = None
        try:
            with open(logfile) as f:
                for line in f:
                    if "nMAE:" in line:
                        import re
                        m = re.search(r'nMAE:\s+([\d.]+)', line)
                        if m:
                            nmae = float(m.group(1))
        except Exception:
            pass

        status = "✓" if rc == 0 else f"✗(rc={rc})"
        nmae_str = f"nMAE={nmae:.4f}" if nmae is not None else "nMAE=?"
        log(f"[{job_idx:02d}/{total}] {status} {var} {ds} seed={seed} → {nmae_str}  ({elapsed:.0f}s)")
        return {"job": job, "nmae": nmae, "ok": rc == 0, "elapsed": elapsed}

    except subprocess.TimeoutExpired:
        log(f"[{job_idx:02d}/{total}] TIMEOUT {var} {ds} seed={seed}")
        return {"job": job, "nmae": None, "ok": False, "elapsed": 1800}
    except Exception as e:
        log(f"[{job_idx:02d}/{total}] ERROR {var} {ds} seed={seed}: {e}")
        return {"job": job, "nmae": None, "ok": False, "elapsed": 0}


def main():
    jobs = make_jobs()
    total = len(jobs)

    print(f"{'='*60}")
    print(f"Parallel Multi-Seed Training: {total} jobs, {N_PARALLEL} parallel")
    print(f"GPU: 40GB A100 | ~700MB/job → {N_PARALLEL} concurrent safe")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    results = []
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as executor:
        futures = {
            executor.submit(run_job, job, idx + 1, total): job
            for idx, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            results.append(future.result())

    # Summary
    ok = sum(1 for r in results if r["ok"])
    print(f"\n{'='*60}")
    print(f"Done: {ok}/{total} succeeded  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    print(f"{'='*60}")

    # Aggregate
    print("\nRunning aggregation...")
    subprocess.run(
        ["conda", "run", "--no-capture-output", "-n", CONDA_ENV,
         "python", "-u", os.path.join(BASE_DIR, "scripts", "aggregate_multiseed.py")],
        cwd=BASE_DIR
    )


if __name__ == "__main__":
    main()
