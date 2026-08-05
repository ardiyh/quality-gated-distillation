"""
Rerun failed multi-seed jobs (OOM victims from first run).
N_PARALLEL=4 to stay safely under 40GB VRAM.
"""
import subprocess, threading, time, re, os
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_PARALLEL = 4
NUM_WORKERS = 4
EPOCHS = 50
BATCH_SIZE = 256
CONDA_ENV = "chronos_env"

_print_lock = threading.Lock()
def log(msg):
    with _print_lock:
        print(msg, flush=True)

# --- Failed jobs to rerun ---
# attn_kdat failures
ATTN_KDAT_RERUN = [
    # (dataset, per_node, seed)
    ("opsd-wind", True,  0),
    ("opsd-wind", True,  1),
    ("opsd-wind", True,  2),
    ("opsd-wind", True,  3),
    ("opsd-wind", True,  4),
    ("sdwpf",     False, 4),
    ("solar-al",  False, 4),
    ("acn-ev",    True,  3),
    ("acn-ev",    True,  4),
    ("ecl",       True,  3),
    ("ecl",       True,  4),
]

# mlp_baseline: all 25 failed
DATASETS = [
    ("sdwpf",     False),
    ("solar-al",  False),
    ("opsd-wind", True),
    ("acn-ev",    True),
    ("ecl",       True),
]
MLP_BASELINE_RERUN = [(ds, pn, s) for s in range(5) for ds, pn in DATASETS]


def run_job(script, variant, dataset, per_node, baseline, seed, job_idx, total):
    ds_tag = dataset.replace("-", "")
    logfile = f"/tmp/multiseed_{variant}_{ds_tag}_seed{seed}.log"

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
                                    cwd=BASE_DIR, timeout=3600)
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
        return rc == 0
    except subprocess.TimeoutExpired:
        log(f"[{job_idx:02d}/{total}] TIMEOUT {variant} {dataset} seed={seed}")
        return False
    except Exception as e:
        log(f"[{job_idx:02d}/{total}] ERROR: {e}")
        return False


def main():
    jobs = []
    for ds, pn, s in ATTN_KDAT_RERUN:
        jobs.append(("train_distill_attention.py", "attn_kdat", ds, pn, False, s))
    for ds, pn, s in MLP_BASELINE_RERUN:
        jobs.append(("train_distill.py", "mlp_baseline", ds, pn, True, s))

    total = len(jobs)
    print(f"{'='*60}")
    print(f"RERUN: {total} failed jobs, N_PARALLEL={N_PARALLEL}")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    ok = 0
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as executor:
        futures = {
            executor.submit(run_job, *job, idx+1, total): job
            for idx, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            if future.result():
                ok += 1

    print(f"\n{'='*60}")
    print(f"Done: {ok}/{total} succeeded  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    print(f"{'='*60}")

    print("\nAggregating results...")
    subprocess.run(
        ["conda", "run", "--no-capture-output", "-n", CONDA_ENV,
         "python", "-u", os.path.join(BASE_DIR, "scripts", "aggregate_multiseed.py")],
        cwd=BASE_DIR
    )


if __name__ == "__main__":
    main()
