#!/usr/bin/env python3
"""Run an overnight gated ST-Chronos c168 energy retrain queue.

Policy:
1. Wait for the already-running ECL c168 job.
2. Continue only if ECL c168 beats canonical ECL ST-Chronos by nMAE.
3. Train OPSD-Wind, SDWPF, then Solar-AL sequentially.
4. After every dataset, stop the queue if the new c168 teacher does not beat
   that dataset's canonical ST-Chronos teacher by nMAE.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
TAG = "c168_v1_b8ga4"
ECL_PATTERN = f"train_teacher.py.*{TAG}"


@dataclass(frozen=True)
class DatasetJob:
    dataset: str
    old_json: Path
    new_json: Path
    train_log: Path
    gpu_log: Path
    per_node_norm: bool
    wait_only: bool = False

    @property
    def label(self) -> str:
        return self.dataset.upper()


JOBS = [
    DatasetJob(
        dataset="ecl",
        old_json=REPO / "results" / "results_ecl.json",
        new_json=REPO / "results" / f"teacher_ecl_{TAG}.json",
        train_log=Path(f"/tmp/train_teacher_ecl_{TAG}.log"),
        gpu_log=Path(f"/tmp/train_teacher_ecl_{TAG}_gpu.csv"),
        per_node_norm=True,
        wait_only=True,
    ),
    DatasetJob(
        dataset="opsd-wind",
        old_json=REPO / "results" / "results_opsd-wind.json",
        new_json=REPO / "results" / f"teacher_opsd-wind_{TAG}.json",
        train_log=Path(f"/tmp/train_teacher_opsd-wind_{TAG}.log"),
        gpu_log=Path(f"/tmp/train_teacher_opsd-wind_{TAG}_gpu.csv"),
        per_node_norm=True,
    ),
    DatasetJob(
        dataset="sdwpf",
        old_json=REPO / "results" / "results_sdwpf.json",
        new_json=REPO / "results" / f"teacher_sdwpf_{TAG}.json",
        train_log=Path(f"/tmp/train_teacher_sdwpf_{TAG}.log"),
        gpu_log=Path(f"/tmp/train_teacher_sdwpf_{TAG}_gpu.csv"),
        per_node_norm=False,
    ),
    DatasetJob(
        dataset="solar-al",
        old_json=REPO / "results" / "results_solar-al.json",
        new_json=REPO / "results" / f"teacher_solar-al_{TAG}.json",
        train_log=Path(f"/tmp/train_teacher_solar-al_{TAG}.log"),
        gpu_log=Path(f"/tmp/train_teacher_solar-al_{TAG}_gpu.csv"),
        per_node_norm=False,
    ),
]


def log(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def pgrep(pattern: str) -> list[str]:
    result = subprocess.run(
        ["pgrep", "-af", pattern],
        cwd=REPO,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    rows = []
    own_pid = os.getpid()
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            pid = int(line.split(maxsplit=1)[0])
        except ValueError:
            continue
        if pid == own_pid:
            continue
        if "pgrep" in line or "watch_c168_then_opsd.py" in line:
            continue
        rows.append(line)
    return rows


def wait_for_ecl(interval_sec: int = 60) -> None:
    log(f"Waiting for active ECL retrain matching: {ECL_PATTERN}")
    while True:
        rows = pgrep(ECL_PATTERN)
        if not rows:
            log("No active ECL c168 training process found.")
            return
        log(f"ECL still running; matched {len(rows)} process rows.")
        time.sleep(interval_sec)


def load_json_list(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected JSON shape in {path}: {type(data).__name__}")


def find_teacher_nmae(path: Path) -> float:
    rows = load_json_list(path)
    for row in rows:
        name = str(row.get("name", "")).lower()
        if "teacher" in name and "st-chronos" in name:
            value = row.get("nmae")
            if value is None:
                raise ValueError(f"Teacher row has no nMAE in {path}")
            return float(value)
    raise ValueError(f"No ST-Chronos teacher row found in {path}")


def start_gpu_monitor(gpu_log: Path) -> subprocess.Popen:
    gpu_log.parent.mkdir(parents=True, exist_ok=True)
    f = gpu_log.open("w", encoding="utf-8")
    return subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,memory.used,utilization.gpu,utilization.memory,power.draw",
            "--format=csv",
            "-l",
            "5",
        ],
        stdout=f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        cwd=REPO,
        start_new_session=True,
    )


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def train_command(job: DatasetJob) -> list[str]:
    cmd = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        "chronos_env",
        "python",
        "-u",
        "scripts/train_teacher.py",
        "--dataset",
        job.dataset,
        "--normalize",
        "--input-len",
        "168",
        "--output-len",
        "12",
        "--batch-size",
        "8",
        "--grad-accum-steps",
        "4",
        "--epochs",
        "20",
        "--patience",
        "5",
        "--num-workers",
        "4",
        "--checkpoint-tag",
        TAG,
        "--results-json",
        str(job.new_json.relative_to(REPO)),
    ]
    if job.per_node_norm:
        cmd.insert(cmd.index("--input-len"), "--per-node-norm")
    return cmd


def run_training(job: DatasetJob) -> int:
    cmd = train_command(job)
    log(f"Starting {job.label} c168 retrain.")
    log("Command: " + " ".join(cmd))
    monitor = start_gpu_monitor(job.gpu_log)
    try:
        with job.train_log.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                cmd,
                cwd=REPO,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        log(f"{job.label} training exited with code {result.returncode}.")
        return int(result.returncode)
    finally:
        stop_process(monitor)


def gate(job: DatasetJob) -> bool:
    new_nmae = find_teacher_nmae(job.new_json)
    old_nmae = find_teacher_nmae(job.old_json)
    log(f"{job.label} c168 nMAE={new_nmae:.6f}; canonical teacher nMAE={old_nmae:.6f}")
    if new_nmae < old_nmae:
        log(f"Gate passed for {job.label}.")
        return True
    log(f"Gate failed for {job.label}; stopping queue.")
    return False


def main() -> int:
    log("Watchdog chain started: ECL -> OPSD-Wind -> SDWPF -> Solar-AL.")

    for index, job in enumerate(JOBS):
        if job.wait_only:
            wait_for_ecl()
        else:
            exit_code = run_training(job)
            if exit_code != 0:
                log(f"Stopping queue because {job.label} training failed.")
                return exit_code

        try:
            passed = gate(job)
        except Exception as exc:
            log(f"Stopping queue: unable to evaluate {job.label} gate: {exc}")
            return 2
        if not passed:
            return 0
        if index + 1 < len(JOBS):
            log(f"Continuing to next dataset: {JOBS[index + 1].label}.")

    log("Watchdog chain completed all datasets.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
