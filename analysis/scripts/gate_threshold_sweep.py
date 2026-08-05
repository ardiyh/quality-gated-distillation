#!/usr/bin/env python3
"""Sweep teacher-ratio thresholds against observed KD outcomes."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = SCRIPT_DIR.parent
PAPER3_DIR = ANALYSIS_DIR.parent
ROOT_DIR = PAPER3_DIR.parent
OUT_DIR = ANALYSIS_DIR / "results"
GATE_EVIDENCE_PATH = OUT_DIR / "gate_evidence.csv"
THRESHOLDS = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


def resolve_paper2_results() -> Path:
    candidates = []
    if os.environ.get("PAPER2_RESULTS_DIR"):
        candidates.append(Path(os.environ["PAPER2_RESULTS_DIR"]).expanduser())
    candidates.extend(
        [
            ROOT_DIR / "paper2_STC" / "STC-code" / "results",
            ROOT_DIR / "STC-code" / "results",
            Path("/workspace/STC-code/results"),
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    searched = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"Could not locate Paper 2 results directory. Searched:\n{searched}")


PAPER2_RESULTS = resolve_paper2_results()
SEASONAL_NAIVE_PATH = PAPER2_RESULTS / "seasonal_naive_results.json"


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def fmt_threshold(value: float) -> str:
    return f"{value:g}"


def predict_kd_not_helped(
    gate_row: dict[str, object], seasonal_naive_nmae: dict[str, float], threshold: float
) -> tuple[bool, float | None, str]:
    dataset = str(gate_row["dataset"])
    if dataset in seasonal_naive_nmae and seasonal_naive_nmae[dataset] > 0:
        ratio = float(gate_row["teacher_nmae"]) / seasonal_naive_nmae[dataset]
        return ratio > threshold, ratio, "seasonal_ratio"

    return float(gate_row["teacher_advantage"]) <= 0.0, None, "teacher_advantage"


def build_threshold_rows(
    gate_rows: Iterable[dict[str, object]], seasonal_naive_nmae: dict[str, float], thresholds: Iterable[float]
) -> list[dict[str, object]]:
    rows = []
    gate_rows = list(gate_rows)
    for threshold in thresholds:
        correct = 0
        predicted_not_helped = 0
        actual_not_helped = 0
        false_positive = 0
        false_negative = 0
        seasonal_ratio_rows = 0
        advantage_fallback_rows = 0
        by_domain = {"energy": {"correct": 0, "n": 0}, "traffic": {"correct": 0, "n": 0}}

        for gate_row in gate_rows:
            predicted, _, source = predict_kd_not_helped(gate_row, seasonal_naive_nmae, threshold)
            actual = not parse_bool(gate_row["kd_helped"])
            domain = str(gate_row["domain"])
            is_correct = predicted == actual

            correct += int(is_correct)
            predicted_not_helped += int(predicted)
            actual_not_helped += int(actual)
            false_positive += int(predicted and not actual)
            false_negative += int((not predicted) and actual)
            seasonal_ratio_rows += int(source == "seasonal_ratio")
            advantage_fallback_rows += int(source == "teacher_advantage")
            by_domain[domain]["correct"] += int(is_correct)
            by_domain[domain]["n"] += 1

        rows.append(
            {
                "threshold": fmt_threshold(threshold),
                "n_rows": len(gate_rows),
                "correct": correct,
                "accuracy": f"{correct / len(gate_rows):.3f}",
                "predicted_kd_not_helped": predicted_not_helped,
                "actual_kd_not_helped": actual_not_helped,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "energy_correct": by_domain["energy"]["correct"],
                "energy_n": by_domain["energy"]["n"],
                "traffic_correct": by_domain["traffic"]["correct"],
                "traffic_n": by_domain["traffic"]["n"],
                "seasonal_ratio_rows": seasonal_ratio_rows,
                "advantage_fallback_rows": advantage_fallback_rows,
            }
        )
    return rows


def load_gate_rows(path: Path) -> list[dict[str, object]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_seasonal_naive_nmae(path: Path) -> dict[str, float]:
    with path.open() as f:
        raw = json.load(f)
    return {dataset: float(values["nmae"]) for dataset, values in raw.items() if "nmae" in values}


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    gate_rows = load_gate_rows(GATE_EVIDENCE_PATH)
    seasonal_naive_nmae = load_seasonal_naive_nmae(SEASONAL_NAIVE_PATH)
    rows = build_threshold_rows(gate_rows, seasonal_naive_nmae, THRESHOLDS)
    out_path = OUT_DIR / "gate_threshold_sweep.csv"
    write_rows(out_path, rows)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
