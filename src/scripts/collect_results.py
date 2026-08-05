"""
Aggregate STC evaluation JSON files into a unified CSV and LaTeX table snippet.

Usage:
    python scripts/collect_results.py
    python scripts/collect_results.py --results-dir results --out results/summary_table.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


COLUMNS = ["dataset", "model", "mae", "rmse", "mape", "nmae", "mase", "latency_ms", "params"]


def _safe_float(value):
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _safe_int(value):
    if value is None:
        return math.nan
    try:
        return int(value)
    except (TypeError, ValueError):
        return math.nan


def _collect_main_results(results_dir: Path) -> list[dict]:
    rows = []
    named_paths = sorted(results_dir.glob("results_*.json"))
    legacy_hyphen_paths = sorted(results_dir.glob("results-*.json"))
    legacy_flat_path = results_dir / "results.json"

    if legacy_flat_path.exists():
        print(f"[INFO] Ignoring legacy aggregate file without dataset suffix: {legacy_flat_path.name}")
    for path in legacy_hyphen_paths:
        print(f"[INFO] Ignoring legacy result file with non-canonical name: {path.name}")

    for path in named_paths:
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"[WARN] Failed to parse {path}: {exc}")
            continue

        if not isinstance(payload, list):
            print(f"[WARN] Skipping {path}: expected a list of model dicts")
            continue

        suffix = path.stem[len("results") :]
        dataset = suffix.lstrip("_-") or "unknown"

        for item in payload:
            if not isinstance(item, dict):
                print(f"[WARN] Skipping non-dict item in {path}")
                continue

            if "nmae" not in item:
                print(f"[WARN] Missing nmae in {path.name} for model '{item.get('name', 'unknown')}'")

            rows.append(
                {
                    "dataset": dataset,
                    "model": item.get("name", "unknown"),
                    "mae": _safe_float(item.get("mae")),
                    "rmse": _safe_float(item.get("rmse")),
                    "mape": _safe_float(item.get("mape")),
                    "nmae": _safe_float(item.get("nmae")),
                    "mase": _safe_float(item.get("mase")),
                    "latency_ms": _safe_float(item.get("latency_ms")),
                    "params": _safe_int(item.get("params")),
                }
            )

    return rows


def _collect_baselines(results_dir: Path) -> list[dict]:
    rows = []
    baseline_dir = results_dir / "baselines"
    if not baseline_dir.exists():
        print(f"[INFO] Baseline dir not found: {baseline_dir}")
        return rows

    for path in sorted(baseline_dir.glob("*.json")):
        try:
            item = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"[WARN] Failed to parse {path}: {exc}")
            continue

        if not isinstance(item, dict):
            print(f"[WARN] Skipping {path}: expected a dict")
            continue

        dataset = item.get("dataset")
        if not dataset:
            stem = path.stem
            dataset = stem.split("_", 1)[1] if "_" in stem else "unknown"

        if "nmae" not in item:
            print(f"[WARN] Missing nmae in {path.name} for model '{item.get('model', 'unknown')}'")

        rows.append(
            {
                "dataset": dataset,
                "model": item.get("model", "unknown"),
                "mae": _safe_float(item.get("mae")),
                "rmse": _safe_float(item.get("rmse")),
                "mape": _safe_float(item.get("mape")),
                "nmae": _safe_float(item.get("nmae")),
                "mase": _safe_float(item.get("mase")),
                "latency_ms": _safe_float(item.get("latency_ms")),
                "params": _safe_int(item.get("params")),
            }
        )

    return rows


def _fmt_float(value, digits=4, suffix=""):
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}{suffix}"


def _fmt_latency(value):
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}ms"


def _fmt_params(value):
    if pd.isna(value):
        return "N/A"
    return f"{int(value):,}"


def render_latex(df: pd.DataFrame) -> str:
    lines = []
    for dataset, group in df.groupby("dataset", sort=False):
        lines.append(f"% Dataset: {dataset}")
        for _, row in group.iterrows():
            lines.append(
                f"{row['model']} & "
                f"{_fmt_float(row['mae'])} & "
                f"{_fmt_float(row['rmse'])} & "
                f"{_fmt_float(row['mape'], digits=1, suffix='%')} & "
                f"{_fmt_float(row['nmae'], digits=3)} & "
                f"{_fmt_float(row['mase'], digits=3)} & "
                f"{_fmt_latency(row['latency_ms'])} & "
                f"{_fmt_params(row['params'])} \\\\"
            )
        lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule":
        lines.pop()
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results", help="Directory containing evaluation JSON files")
    parser.add_argument("--out", default="results/summary_table.csv", help="CSV output path")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_path = Path(args.out)

    rows = _collect_main_results(results_dir) + _collect_baselines(results_dir)
    if not rows:
        raise SystemExit(f"No result rows found under {results_dir}")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.sort_values(
        by=["dataset", "nmae", "model"],
        ascending=[True, True, True],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] Wrote {len(df)} rows to {out_path}")
    print()
    print(render_latex(df))


if __name__ == "__main__":
    main()
