import argparse
import csv
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
SUMMARY_CSV = RESULTS_DIR / "summary_table.csv"
SUMMARY_JSON = RESULTS_DIR / "teacher_stage1_summary.json"

ENERGY_DATASETS = {
    "sdwpf": {"per_node_norm": False},
    "opsd-wind": {"per_node_norm": True},
    "acn-ev": {"per_node_norm": True},
    "ecl": {"per_node_norm": True},
    "solar-al": {"per_node_norm": False},
}

RECIPES = {
    "r1": {"unfreeze_layers": 2, "pool_mode": "attention", "gat_layers": 2, "lr_backbone": 1e-5},
    "r2": {"unfreeze_layers": 4, "pool_mode": "attention", "gat_layers": 2, "lr_backbone": 1e-5},
    "r3": {"unfreeze_layers": 2, "pool_mode": "attention", "gat_layers": 1, "lr_backbone": 2e-5},
    "r4": {"unfreeze_layers": 4, "pool_mode": "mean", "gat_layers": 2, "lr_backbone": 5e-6},
}


def load_summary_rows():
    with SUMMARY_CSV.open() as f:
        return list(csv.DictReader(f))


def get_reference_rows(dataset, summary_rows):
    dataset_rows = [row for row in summary_rows if row["dataset"] == dataset]
    canonical_teacher = next((row for row in dataset_rows if row["model"] == "Teacher (ST-Chronos)"), None)

    baseline_rows = [row for row in dataset_rows if row["model"] != "Teacher (ST-Chronos)"]
    best_baseline = None
    if baseline_rows:
        best_baseline = min(
            baseline_rows,
            key=lambda row: float(row["nmae"]) if row["nmae"] else float("inf"),
        )
    return canonical_teacher, best_baseline


def backup_canonical_teacher(dataset, backup_root):
    copied = []
    for name in (f"teacher_{dataset}_tuned.pth", f"teacher_{dataset}_v2.pth"):
        src = MODELS_DIR / name
        if src.exists():
            dest = backup_root / name
            if not dest.exists():
                shutil.copy2(src, dest)
            copied.append(dest.name)
    return copied


def run_command(cmd, log_path, dry_run=False):
    print("RUN", " ".join(cmd))
    print("LOG", log_path)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        subprocess.run(cmd, cwd=BASE_DIR, stdout=log_file, stderr=subprocess.STDOUT, check=True)


def load_teacher_eval_row(eval_json_path):
    data = json.loads(Path(eval_json_path).read_text())
    for row in data:
        if row["name"] == "Teacher (ST-Chronos)":
            return row
    raise ValueError(f"Teacher row not found in {eval_json_path}")


def upsert_summary(summary_rows, record, key_fields=("dataset", "recipe")):
    def key(row):
        return tuple(row[field] for field in key_fields)

    record_key = key(record)
    kept = [row for row in summary_rows if key(row) != record_key]
    kept.append(record)
    kept.sort(key=key)
    return kept


def should_skip_combo(summary_rows, dataset, variant, key_field="recipe"):
    return any(row["dataset"] == dataset and row[key_field] == variant for row in summary_rows)


def main():
    parser = argparse.ArgumentParser(description="Run the Stage 1 energy teacher sweep")
    parser.add_argument("--datasets", nargs="+", choices=sorted(ENERGY_DATASETS), default=sorted(ENERGY_DATASETS))
    parser.add_argument("--recipes", nargs="+", choices=sorted(RECIPES), default=sorted(RECIPES))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true",
                        help="Skip dataset/recipe combinations already present in results/teacher_stage1_summary.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary_rows = load_summary_rows()
    stage1_summary = []
    if SUMMARY_JSON.exists():
        stage1_summary = json.loads(SUMMARY_JSON.read_text())

    timestamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    backup_root = MODELS_DIR / "backups" / timestamp
    if not args.dry_run:
        backup_root.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        per_node_norm = ENERGY_DATASETS[dataset]["per_node_norm"]
        backed_up = backup_canonical_teacher(dataset, backup_root) if not args.dry_run else []
        canonical_teacher, best_baseline = get_reference_rows(dataset, summary_rows)
        print(f"DATASET {dataset} | backup={backed_up}")

        for recipe, config in RECIPES.items():
            if recipe not in args.recipes:
                continue
            if args.resume and should_skip_combo(stage1_summary, dataset, recipe, key_field="recipe"):
                print(f"SKIP {dataset} {recipe} (already present in {SUMMARY_JSON})")
                continue

            checkpoint_name = f"teacher_{dataset}_{recipe}.pth"
            train_log = Path(f"/tmp/teacher_{dataset}_{recipe}.log")
            eval_log = Path(f"/tmp/eval_teacher_{dataset}_{recipe}.log")
            eval_json = Path(f"/tmp/eval_teacher_{dataset}_{recipe}.json")

            train_cmd = [
                "conda", "run", "--no-capture-output", "-n", "chronos_env",
                "python", "-u", "scripts/train_teacher.py",
                "--dataset", dataset,
                "--normalize",
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--grad-accum-steps", str(args.grad_accum_steps),
                "--num-workers", str(args.num_workers),
                "--gradient-checkpointing",
                "--checkpoint-tag", recipe,
                "--unfreeze-layers", str(config["unfreeze_layers"]),
                "--pool-mode", config["pool_mode"],
                "--gat-layers", str(config["gat_layers"]),
                "--lr-backbone", str(config["lr_backbone"]),
            ]
            if per_node_norm:
                train_cmd.append("--per-node-norm")

            run_command(train_cmd, train_log, dry_run=args.dry_run)

            eval_cmd = [
                "conda", "run", "--no-capture-output", "-n", "chronos_env",
                "python", "-u", "scripts/evaluate_all.py",
                "--dataset", dataset,
                "--normalize",
                "--teacher-checkpoint", checkpoint_name,
                "--teacher-unfreeze-layers", str(config["unfreeze_layers"]),
                "--teacher-pool-mode", config["pool_mode"],
                "--teacher-gat-layers", str(config["gat_layers"]),
                "--teacher-only",
                "--skip-plots",
                "--results-json", str(eval_json),
            ]
            if per_node_norm:
                eval_cmd.append("--per-node-norm")

            run_command(eval_cmd, eval_log, dry_run=args.dry_run)

            if args.dry_run:
                continue

            teacher_row = load_teacher_eval_row(eval_json)
            record = {
                "dataset": dataset,
                "recipe": recipe,
                "checkpoint": checkpoint_name,
                "mae": teacher_row["mae"],
                "rmse": teacher_row["rmse"],
                "mape": teacher_row["mape"],
                "nmae": teacher_row["nmae"],
                "mase": teacher_row["mase"],
                "latency_ms": teacher_row["latency_ms"],
                "params": teacher_row["params"],
                "canonical_teacher_nmae": float(canonical_teacher["nmae"]) if canonical_teacher and canonical_teacher["nmae"] else None,
                "best_existing_model": best_baseline["model"] if best_baseline else None,
                "best_existing_nmae": float(best_baseline["nmae"]) if best_baseline and best_baseline["nmae"] else None,
            }
            stage1_summary = upsert_summary(stage1_summary, record, key_fields=("dataset", "recipe"))
            SUMMARY_JSON.write_text(json.dumps(stage1_summary, indent=2))


if __name__ == "__main__":
    main()
