import argparse
import csv
import datetime as dt
import json
import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
SUMMARY_CSV = RESULTS_DIR / "summary_table.csv"
STAGE1_SUMMARY_JSON = RESULTS_DIR / "teacher_stage1_summary.json"
SUMMARY_JSON = RESULTS_DIR / "teacher_stage2_summary.json"

STAGE2_DATASETS = {
    "ecl": {
        "per_node_norm": True,
        "anchor_recipe": "r2",
        "teacher_unfreeze_layers": 4,
        "teacher_pool_mode": "attention",
        "teacher_gat_layers": 2,
        "base_lr_backbone": 1e-5,
    },
    "sdwpf": {
        "per_node_norm": False,
        "anchor_recipe": "r2",
        "teacher_unfreeze_layers": 4,
        "teacher_pool_mode": "attention",
        "teacher_gat_layers": 2,
        "base_lr_backbone": 1e-5,
    },
    "opsd-wind": {
        "per_node_norm": True,
        "anchor_recipe": "r4",
        "teacher_unfreeze_layers": 4,
        "teacher_pool_mode": "mean",
        "teacher_gat_layers": 2,
        "base_lr_backbone": 5e-6,
    },
}

STAGE2_VARIANTS = {
    "v1": {"lr": 1e-3, "patience": 8, "lr_backbone_mode": "base"},
    "v2": {"lr": 1e-3, "patience": 5, "lr_backbone_mode": "half"},
    "v3": {"lr": 1e-3, "patience": 5, "lr_backbone_mode": "double"},
    "v4": {"lr": 5e-4, "patience": 5, "lr_backbone_mode": "base"},
}


def load_summary_rows():
    with SUMMARY_CSV.open() as f:
        return list(csv.DictReader(f))


def load_stage1_summary_rows():
    if not STAGE1_SUMMARY_JSON.exists():
        return []
    return json.loads(STAGE1_SUMMARY_JSON.read_text())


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


def load_stage1_anchor_nmae(dataset, anchor_recipe):
    for row in load_stage1_summary_rows():
        if row["dataset"] == dataset and row["recipe"] == anchor_recipe:
            return float(row["nmae"])
    raise ValueError(f"Stage 1 anchor row not found for dataset={dataset}, recipe={anchor_recipe}")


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


def upsert_summary(summary_rows, record, key_fields=("dataset", "variant")):
    def key(row):
        return tuple(row[field] for field in key_fields)

    record_key = key(record)
    kept = [row for row in summary_rows if key(row) != record_key]
    kept.append(record)
    kept.sort(key=key)
    return kept


def should_skip_combo(summary_rows, dataset, variant, key_field="variant"):
    return any(row["dataset"] == dataset and row[key_field] == variant for row in summary_rows)


def resolve_backbone_lr(base_lr, mode):
    if mode == "base":
        return base_lr
    if mode == "half":
        return base_lr / 2
    if mode == "double":
        return base_lr * 2
    raise ValueError(mode)


def build_train_command(dataset, dataset_cfg, variant_cfg, epochs, batch_size, grad_accum_steps, num_workers, variant):
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "chronos_env",
        "python", "-u", "scripts/train_teacher.py",
        "--dataset", dataset,
        "--normalize",
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--grad-accum-steps", str(grad_accum_steps),
        "--num-workers", str(num_workers),
        "--gradient-checkpointing",
        "--checkpoint-tag", f"s2_{variant}",
        "--unfreeze-layers", str(dataset_cfg["teacher_unfreeze_layers"]),
        "--pool-mode", dataset_cfg["teacher_pool_mode"],
        "--gat-layers", str(dataset_cfg["teacher_gat_layers"]),
        "--lr", str(variant_cfg["lr"]),
        "--lr-backbone", str(resolve_backbone_lr(dataset_cfg["base_lr_backbone"], variant_cfg["lr_backbone_mode"])),
        "--patience", str(variant_cfg["patience"]),
    ]
    if dataset_cfg["per_node_norm"]:
        cmd.append("--per-node-norm")
    return cmd


def build_eval_command(dataset, dataset_cfg, checkpoint_name, eval_json_path):
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "chronos_env",
        "python", "-u", "scripts/evaluate_all.py",
        "--dataset", dataset,
        "--normalize",
        "--teacher-version", "v2",
        "--teacher-checkpoint", checkpoint_name,
        "--teacher-unfreeze-layers", str(dataset_cfg["teacher_unfreeze_layers"]),
        "--teacher-pool-mode", dataset_cfg["teacher_pool_mode"],
        "--teacher-gat-layers", str(dataset_cfg["teacher_gat_layers"]),
        "--teacher-only",
        "--skip-plots",
        "--results-json", str(eval_json_path),
    ]
    if dataset_cfg["per_node_norm"]:
        cmd.append("--per-node-norm")
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Run the Stage 2 energy teacher sweep")
    parser.add_argument("--datasets", nargs="+", choices=sorted(STAGE2_DATASETS), default=sorted(STAGE2_DATASETS))
    parser.add_argument("--variants", nargs="+", choices=sorted(STAGE2_VARIANTS), default=sorted(STAGE2_VARIANTS))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true",
                        help="Skip dataset/variant combinations already present in results/teacher_stage2_summary.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary_rows = load_summary_rows()
    stage2_summary = []
    if SUMMARY_JSON.exists():
        stage2_summary = json.loads(SUMMARY_JSON.read_text())

    timestamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    print(f"STAGE2 RUN START {timestamp}")

    for dataset in args.datasets:
        dataset_cfg = STAGE2_DATASETS[dataset]
        canonical_teacher, best_baseline = get_reference_rows(dataset, summary_rows)
        stage1_anchor_nmae = load_stage1_anchor_nmae(dataset, dataset_cfg["anchor_recipe"])
        print(f"DATASET {dataset} | anchor={dataset_cfg['anchor_recipe']}")

        for variant in args.variants:
            variant_cfg = STAGE2_VARIANTS[variant]
            if args.resume and should_skip_combo(stage2_summary, dataset, variant, key_field="variant"):
                print(f"SKIP {dataset} {variant} (already present in {SUMMARY_JSON})")
                continue

            checkpoint_name = f"teacher_{dataset}_s2_{variant}.pth"
            train_log = Path(f"/tmp/teacher_{dataset}_s2_{variant}.log")
            eval_log = Path(f"/tmp/eval_teacher_{dataset}_s2_{variant}.log")
            eval_json = Path(f"/tmp/eval_teacher_{dataset}_s2_{variant}.json")

            train_cmd = build_train_command(
                dataset=dataset,
                dataset_cfg=dataset_cfg,
                variant_cfg=variant_cfg,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                num_workers=args.num_workers,
                variant=variant,
            )
            run_command(train_cmd, train_log, dry_run=args.dry_run)

            eval_cmd = build_eval_command(dataset, dataset_cfg, checkpoint_name, eval_json)
            run_command(eval_cmd, eval_log, dry_run=args.dry_run)

            if args.dry_run:
                continue

            teacher_row = load_teacher_eval_row(eval_json)
            record = {
                "dataset": dataset,
                "variant": variant,
                "checkpoint": checkpoint_name,
                "mae": teacher_row["mae"],
                "rmse": teacher_row["rmse"],
                "mape": teacher_row["mape"],
                "nmae": teacher_row["nmae"],
                "mase": teacher_row["mase"],
                "latency_ms": teacher_row["latency_ms"],
                "params": teacher_row["params"],
                "stage1_anchor_nmae": stage1_anchor_nmae,
                "canonical_teacher_nmae": float(canonical_teacher["nmae"]) if canonical_teacher and canonical_teacher["nmae"] else None,
                "best_existing_model": best_baseline["model"] if best_baseline else None,
                "best_existing_nmae": float(best_baseline["nmae"]) if best_baseline and best_baseline["nmae"] else None,
            }
            stage2_summary = upsert_summary(stage2_summary, record, key_fields=("dataset", "variant"))
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            SUMMARY_JSON.write_text(json.dumps(stage2_summary, indent=2))


if __name__ == "__main__":
    main()
