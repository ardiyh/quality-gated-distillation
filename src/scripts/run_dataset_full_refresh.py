import argparse
import shlex
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.checkpoint_tags import (
    build_dcrnn_checkpoint_name,
    build_student_attention_checkpoint_name,
    build_student_mlp_checkpoint_name,
)
from utils.teacher_checkpoints import build_teacher_checkpoint_name

RESULTS_DIR = BASE_DIR / "results"
TAGGED_RESULTS_DIR = RESULTS_DIR / "tagged"

DATASET_REFRESH_CONFIG = {
    "opsd-wind": {
        "tag": "regen10",
        "teacher_recipe": "r1",
        "teacher_version": "v2",
        "per_node_norm": True,
        "teacher_unfreeze_layers": 2,
        "teacher_pool_mode": "attention",
        "teacher_gat_layers": 2,
        "teacher_lr_backbone": "1e-5",
    },
    "acn-ev": {
        "tag": "regenadj",
        "teacher_recipe": "r1",
        "teacher_version": "v2",
        "per_node_norm": True,
        "teacher_unfreeze_layers": 2,
        "teacher_pool_mode": "attention",
        "teacher_gat_layers": 2,
        "teacher_lr_backbone": "1e-5",
    },
}


def _shell_join(parts):
    return " ".join(shlex.quote(str(part)) for part in parts)


def _python_command(script_name, *args):
    return _shell_join([
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        "chronos_env",
        "python",
        "-u",
        f"scripts/{script_name}",
        *args,
    ])


def _dataset_common_args(dataset, per_node_norm):
    args = ["--dataset", dataset, "--normalize"]
    if per_node_norm:
        args.append("--per-node-norm")
    return args


def build_refresh_commands(dataset):
    if dataset not in DATASET_REFRESH_CONFIG:
        raise ValueError(f"Unsupported dataset: {dataset}")

    cfg = DATASET_REFRESH_CONFIG[dataset]
    refresh_tag = cfg["tag"]
    teacher_tag = f"{refresh_tag}_{cfg['teacher_recipe']}"
    per_node_norm = cfg["per_node_norm"]

    teacher_checkpoint = build_teacher_checkpoint_name(
        dataset=dataset,
        unfreeze_layers=cfg["teacher_unfreeze_layers"],
        pool_mode=cfg["teacher_pool_mode"],
        gat_layers=cfg["teacher_gat_layers"],
        checkpoint_tag=teacher_tag,
    )
    dcrnn_checkpoint = build_dcrnn_checkpoint_name(dataset, checkpoint_tag=refresh_tag)
    student_mlp_baseline = build_student_mlp_checkpoint_name(
        dataset,
        baseline=True,
        checkpoint_tag=refresh_tag,
    )
    student_mlp_kd = build_student_mlp_checkpoint_name(
        dataset,
        baseline=False,
        checkpoint_tag=refresh_tag,
    )
    student_attn_baseline = build_student_attention_checkpoint_name(
        dataset,
        baseline=True,
        teacher_type="chronos",
        teacher_version="v1",
        checkpoint_tag=refresh_tag,
    )
    student_attn_kd = build_student_attention_checkpoint_name(
        dataset,
        baseline=False,
        teacher_type="chronos",
        teacher_version=cfg["teacher_version"],
        checkpoint_tag=refresh_tag,
    )

    tagged_results = TAGGED_RESULTS_DIR / f"results_{dataset}_{refresh_tag}.json"
    canonical_results = RESULTS_DIR / f"results_{dataset}.json"

    commands = [
        _python_command(
            "train_teacher.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--epochs",
                "50",
                "--batch-size",
                "64",
                "--grad-accum-steps",
                "2",
                "--num-workers",
                "8",
                "--gradient-checkpointing",
                "--checkpoint-tag",
                teacher_tag,
                "--unfreeze-layers",
                str(cfg["teacher_unfreeze_layers"]),
                "--pool-mode",
                cfg["teacher_pool_mode"],
                "--gat-layers",
                str(cfg["teacher_gat_layers"]),
                "--lr-backbone",
                cfg["teacher_lr_backbone"],
            ],
        ),
        _python_command(
            "precompute_teacher.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "64",
                "--num-workers",
                "8",
                "--teacher-version",
                cfg["teacher_version"],
                "--teacher-checkpoint",
                teacher_checkpoint,
                "--teacher-unfreeze-layers",
                str(cfg["teacher_unfreeze_layers"]),
                "--teacher-pool-mode",
                cfg["teacher_pool_mode"],
                "--teacher-gat-layers",
                str(cfg["teacher_gat_layers"]),
                "--cache-tag",
                refresh_tag,
            ],
        ),
        _python_command(
            "train_dcrnn.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "128",
                "--epochs",
                "100",
                "--checkpoint-tag",
                refresh_tag,
                "--num-workers",
                "8",
            ],
        ),
        _python_command(
            "train_distill_attention.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--baseline",
                "--batch-size",
                "256",
                "--epochs",
                "50",
                "--num-workers",
                "8",
                "--checkpoint-tag",
                refresh_tag,
                "--cache-tag",
                refresh_tag,
            ],
        ),
        _python_command(
            "train_distill_attention.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "256",
                "--epochs",
                "50",
                "--num-workers",
                "8",
                "--teacher-version",
                cfg["teacher_version"],
                "--cache-tag",
                refresh_tag,
                "--checkpoint-tag",
                refresh_tag,
            ],
        ),
        _python_command(
            "train_distill.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--baseline",
                "--batch-size",
                "256",
                "--epochs",
                "50",
                "--num-workers",
                "8",
                "--checkpoint-tag",
                refresh_tag,
                "--cache-tag",
                refresh_tag,
            ],
        ),
        _python_command(
            "train_distill.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "256",
                "--epochs",
                "50",
                "--num-workers",
                "8",
                "--teacher-checkpoint",
                teacher_checkpoint,
                "--checkpoint-tag",
                refresh_tag,
                "--cache-tag",
                refresh_tag,
            ],
        ),
        _python_command(
            "train_baseline.py",
            "--model",
            "itransformer",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "256",
                "--epochs",
                "100",
                "--num-workers",
                "8",
            ],
        ),
        _python_command(
            "train_baseline.py",
            "--model",
            "staeformer",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "256",
                "--epochs",
                "100",
                "--num-workers",
                "8",
            ],
        ),
        _python_command(
            "train_baseline.py",
            "--model",
            "dlinear",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--batch-size",
                "256",
                "--epochs",
                "100",
                "--num-workers",
                "8",
            ],
        ),
        _python_command(
            "evaluate_all.py",
            *[
                *_dataset_common_args(dataset, per_node_norm),
                "--teacher-version",
                cfg["teacher_version"],
                "--teacher-checkpoint",
                teacher_checkpoint,
                "--teacher-unfreeze-layers",
                str(cfg["teacher_unfreeze_layers"]),
                "--teacher-pool-mode",
                cfg["teacher_pool_mode"],
                "--teacher-gat-layers",
                str(cfg["teacher_gat_layers"]),
                "--dcrnn-checkpoint",
                dcrnn_checkpoint,
                "--student-baseline-checkpoint",
                student_mlp_baseline,
                "--student-kd-checkpoint",
                student_mlp_kd,
                "--student-attn-baseline-checkpoint",
                student_attn_baseline,
                "--student-attn-kd-checkpoint",
                student_attn_kd,
                "--results-json",
                str(tagged_results),
            ],
        ),
        _shell_join([
            "cp",
            str(tagged_results),
            str(canonical_results),
        ]),
    ]

    return commands


def main():
    parser = argparse.ArgumentParser(description="Run a full corrected-data refresh for a dataset")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_REFRESH_CONFIG))
    parser.add_argument("--print-only", action="store_true", help="Print commands without running them")
    args = parser.parse_args()

    if not args.print_only:
        TAGGED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    commands = build_refresh_commands(args.dataset)
    for command in commands:
        print(command)
        if args.print_only:
            continue
        subprocess.run(command, cwd=BASE_DIR, shell=True, check=True)


if __name__ == "__main__":
    main()
