import os


def build_teacher_checkpoint_name(
    dataset,
    unfreeze_layers,
    pool_mode,
    gat_layers,
    random_init_encoder=False,
    checkpoint_tag=None,
):
    if checkpoint_tag:
        name = f"teacher_{dataset}_{checkpoint_tag}.pth"
    elif unfreeze_layers > 0 or pool_mode == "attention" or gat_layers > 1:
        name = f"teacher_{dataset}_v2.pth"
    else:
        name = f"teacher_{dataset}_tuned.pth"

    if random_init_encoder:
        name = name.replace(".pth", "_randinit.pth")

    return name


def resolve_teacher_checkpoint(models_dir, dataset, teacher_checkpoint=None, version="v1"):
    if teacher_checkpoint:
        path = os.path.join(models_dir, teacher_checkpoint)
        if os.path.exists(path):
            return teacher_checkpoint
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_checkpoint}")

    if version == "v2":
        candidate = f"teacher_{dataset}_v2.pth"
        if os.path.exists(os.path.join(models_dir, candidate)):
            return candidate

    candidate = f"teacher_{dataset}_tuned.pth"
    if os.path.exists(os.path.join(models_dir, candidate)):
        return candidate

    legacy = "teacher_checkpoint_tuned.pth"
    if os.path.exists(os.path.join(models_dir, legacy)):
        return legacy

    raise FileNotFoundError(f"No teacher checkpoint found for dataset '{dataset}'")


def build_teacher_model_kwargs(
    version="v1",
    teacher_unfreeze_layers=None,
    teacher_pool_mode=None,
    teacher_gat_layers=None,
):
    if version == "v2":
        kwargs = {
            "unfreeze_layers": 2,
            "pool_mode": "attention",
            "gat_layers": 2,
        }
    else:
        kwargs = {
            "unfreeze_layers": 0,
            "pool_mode": "mean",
            "gat_layers": 1,
        }

    if teacher_unfreeze_layers is not None:
        kwargs["unfreeze_layers"] = teacher_unfreeze_layers
    if teacher_pool_mode is not None:
        kwargs["pool_mode"] = teacher_pool_mode
    if teacher_gat_layers is not None:
        kwargs["gat_layers"] = teacher_gat_layers

    return kwargs
