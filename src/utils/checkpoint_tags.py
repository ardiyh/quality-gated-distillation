def build_dcrnn_checkpoint_name(dataset, checkpoint_tag=None):
    if checkpoint_tag:
        return f"dcrnn_{dataset}_{checkpoint_tag}.pth"
    return f"dcrnn_{dataset}.pth"


def build_teacher_cache_name(dataset, teacher_type="chronos", teacher_version="v1", cache_tag=None):
    if cache_tag:
        return f"teacher_cache_{dataset}_{cache_tag}.pt"
    if teacher_type == "dcrnn":
        return f"teacher_cache_{dataset}_dcrnn.pt"
    if teacher_version == "v2":
        return f"teacher_cache_{dataset}_v2.pt"
    return f"teacher_cache_{dataset}.pt"


def build_student_mlp_checkpoint_name(dataset, baseline=False, checkpoint_tag=None):
    if baseline:
        prefix = "student_baseline"
    else:
        prefix = "best_student"
    if checkpoint_tag:
        return f"{prefix}_{dataset}_{checkpoint_tag}.pth"
    return f"{prefix}_{dataset}.pth"


def build_student_attention_checkpoint_name(
    dataset,
    baseline=False,
    teacher_type="chronos",
    teacher_version="v1",
    checkpoint_tag=None,
):
    if baseline:
        if checkpoint_tag:
            return f"student_attention_baseline_{dataset}_{checkpoint_tag}.pth"
        return f"student_attention_baseline_{dataset}.pth"

    tag = f"{teacher_type}_{teacher_version}" if teacher_type != "chronos" else teacher_version
    if checkpoint_tag:
        return f"best_student_attention_{dataset}_{checkpoint_tag}_{tag}.pth"
    return f"best_student_attention_{dataset}_{tag}.pth"
