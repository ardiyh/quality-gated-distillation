"""
Inference-latency benchmark for QGD, re-measured with a correct protocol.

Differences from evaluate_all.py:evaluate_model, which the manuscript currently
reports and explicitly flags as indicative only:
  - explicit warm-up (the old code timed the first batch, including lazy init)
  - torch.cuda.synchronize() on both sides of the timed region, so asynchronous
    kernel launches are resolved before the timer stops
  - many timed repetitions, mean +/- std reported

Latency depends on architecture, hardware and batch size, not on trained
weights, so freshly constructed modules give the same timings as restored
checkpoints. Real adjacency is loaded so GCN/GAT edge counts are realistic.
"""
import os
import sys
import json
import time
import pickle

import numpy as np
import torch

REPO = os.path.expanduser("~/Disertasi/paper3_QGD/QGD-code")
sys.path.insert(0, os.path.join(REPO, "src"))
DATA_ROOT = os.path.expanduser("~/Disertasi/paper2_STC/STC-code/data")

import chronos                                    # noqa: E402

# teacher.py calls ChronosPipeline.from_pretrained(dtype=...), which only became
# valid in transformers 5.x. This env pins transformers 4.44.2 (5.x is broken
# against torch 2.3.1), where the kwarg is torch_dtype. Shim it here rather than
# editing the repo, so the benchmark runs against unmodified model code.
_ORIG_FROM_PRETRAINED = chronos.ChronosPipeline.from_pretrained.__func__


def _from_pretrained_compat(cls, *args, **kwargs):
    if "dtype" in kwargs and "torch_dtype" not in kwargs:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
    return _ORIG_FROM_PRETRAINED(cls, *args, **kwargs)


chronos.ChronosPipeline.from_pretrained = classmethod(_from_pretrained_compat)

from utils.data_loader import DATASETS            # noqa: E402
from models.student import LightweightST          # noqa: E402
from models.student_attention import AttentionST  # noqa: E402
from models.teacher import STChronosTeacher       # noqa: E402

# The T5 encoder is loaded in bfloat16 while the GAT adapter and head are built
# in float32, so the encoder output has to be cast at the junction. Done here as
# a wrapper so the benchmark exercises unmodified model code; the cast is a
# [B*N, D] copy and is negligible next to a T5 encoder pass.
_ORIG_ENCODE = STChronosTeacher._encode_temporal


def _encode_temporal_cast(self, batch_series):
    embeddings = _ORIG_ENCODE(self, batch_series)
    return embeddings.to(next(self.head.parameters()).dtype)


STChronosTeacher._encode_temporal = _encode_temporal_cast

BATCH, L, H = 16, 12, 12
WARMUP, TIMED = 20, 100
DEV = "cuda"


def load_graph(name):
    info = DATASETS[name]
    path = os.path.join(DATA_ROOT, info["data_subdir"], info["adj_file"])
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as fh:
        obj = pickle.load(fh, encoding="latin1")
    adj = obj[2] if isinstance(obj, (list, tuple)) and len(obj) == 3 else obj
    adj = torch.tensor(np.asarray(adj), dtype=torch.float32)
    edge_index = adj.nonzero().t().contiguous()
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    return edge_index, adj.shape[0]


def bench(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(TIMED):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.std(times))


def main():
    torch.backends.cudnn.benchmark = True
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "batch_size": BATCH,
        "context": L,
        "horizon": H,
        "warmup_batches": WARMUP,
        "timed_batches": TIMED,
        "protocol": "warm-up then torch.cuda.synchronize() around each timed forward pass",
        "transformers": __import__("transformers").__version__,
        "shim": "ChronosPipeline.from_pretrained dtype->torch_dtype for transformers 4.44.2",
        "rows": [],
    }

    for name in ["opsd-wind", "sdwpf", "solar-al", "metr-la", "ecl", "pems-bay"]:
        edge_index, num_nodes = load_graph(name)
        if edge_index is None:
            print(f"[skip] {name}: adjacency not on this machine", flush=True)
            continue
        edge_index = edge_index.to(DEV)
        x = torch.randn(BATCH, num_nodes, L, device=DEV)
        row = {
            "dataset": name,
            "num_nodes": int(num_nodes),
            "edges": int(edge_index.shape[1]),
        }
        print(f"[{name}] N={num_nodes} E={edge_index.shape[1]}", flush=True)

        for tag, ctor in [
            ("student_mlp", lambda: LightweightST(num_nodes, L, H)),
            ("student_attn", lambda: AttentionST(num_nodes, L, H)),
        ]:
            model = ctor().to(DEV).eval()
            row[f"{tag}_params"] = sum(p.numel() for p in model.parameters()
                                       if p.requires_grad)
            with torch.no_grad():
                mean, std = bench(lambda: model(x, edge_index))
            row[f"{tag}_ms"] = round(mean, 4)
            row[f"{tag}_ms_std"] = round(std, 4)
            print(f"   {tag}: {mean:.3f} +/- {std:.3f} ms", flush=True)
            del model
            torch.cuda.empty_cache()

        try:
            teacher = STChronosTeacher(num_nodes=num_nodes,
                                       prediction_length=H,
                                       context_length=L).to(DEV).eval()
            row["teacher_params_trainable"] = sum(
                p.numel() for p in teacher.parameters() if p.requires_grad)
            with torch.no_grad():
                mean, std = bench(lambda: teacher(x, edge_index))
            row["teacher_ms"] = round(mean, 4)
            row["teacher_ms_std"] = round(std, 4)
            print(f"   teacher: {mean:.3f} +/- {std:.3f} ms", flush=True)
            del teacher
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            row["teacher_ms"] = None
            row["teacher_error"] = str(exc)[:300]
            print(f"   teacher FAILED: {str(exc)[:160]}", flush=True)
            torch.cuda.empty_cache()

        out["rows"].append(row)

    dest = os.path.expanduser("~/qgd_latency_rtx3070.json")
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=2)
    print("WROTE " + dest, flush=True)
    print("BENCH_DONE_MARKER", flush=True)


if __name__ == "__main__":
    main()
