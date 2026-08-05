#!/usr/bin/env python3
"""Merge Chronos2 cache shards produced by cache_chronos2_forecasts.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Merge Chronos2 cache shard files")
    parser.add_argument("--output", required=True)
    parser.add_argument("shards", nargs="+")
    return parser


def strip_shard_fields(payload):
    return {
        "forecast": payload["forecast"],
        "target": payload["target"],
        "context_features": payload["context_features"],
        "chronos_latency_ms": payload.get("chronos_latency_ms"),
    }


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    by_split = {}
    metadata = None

    for shard_arg in args.shards:
        shard_path = BASE_DIR / shard_arg
        shard = torch.load(shard_path, map_location="cpu", weights_only=True)
        if metadata is None:
            metadata = {
                "dataset": shard["dataset"],
                "model_id": shard["model_id"],
                "input_len": shard["input_len"],
                "output_len": shard["output_len"],
            }
        else:
            for key, expected in metadata.items():
                if shard[key] != expected:
                    raise ValueError(f"{shard_arg}: {key}={shard[key]} != {expected}")

        for split_name, payload in shard["splits"].items():
            by_split.setdefault(split_name, []).append((payload["window_start"], shard_arg, payload))

    merged_splits = {}
    for split_name, items in by_split.items():
        items.sort(key=lambda item: item[0])
        expected_start = 0
        forecasts = []
        targets = []
        features = []
        latency_weighted_sum = 0.0
        latency_weight = 0

        for start, shard_arg, payload in items:
            if start != expected_start:
                raise ValueError(
                    f"{split_name}: shard {shard_arg} starts at {start}, expected {expected_start}"
                )
            count = int(payload["window_count"])
            forecasts.append(payload["forecast"])
            targets.append(payload["target"])
            features.append(payload["context_features"])
            if payload.get("chronos_latency_ms") is not None:
                latency_weighted_sum += float(payload["chronos_latency_ms"]) * count
                latency_weight += count
            expected_start += count

        merged_splits[split_name] = {
            "forecast": torch.cat(forecasts, dim=0).contiguous(),
            "target": torch.cat(targets, dim=0).contiguous(),
            "context_features": torch.cat(features, dim=0).contiguous(),
            "chronos_latency_ms": latency_weighted_sum / latency_weight if latency_weight else None,
        }

    output = {
        **metadata,
        "splits": merged_splits,
    }
    output_path = BASE_DIR / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print(f"Saved merged cache: {output_path}")
    for split_name, payload in merged_splits.items():
        print(
            f"  {split_name}: forecast={tuple(payload['forecast'].shape)} "
            f"target={tuple(payload['target'].shape)} "
            f"context_features={tuple(payload['context_features'].shape)}"
        )


if __name__ == "__main__":
    main()
