"""Rebuild analysis/results/*.csv from the canonical revision artifacts.

Why this exists
---------------
The CSVs under analysis/results/ were generated in July 2026 and were then
superseded twice: once by the matched-config 5-seed rerun of seven datasets
(rev1_batchG.json) and once by the adjacency-graph fix that forced ACN-EV and
OPSD-Wind teachers to be retrained (rev1_batchA_graphfix.json). The manuscripts
were updated; the CSVs were not. Eight of nine rows in the old
statistical_tests.csv disagree with the published effect table, two of them in
sign, which would be fatal if a reviewer asked for the evidence ledger.

Canonical assembly, matching what correlation_final in the graphfix artifact
specifies:
  - seven datasets  -> rev1_batchG.json  (matched-config 5-seed KD vs task-only)
  - acn-ev, opsd-wind -> rev1_batchA_graphfix.json (post teacher retrain)
  - gate statistics -> rev1_batchA_corrected.json, both splits, single-sourced
                       checkpoint set, with the two retrained teachers overridden

Run:  python3 analysis/scripts/rebuild_ledger.py
Old files are moved to analysis/results/superseded_2026-07/ rather than deleted.
"""
from __future__ import annotations

import csv
import json
import pathlib
import shutil

from statistics import stdev

from scipy.stats import pearsonr, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "analysis" / "results"
ART = RES / "upstream" / "revision_artifacts"
OLD = RES / "superseded_2026-07"

DATASETS = ["sdwpf", "opsd-wind", "acn-ev", "ecl", "solar-al",
            "metr-la", "pems-bay", "pems03", "pems04"]
DOMAIN = {d: ("traffic" if d.startswith(("metr", "pems")) else "energy")
          for d in DATASETS}

C = json.loads((ART / "rev1_batchA_corrected.json").read_text())
G = json.loads((ART / "rev1_batchA_graphfix.json").read_text())
B = json.loads((ART / "rev1_batchG.json").read_text())

per = C["gate_split_recomputation"]["per_dataset"]
gd = G["gate_decisions"]
seven = B["kd_matched_seven_results"]["per_dataset"]
kd_fix = G["kd_recomputed"]


def canonical(ds: str) -> dict:
    """Gate statistics on both splits, with retrained teachers taking priority."""
    p = per[ds]
    if ds in gd:
        tv, tt = gd[ds]["teacher_val"], gd[ds]["teacher_test"]
        sv, st = gd[ds]["s_task_val_mean"], gd[ds]["s_task_test_mean"]
    else:
        tv, tt = p["teacher_val"], p["teacher_test"]
        sv, st = p["s_task_val_mean"], p["s_task_test_mean"]
    return {
        "teacher_val": tv, "teacher_test": tt,
        "s_task_val": sv, "s_task_test": st,
        "sn_val": p["seasonal_naive_val"], "sn_test": p["seasonal_naive_test"],
        "source": "rev1_batchA_graphfix" if ds in gd else "rev1_batchA_corrected",
    }


def effect(ds: str) -> dict:
    """5-seed KD effect in percentage points; positive means KD degraded."""
    if ds in seven:
        v = seven[ds]
        return {"effect_pp": v["effect_pp"], "cohens_d": v["cohens_d"],
                "ci_lo": v["ci95_pp"][0], "ci_hi": v["ci95_pp"][1],
                "task_mean": v["task_only_matched_config_mean"],
                "kd_mean": v["kd_at_mean"], "kd_std": v["kd_at_std"],
                "source": "rev1_batchG"}
    v = kd_fix[ds]["n5_seeds_0to4"]
    kd = kd_fix[ds][[k for k in kd_fix[ds] if k.startswith("kd_at_nmae")][0]][:5]
    tk = kd_fix[ds][[k for k in kd_fix[ds] if k.startswith("task_only_nmae")][0]][:5]
    return {"effect_pp": v["effect_pp"], "cohens_d": v["cohens_d"],
            "ci_lo": v["ci95_pp"][0], "ci_hi": v["ci95_pp"][1],
            "task_mean": sum(tk) / len(tk), "kd_mean": sum(kd) / len(kd),
            "kd_std": stdev(kd), "source": "rev1_batchA_graphfix"}


def write(name: str, header: list[str], rows: list[list]) -> None:
    with (RES / name).open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {name} ({len(rows)} rows)")


def main() -> None:
    OLD.mkdir(exist_ok=True)
    for stale in ("statistical_tests.csv", "gate_evidence.csv",
                  "loo_correlation_robustness.csv", "gate_threshold_sweep.csv",
                  "ablation_grid_long.csv"):
        src = RES / stale
        if src.exists():
            shutil.move(str(src), str(OLD / stale))
            print(f"  archived {stale} -> superseded_2026-07/")

    gate = {d: canonical(d) for d in DATASETS}
    eff = {d: effect(d) for d in DATASETS}

    # 1. gate evidence, both splits, explicitly labelled
    rows = []
    for d in DATASETS:
        g = gate[d]
        for split in ("val", "test"):
            d1 = g[f"sn_{split}"] - g[f"teacher_{split}"]
            d2 = g[f"s_task_{split}"] - g[f"teacher_{split}"]
            rows.append([d, DOMAIN[d], split, g[f"sn_{split}"],
                         g[f"teacher_{split}"], g[f"s_task_{split}"],
                         d1, d2, "pass" if (d1 > 0 and d2 > 0) else "fail",
                         g["source"]])
    write("gate_evidence.csv",
          ["dataset", "domain", "split", "seasonal_naive_nmae", "teacher_nmae",
           "student_task_nmae", "delta_1", "delta_2", "gate", "source"], rows)

    # 2. KD effects
    rows = [[d, DOMAIN[d], 5, eff[d]["task_mean"], eff[d]["kd_mean"],
             eff[d]["effect_pp"], eff[d]["cohens_d"], eff[d]["ci_lo"],
             eff[d]["ci_hi"],
             "harmful" if eff[d]["effect_pp"] > 1 else "neutral",
             eff[d]["source"]] for d in DATASETS]
    write("statistical_tests.csv",
          ["dataset", "domain", "n_seeds", "task_mean", "kd_mean", "effect_pp",
           "cohens_d", "bootstrap_ci_lo_pp", "bootstrap_ci_hi_pp",
           "reading", "source"], rows)

    # 3. correlation robustness, both splits
    g_gain = [-eff[d]["effect_pp"] for d in DATASETS]
    rows = []
    for split in ("val", "test"):
        x = [(gate[d][f"s_task_{split}"] - gate[d][f"teacher_{split}"]) * 100
             for d in DATASETS]
        for excl in [()] + [(d,) for d in DATASETS] + [("acn-ev", "solar-al")]:
            keep = [i for i, d in enumerate(DATASETS) if d not in excl]
            xs = [x[i] for i in keep]
            ys = [g_gain[i] for i in keep]
            pr, pp = pearsonr(xs, ys)
            sr, sp = spearmanr(xs, ys)
            rows.append([split, "+".join(excl) or "(none)", len(keep),
                         round(pr, 4), f"{pp:.4g}", round(sr, 4), f"{sp:.4g}"])
    write("loo_correlation_robustness.csv",
          ["split", "excluded", "n", "pearson_r", "pearson_p",
           "spearman_rho", "spearman_p"], rows)

    # 4. tau sweep, replacing the ratio-based sweep whose provenance the
    #    July session could not locate anywhere in either repo
    not_helped = {d for d in DATASETS if eff[d]["effect_pp"] > 0}
    rows = []
    for tau in (0.0, 0.5, 1.0, 1.5, 2.0):
        blocked = set()
        for d in DATASETS:
            g = gate[d]
            d1 = (g["sn_val"] - g["teacher_val"]) * 100
            d2 = (g["s_task_val"] - g["teacher_val"]) * 100
            if not (d1 > tau and d2 > tau):
                blocked.add(d)
        tp = len(blocked & not_helped)
        fp = len(blocked - not_helped)
        fn = len(not_helped - blocked)
        rows.append([tau, len(blocked), tp + (9 - tp - fp - fn),
                     round((tp + 9 - tp - fp - fn) / 9, 3), fp, fn,
                     " ".join(sorted(blocked))])
    write("tau_sweep.csv",
          ["tau_pp", "n_blocked", "n_correct", "accuracy", "false_positive",
           "false_negative", "blocked_datasets"], rows)

    # 5. alpha/beta grid, all four datasets the manuscript reports
    rows = []
    grid = json.loads((ART / "rev1_batchC.json").read_text())["ab_grid"]
    for ds, cells in grid.items():
        for key, cell in cells.items():
            a, b = key.split("_")
            rows.append([ds, a, b, cell["mean"], cell["std"],
                         len(cell.get("seeds", []))])
    write("ablation_grid_long.csv",
          ["dataset", "alpha", "beta", "nmae_mean", "nmae_std", "n_seeds"], rows)

    # 6. student outcomes: the three columns of the paper's student table, with
    #    both architectures on the matched configuration
    parity = json.loads((ART / "rev1_batchA.json").read_text())
    parity = parity["student_parity"]["per_dataset"]
    # rev1_batchA stores the two task-only spreads as population standard
    # deviations, while every KD spread and every Cohen's d in this ledger uses
    # the sample estimator. Convert, so one convention holds across the file and
    # matches the manuscript; all these arms are n = 5.
    ddof_fix = (5 / 4) ** 0.5
    rows = []
    for d in DATASETS:
        p = parity[d]
        rows.append([d, DOMAIN[d], gate[d]["source"],
                     p["mlp_matched"]["mean"], p["mlp_matched"]["std"] * ddof_fix,
                     p["attn_matched"]["mean"], p["attn_matched"]["std"] * ddof_fix,
                     eff[d]["kd_mean"], eff[d]["kd_std"], eff[d]["effect_pp"]])
    write("student_outcomes.csv",
          ["dataset", "domain", "source", "mlp_task_mean", "mlp_task_std",
           "attn_task_mean", "attn_task_std", "attn_kd_mean", "attn_kd_std",
           "effect_pp"], rows)

    # 7. cross-family screening. Long format with an explicit source per cell,
    #    because the coverage is uneven: TimesFM was never run on traffic, and
    #    the Chronos-2 energy column of the paper is the one set of numbers this
    #    repository cannot reproduce - see the note written below.
    traffic = json.loads((ART / "rev1_batchC.json").read_text())["zero_shot_traffic"]
    rows = []
    for d in DATASETS:
        rows.append([d, DOMAIN[d], "task-only student (Student-Attn)",
                     parity[d]["attn_matched"]["mean"], "rev1_batchA"])
        rows.append([d, DOMAIN[d], "Chronos-GAT teacher",
                     gate[d]["teacher_test"], gate[d]["source"]])
        for model, key in (("Moirai-1.0-R-base", "moirai"),
                           ("TimesFM-2.5-200M", "timesfm")):
            path = RES / f"{key}_{d}.json"
            if path.exists():
                rows.append([d, DOMAIN[d], model,
                             json.loads(path.read_text())["nmae"], path.name])
            elif d in traffic:
                val = traffic[d].get(model)
                rows.append([d, DOMAIN[d], model,
                             "" if val is None else val,
                             "rev1_batchC" if val is not None
                             else "not run: projected ~7 GPU-h per dataset"])
        c2 = traffic.get(d, {}).get("Chronos-2-c12")
        rows.append([d, DOMAIN[d], "Chronos-2 (c12)",
                     "" if c2 is None else c2,
                     "rev1_batchC" if c2 is not None else "NOT VENDORED"])
    write("cross_family.csv",
          ["dataset", "domain", "model", "nmae", "source"], rows)

    # 8. task-trained baselines behind the accuracy-gap table
    base = json.loads((ART / "rev1_batchB.json").read_text())["baselines"]
    rows = []
    for d in DATASETS:
        for model, v in base.get(d, {}).items():
            rows.append([d, DOMAIN[d], model, v["mean"], v["std"],
                         len(v.get("seeds", [])), "rev1_batchB"])
    write("baselines.csv",
          ["dataset", "domain", "model", "nmae_mean", "nmae_std", "n_seeds",
           "source"], rows)

    print("\nledger rebuilt from canonical artifacts")
    print("known gap: the Chronos-2 energy column of the cross-family table is\n"
          "not reproducible here. The vendored benchmark under upstream/tsfm/\n"
          "holds the c168 run, and the paper reports c12; the c12 energy shards\n"
          "were never exported from the training host. cross_family.csv marks\n"
          "those cells NOT VENDORED rather than filling them in.")


if __name__ == "__main__":
    main()
