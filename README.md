# Quality-Gated Distillation — experiment and analysis code

Code, configuration files, and the evidence ledger behind:

> **Quality-Gated Distillation for Efficient Spatio-Temporal Forecasting: When (and When Not) to Trust a Foundation Teacher**
> Ardi Yusri Hilmi, Edi Winarko, Moh Edi Wibowo, Andi Dharmawan
> Department of Computer Science and Electronics, Universitas Gadjah Mada

Regenerating the analysis artifacts reproduces the paper's Table 2 on all nine
datasets, and the headline correlation at r = 0.991.

---

## What this repository is for

The paper argues that a foundation teacher should supervise a compact student only
after passing an empirical reliability gate, and that silent cache and configuration
errors are a first-order source of misleading distillation results. Three of the
paper's own numbers had to be withdrawn and recomputed because of exactly such
errors.

That argument only holds up if the numbers can be traced. So this repository is
organised around one question: **for any table or figure in the paper, which script
produced it and from what input?** The map below answers that for every artifact.

---

## From paper artifact to script

Verified against `analysis/scripts/` in the manuscript repository.

| Paper artifact | Produced by | Output file |
|---|---|---|
| Fig. 1 — quality-gate pipeline | `build_mlj_artifacts.py::plot_pipeline` | `fig1_quality_gate_pipeline.pdf` |
| Fig. 3 — α/β ablation heatmaps | `build_mlj_artifacts.py::plot_ablation_heatmaps` | `fig3_ablation_heatmaps.pdf` |
| Fig. 4 — teacher advantage vs KD gain | `build_mlj_artifacts.py::plot_gate_scatter` | `fig4_teacher_advantage_vs_kd_gain.pdf` |
| Fig. 5 — accuracy/latency trade-off | `build_mlj_artifacts.py::plot_pareto` | `fig5_accuracy_latency_pareto.pdf` |
| Gate evidence (feeds Table 2, Fig. 4) | `build_mlj_artifacts.py::build_gate_evidence` | `results/gate_evidence.csv` |
| Tables 6–7 — α/β grids | `build_mlj_artifacts.py::build_ablation_long` | `results/ablation_grid_long.csv` |
| Table 8 — gate-threshold sweep | `gate_threshold_sweep.py` | `results/gate_threshold_sweep.csv` |
| Table 5 — per-dataset significance | `statistical_tests.py` | `results/statistical_tests.csv`, `statistical_tests_summary.txt` |
| Leave-one-out correlation robustness | `loo_correlation_robustness.py` | `results/loo_correlation_robustness.csv` |
| Table 9 — cross-family diagnostics | `evaluate_moirai.py`, `evaluate_timesfm.py` | `results/moirai_*.json`, `results/timesfm_*.json` |
| Chronos-2 teacher candidates | `build_mlj_artifacts.py::build_chronos2_candidates` | `results/chronos2_teacher_candidates.csv` |

Fig. 2 is drawn in the manuscript source, not generated here.

### Dependency order

`gate_threshold_sweep.py` and `loo_correlation_robustness.py` both read
`results/gate_evidence.csv`, so `build_mlj_artifacts.py` must run first.

---

## Two things a reader should know before trusting an output

**1. The raw experimental results are inherited, not computed here.** The analysis
layer derives the paper's tables and figures from four files produced by the
ST-Chronos training runs: `multiseed_summary.json` (Table 2, Fig. 4, and from
those Table 8 and the leave-one-out check), `ab_sensitivity.json` (Tables 6–7,
Fig. 3), `summary_chronos2_all_c168.json` (Table 9), and
`combined_algorithm_benchmark_with_chronos2.csv` (Fig. 5). They live under
`analysis/results/upstream/`. Anything in this repository can be recomputed from
them; they themselves come from the training code in `src/`. The ST-Chronos tree
they were taken from is tagged `paper3-qgd-source` (commit `2302e8b`), so the
upstream revision is named rather than implied — with the one documented
exception that ACN-EV was reconciled forward from the revision artifacts.

**2. A shipped artifact can be stale, and one was.** `build_gate_evidence()` reads teacher nMAE from a hardcoded table, and its ACN-EV entry sat one correction behind the paper for a while: it held the value from a teacher trained on a pre-fix adjacency graph. Recomputing the headline correlation from it gave r = 0.987 against the published 0.991. It is fixed, and the revision artifacts it was reconciled against are vendored under `analysis/results/upstream/revision_artifacts/` so the correction can be checked rather than taken on trust. `docs/RELEASE_BLOCKERS.md` has the full account. The remaining eight entries of that table are still a snapshot: verify before trusting, which is the whole point.

---

## Layout

```
configs/          experiment configuration
src/models/       teacher, students, and task-trained baselines
src/utils/        dataset loading, metrics, checkpoint bookkeeping
src/scripts/      dataset download, training, evaluation
analysis/scripts/ gate, statistics, and figure generation
analysis/results/ the small CSV/JSON artifacts each number traces to
tests/            unit tests
docs/             copy manifest and provenance notes
```

## Not included

Raw datasets (~2.3 GB) and trained checkpoints (~539 MB) are not distributed here.
`src/scripts/download_*.py` fetches the datasets; training scripts regenerate the
checkpoints. Each dataset's source is cited in the paper's Data Availability
Statement.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Citation

Add once the paper has a DOI.

## Contact

Ardi Yusri Hilmi — ardi.y.h@mail.ugm.ac.id
Edi Winarko (corresponding author) — ewinarko@ugm.ac.id
