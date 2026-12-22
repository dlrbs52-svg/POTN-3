# POTN-3: A Benchmark and Audit of Structure-Aware Models for HLA-A*02:01 Neoantigen Pairing

POTN-3 is a paired benchmark and audit resource for HLA-A*02:01-restricted neoantigen prioritization. It frames the task as discriminating a mutant peptide from its own wild-type counterpart (mut vs wt), provides 900 pairs (1,800 peptides), and evaluates whether structure-aware models add value beyond simple baselines.

**This repository reports a negative / benchmark result, not a state-of-the-art predictor.** Under a common protocol, structure-aware models can rank the mutant peptide above its wild-type counterpart (73–81% pair accuracy, depending on protocol), but that ability is reproduced by zero-parameter rules and linear baselines, and collapses below a trivial rule when tested on unseen substitution types. See [Key Findings](#key-findings) and the accompanying manuscript.

## Overview

This repository provides the paired dataset, analysis scripts, and benchmark definitions supporting the POTN-3 study. It includes resources for data loading, structure feature extraction, model definition, training, and evaluation under four protocols (10-fold OOF, 8:1:1 holdout, LOPO, LOSO), together with scripts for reproducing the baseline comparisons.

**Pre-trained model weights are not redistributed here** (see [Weights](#weights)).

## Features

- Paired benchmark of **900 mut/wt pairs (1,800 peptides)** for a single allele, HLA-A*02:01.
- **1,800 modelled pHLA-I complexes** (NeoPred Docker + OpenMM relaxation; computational, not experimental structures); structures are not redistributed due to size.
- Analysis scripts for feature extraction, model definition, training, pairing evaluation, and fair baseline comparison.
- Four evaluation protocols: 10-fold OOF, 8:1:1 holdout, leave-one-position-out (LOPO), leave-one-substitution-type-out (LOSO).
- A suite of trivial / linear baselines for auditing whether structural models add signal.

## Usage

1. **Load data** — Pair table in `dataset/input_filtered.csv`; split definitions in `dataset/strict90_*.csv`.
2. **Extract features** — Use `notebook/struct_v3_features.py` and `notebook/atom_gnn.py` to build structural features from pHLA-I complexes.
3. **Train / evaluate** — Use `notebook/train_model_v3.py` and `notebook/pair_based_eval.py` with the provided splits.
4. **Audit** — Use `notebook/fair_compare.py` and `notebook/rigorous_pair_eval.py` to reproduce the baseline and LOSO comparisons.

Paths in the scripts are resolved through `notebook/config.py`; set the `POTN3_DATA_ROOT` environment variable to point at your local data root. See `notebook/README.md` for details.

## Directory Structure

- **`dataset/`** — Pair table, sample inventory, source distribution, strict-90 split definitions, benchmark configuration, and audit report.
- **`notebook/`** — Python scripts for feature extraction, model definition, training, pairing evaluation, and audit.
- **`model/`** — Weight files are **not** included; only a README describing the variants is present.

## Models

Two GNN variants are defined in `notebook/`, each trainable with three random seeds (42, 123, 777):

- **`gnn_v3c100/`** — Main structure-aware model: atomic graph (103-dim node features, 5-dim edges) plus surface point set.
- **`gnn_v1sub/`** — Earlier variant retained as a comparison point.

Reported pair accuracy from the study (define Δ = score(mut) − score(wt), call positive if Δ > 0):

| Protocol | Model | Pair accuracy | Source |
|---|---|---:|---|
| 10-fold OOF, 900 pairs | GNN v3, 3-seed ensemble | 81.44% | `PROJECT_SUMMARY.md` §6.1 |
| 8:1:1 holdout, 90 test pairs | GNN v3 + surface | 74.44% ± 1.81% | `PROJECT_SUMMARY.md` §6.2 |
| LOSO, 860 single-substitution pairs | GNN v3 | 63.6% | `PROJECT_SUMMARY.md` §6.4 |

These numbers are **not** immunogenicity predictions. The label is "mutant vs wild-type identity," which is distinct from T-cell immunogenicity.

## Weights

Pre-trained weights are **not redistributed** in this repository. The model definitions and training scripts are provided, so weights can in principle be regenerated given the required external data. If you need the exact trained weights used in the study for verification, contact the authors; access may be granted to reviewers and researchers under a data-use agreement.

## Datasets

- **`input_filtered.csv`** — 900 pairs (901 rows including header); columns `ID`, `Allele` (all A0201), `WT`, `Mut`. Peptides 8–13 aa; 860 pairs differ by a single residue, 40 by multiple residues.
- **`sample_inventory_v2.csv`** — Sample inventory for the unified benchmark (V2).
- **`source_distribution_v2.csv`** — Source distribution of the benchmark samples.
- **`strict90_train_ids.csv` / `_val_ids.csv` / `_test_ids.csv`** — Strict-90 split definitions (cluster/source-aware).
- **`benchmark_v2_config.json`** — Benchmark configuration.
- **`BENCHMARK_V2_REPORT.md`** — Benchmark construction and audit report.

**Data provenance and limits.** Positive labels are curated experimentally validated epitopes aggregated from public databases; per-entry PMIDs are missing for all 900 positives. The study has no in-house wet-lab data. All structures are computationally modelled, not experimental. The 518 external negative set used in an internal analysis is excluded from this release.

## Key Findings

1. The discriminative signal comes mainly from residue identity / substitution type, not from structure. Six of nine trivial baselines match or beat the structure-aware branch; structure branches remain able to infer mutant residue identity even when sequence columns are zeroed.
2. Performance depends on having seen a substitution type before. Under leave-one-substitution-type-out (LOSO), trained models fall to 0.61–0.68, while a zero-parameter hydropathy rule stays at 0.697.
3. Physical energy functions do not resolve this: FoldX and Rosetta ΔΔG each reach ~60.3% pair accuracy and disagree with each other (ρ = 0.42).
4. Δ-based discrimination is not immunogenicity. In an internal analysis (excluded from this release), 518 experimentally negative mutant peptides showed a Δ>0 rate of 75.48% vs 75.56% for positives (AUROC ≈ 0.53 for immunogenicity).

## How to Use It

### Requirements

- Python 3.10 (see the manuscript for package versions used in the study).
- For structure generation: Docker Desktop and the NeoPred image `panda1103/neoapred:1.0.0`.

### Reproducing the evaluation

1. Place the pHLA-I structures in the expected directory (the paired set used in the study is not redistributed here due to size).
2. Run `notebook/struct_v3_features.py` and `notebook/atom_gnn.py` to extract structural features.
3. Run `notebook/train_model_v3.py` to train, or obtain the trained weights on request to evaluate directly.
4. Run `notebook/pair_based_eval.py` for pairing accuracy, `notebook/fair_compare.py` for baseline comparison, and `notebook/rigorous_pair_eval.py` for LOSO.

Pair accuracy is defined as the fraction of pairs for which score(mut) > score(wt). See the manuscript for full metric definitions, protocols, and confidence intervals.

## Citation

If you use this resource, please cite the POTN-3 manuscript (in preparation), the original POTN paper, and the related POTN-2 resource:

- Meng, Q. et al. POTN: A Human Leukocyte Antigen-A2 Immunogenic Peptides Screening Model and Its Applications in Tumor Antigens Prediction. *Front. Immunol.* 11, 02193 (2020).
- POTN-2: HLA-A*02:01 immunogenic peptide screening model (pre-trained RF / CNN / SVM models and feature sets). GitHub: https://github.com/dlrbs52-svg/POTN-2

## Limitations

- No in-house experimental validation; labels are public-database curated.
- Single HLA allele (A*02:01).
- Structures are computationally modelled and not reproducible at atom-level precision (relaxation is threshold-based).
- 900 positives lack per-entry PMIDs; evidence for mut/wt pairing is complete for only 78 pairs (8.7%).
- Analysis scripts require external data (PDB structures, ESM-2 caches, `_build/` helpers) that are not redistributed here; see `notebook/README.md`.
- Pre-trained weights are not redistributed; see [Weights](#weights).

## Contact

Open an issue on GitHub for questions, bug reports, or weight-access requests.
