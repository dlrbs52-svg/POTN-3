# POTN-3: A Structure-Aware Predictor of HLA-A*02:01-Restricted Neoantigens

POTN-3 is a three-dimensional, structure-aware predictor for discriminating a mutant peptide (MUT) from its own wild-type counterpart (WT) in HLA-A*02:01-restricted pHLA-I complexes. It encodes each peptide as an atomic graph (103-dimensional node features) together with a molecular surface point set, and scores a pair by the MUT–WT paired score difference ΔS = S_MUT − S_WT. The sign of ΔS determines the pair call (ΔS > 0 favours MUT), without a fixed score threshold.

On 90 independent test pairs, POTN-3 achieved a pairing accuracy of 83.3% and a peptide-level AUC of 0.8863, the highest among the seven models evaluated (four conventional learners and three graph neural networks). Under the same test set and pairing criterion, NetMHCpan, DeepAntigen and POTN-2 reached 60.0%, 64.4% and 64.4%, respectively. POTN-3 provides a structure-based route to prioritising HLA-A*02:01-restricted neoantigen candidates. Its scores mainly reflect relative MUT–WT discrimination and do not directly indicate immunogenicity; further validation across substitution types, HLA alleles and cellular assays is required.

## Overview

This repository provides the paired dataset, analysis scripts and benchmark definitions supporting POTN-3. It includes resources for data loading, structure feature extraction, model definition, training and evaluation under the main 8:1:1 split (720/90/90 pairs, random seed 42), together with scripts for supplementary split evaluations and baseline comparisons.

The source code, paired dataset and benchmark definitions are available here to facilitate local deployment and reproduction. Pre-trained model weights are not redistributed in this repository and are available from the corresponding author on reasonable request.

## Features

- Paired dataset of **900 strictly matched MUT–WT pairs (1,800 peptides)** restricted to HLA-A*02:01, with 2,792 experimental records from 142 publications; 721 mutants had direct T-cell recognition evidence and 179 had MHC-binding or mass-spectrometry elution evidence.
- **1,800 modelled pHLA-I complexes** generated with PepConf from the NeoaPred framework (computational, not experimental structures); structures are archived by four pocket scopes and are not redistributed here due to size.
- Four pocket scopes: 4.5, 6.0 and 10.0 Å (whole residues retained) and the complete complex; median numbers of HLA residues were 29, 43, 106 and 180, respectively.
- Three structural representations: hand-crafted descriptors (F1, 692 dimensions; F2, 577; F3, 566), molecular surface point sets and peptide atom graphs (15-, 48- and 103-dimensional node features; 5.0 Å edge threshold).
- Analysis scripts for feature extraction, model definition, training, pairing evaluation and comparison with existing tools.

## Usage

1. **Load data** — Pair table in `dataset/input_filtered.csv`; split definitions in `dataset/strict90_train_ids.csv`, `dataset/strict90_val_ids.csv` and `dataset/strict90_test_ids.csv`.
2. **Extract features** — Use `notebook/struct_v3_features.py`, `notebook/extract_features_v3.py`, `notebook/struct_v3.py` and `notebook/build_edge_graphs.py` to build structural features from pHLA-I complexes.
3. **Train / evaluate** — Use `notebook/gnn_model.py`, `notebook/atom_gnn.py`, `notebook/train_model_v3.py` and `notebook/pair_based_eval.py` with the provided splits and the ΔS > 0 pairing criterion.
4. **Compare and audit** — Use `notebook/fair_compare.py` and `notebook/rigorous_pair_eval.py` for baseline comparisons and supplementary split evaluations.

Paths in the scripts are resolved through `notebook/config.py`; set the `POTN3_DATA_ROOT` environment variable to point at your local data root. See `notebook/README.md` for details. The 1,800 modelled pHLA-I complexes can be regenerated with the NeoaPred Docker pipeline (image `panda1103/neoapred:1.0.0`), or obtained from the authors by request.

## Directory Structure

- **`dataset/`** — Pair table, sample inventory, source distribution, strict-90 split definitions, benchmark configuration and report.
- **`notebook/`** — Python scripts for feature extraction, model definition, training, pairing evaluation and baseline comparison.
- **`model/`** — Model variant descriptions; pre-trained weight files are **not** included.

## Models

Three nested GNN variants are defined in `notebook/`, each taking peptide atom graphs and molecular surface point sets as inputs:

- **GNN-V3 (POTN-3, `gnn_v3c100` configuration)** — Main structure-aware model: atomic graph with 103-dimensional node features and 5-dimensional edge features, plus 32 surface points with 10 features each.
- **GNN-V2** — 48-dimensional node features, 32 surface points with 10 features each.
- **GNN-V1 (`gnn_v1sub` configuration)** — Earlier variant with 15-dimensional node features and 16 surface points with 8 features each.

The main results are based on the 8:1:1 split with random seed 42; the additional splits listed below were used only for supplementary evaluation and are not primary results.

### Main results on the independent 90-pair test set

Pairing accuracy is the fraction of pairs with ΔS > 0, where ΔS = S_MUT − S_WT. Peptide-level AUC is computed on the 180 test peptides.

| Model | Best pairing accuracy (%) | Peptide-level AUC |
|---|---:|---:|
| Logistic regression (LR) | 70.0 | 0.6312 |
| XGBoost | 65.0 | 0.6463 |
| Random forest (RF) | 71.7 | 0.6558 |
| Gradient boosting (GBM) | 65.6 | 0.6342 |
| GNN-V1 | 76.7 | 0.8435 |
| GNN-V2 | 78.9 | 0.8722 |
| **GNN-V3 (POTN-3)** | **83.3** | **0.8863** |

For GNN-V3, pairing accuracy across the four pocket scopes was 83.3% (4.5 Å), 78.9% (6.0 Å), 76.7% (10.0 Å) and 81.1% (complete complex).

### Comparison with existing tools (same 90 test pairs, ΔS > 0 criterion)

| Method | Pairing accuracy (%) | AUC |
|---|---:|---:|
| NetMHCpan (NetMHCpan-4.1) | 60.0 | 0.6438 |
| DeepAntigen | 64.4 | 0.5833 |
| POTN-2 | 64.4 | 0.5702 |
| **POTN-3** | **83.3** | **0.8863** |

To assess external generalisation, 60 additional HLA-A*02:01-restricted MUT–WT pairs independent of the training data (56 from the literature and four from NEPdb) were evaluated under the same criterion: POTN-3 achieved an AUC of 0.819 and a pairing accuracy of 76.7% on these 60 pairs, and an AUC of 0.859 on the merged 150 pairs.

### Supplementary split evaluations (not primary results)

Additional splits were used only for supplementary evaluation: random five-fold cross-validation (78.45%), a random 8:1:1 split (75.58%), leave-one-position-out (76.28%) and leave-one-substitution-type-out (63.60%, below a parameter-free hydrophobicity rule at 69.65% and a 40-feature composition logistic model at 68.26%). Binding-energy logistic baselines reached 56.67% (FoldX) and 68.89% (Rosetta) on the 90-pair test set.

## Weights

Pre-trained weights are **not redistributed** in this repository. The model definitions and training scripts are provided, so weights can be regenerated given the required external data. To obtain the exact trained weights used in the study for verification, contact the corresponding author; access may be granted to reviewers and researchers under a data-use agreement.

## Datasets

- **`input_filtered.csv`** — 900 MUT–WT pairs (901 rows including header); columns `ID`, `Allele` (all A0201), `WT`, `Mut`. Peptides are 8–13 residues and all pairs differ by a single residue.
- **`sample_inventory_v2.csv`** — Sample inventory for the unified benchmark (V2).
- **`source_distribution_v2.csv`** — Source distribution of the benchmark samples.
- **`strict90_train_ids.csv` / `_val_ids.csv` / `_test_ids.csv`** — Strict-90 split definitions.
- **`benchmark_v2_config.json`** — Benchmark configuration.
- **`BENCHMARK_V2_REPORT.md`** — Benchmark construction and audit report.

**Data provenance.** The 900 pairs of sequences came from the Immune Epitope Database (https://www.iedb.org/) and were checked for duplicates; the corresponding WT peptides were reconstructed from the annotated source-protein sequences. All included mutants had explicit IEDB provenance and positive experimental support. The study has no in-house wet-lab data; all pHLA-I structures are computationally modelled, not experimentally determined.

## Limitations

- No in-house experimental validation; labels are public-database curated and WT peptides were reconstructed from parental proteins without experimental confirmation of non-immunogenicity.
- Single HLA allele (A*02:01); cross-allele performance has not been evaluated.
- Structures are computationally modelled and omit β2-microglobulin and the α3 domain; predicted contact patterns may be more idealised than experimental structures.
- Pairing accuracy and AUC measure relative MUT–WT discrimination, not T-cell immunogenicity.
- Performance degrades on unseen substitution types (leave-one-substitution-type-out evaluation).
- The model definitions and training scripts require external data (modelled pHLA-I complexes and feature caches) that are not redistributed here; see `notebook/README.md`.

## Citation

If you use this resource, please cite the POTN-3 manuscript, the original POTN paper and the related POTN-2 study:

- Song L, Xiong S, Wang Y, Xu C, Wu Y, Du J. POTN-3: A Structure-Aware Predictor of HLA-A*02:01-Restricted Neoantigens. *Computational Biology and Chemistry* (submitted).
- Meng Q, Wu Y, Sui X, et al. POTN: a human leukocyte antigen-A2 immunogenic peptides screening model. *Front Immunol*, 2021, 12: 695087.
- Song L, Xu C, Xiong S, et al. POTN-2: a deep learning-based predictor of HLA-A*02:01-restricted neoantigen immunogenicity. *Front Immunol*, 2025, 16: 1590061.

## Contact

For questions, bug reports, data or weight-access requests, please contact the corresponding author (jiangfengdu@zzu.edu.cn) or open an issue on GitHub.
