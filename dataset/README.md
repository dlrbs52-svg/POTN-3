# Dataset

Source files copied from the POTN-3 project. Internal absolute paths have been redacted; data values are unchanged.

| File | Description | Origin |
|---|---|---|
| `input_filtered.csv` | 900 mut/wt pairs (1,800 peptides), columns ID/Allele/WT/Mut | project root (internal path redacted) |
| `sample_inventory_v2.csv` | Unified benchmark sample inventory (V2) | `POTN-3_BENCHMARK_V2/data/` |
| `source_distribution_v2.csv` | Source distribution of benchmark samples | `POTN-3_BENCHMARK_V2/data/` |
| `strict90_train_ids.csv` / `_val_ids.csv` / `_test_ids.csv` | Strict-90 cluster/source-aware split definitions | `POTN-3_BENCHMARK_V2/data/` |
| `benchmark_v2_config.json` | Benchmark configuration | `POTN-3_BENCHMARK_V2/` |
| `BENCHMARK_V2_REPORT.md` | Benchmark construction and audit report | `POTN-3_BENCHMARK_V2/reports/` |

The 1,800 pHLA-I structures and large similarity matrices are excluded (size). Regenerate them following the project's NeoPred Docker pipeline (image `panda1103/neoapred:1.0.0`).
