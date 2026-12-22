# Scripts

Core analysis scripts copied read-only from the POTN-3 project root and web assets.

| Script | Role |
|---|---|
| `gnn_model.py` | GNN model definitions |
| `atom_gnn.py` | Atomic-graph GNN (v3, 5-dim edges) used by the web service |
| `build_edge_graphs.py` | Edge construction for atomic graphs |
| `struct_v3.py` / `struct_v3_features.py` | Structural feature extraction for pHLA-I complexes |
| `extract_features_v3.py` | V3 feature extraction entry point |
| `train_model_v3.py` | Model training |
| `pair_based_eval.py` | Pairing evaluation (Δ = score(mut) − score(wt)) |
| `fair_compare.py` | Fair baseline comparison |
| `rigorous_pair_eval.py` | Strict / LOSO evaluation |

## Path configuration

All scripts read their paths from `config.py`, so no source file has a hard-coded
`E:\POTN-3`. To run them against a full POTN-3 data tree on another machine, set
one environment variable:

```bat
set POTN3_DATA_ROOT=D:\path\to\potn3      :: Windows CMD
```
```powershell
$env:POTN3_DATA_ROOT = "D:\path\to\potn3"  :: PowerShell
```
```bash
export POTN3_DATA_ROOT=/path/to/potn3      :: Linux/macOS
```

`config.py` defaults to `E:\POTN-3` (the original project root). It also exposes
`DATASET_DIR` and `MODEL_DIR`, which point inside this package.

**External data and weights are not included.** This release ships the
`dataset/` and `notebook/` scripts only; `model/` contains no weight files. The
scripts additionally need, from the full POTN-3 tree:

- `PDB/` — 1,800 modelled pHLA-I complexes (~448 MB)
- `esm2_cache/` — ESM-2 embeddings (~187 MB)
- `_build/` — helper modules (`struct_v2`, `neoadpred_faithful`, ...) and feature caches (~26 GB)
- `graph_cache.pt`, `binding_energies_PDB-6.csv`, `features_v3.csv`

The scripts are provided so the analysis can be reproduced by someone with the
full data tree; they are not a standalone demo. No algorithm, parameter or
result was changed for this release — only the path definitions were moved into
`config.py`, and each was verified to import and compile.

