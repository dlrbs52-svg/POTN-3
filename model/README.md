# Model weights

**Pre-trained weights are not redistributed in this repository.** Model definitions and training scripts are provided in `../notebook/`; weights can be regenerated given the required external data, or obtained on request under a data-use agreement (open an issue on GitHub).

| Variant | Model definition | Seeds | Status |
|---|---|---|---|
| GNN v3 (103-dim nodes, 5-dim edges + surface points) | `../notebook/gnn_model.py`, `../notebook/atom_gnn.py` | 42, 123, 777 | Weights not included |
| GNN v1-sub (earlier variant, comparison) | `../notebook/gnn_model.py`, `../notebook/atom_gnn.py` | 42, 123, 777 | Weights not included |

Note: performance numbers reported in the root README are protocol-dependent. Pair accuracy is not immunogenicity prediction.
