# -*- coding: utf-8 -*-
"""构建带边距离的原子图缓存（为冲刺版 RBF 边距离 GNN 服务）
====================================================================
从 PDB 重新解析肽原子，生成：
  nodes[1800]: 每肽 (N,15) 节点特征（与 atom_gnn.build_atom_graph 一致）
  edges[1800]: 每肽 (2,E) 边
  edge_attr[1800]: 每肽 (E,) 边距离

与 atom_graphs.pkl 唯一区别：额外存了边距离，供 GINEConv 的 RBF 边编码使用。
"""
import os, pickle, numpy as np
import atom_gnn as G
import config

BASE = config.DATA_ROOT
OUT = os.path.join(BASE, "_build", "atom_graphs_edge.pkl")
CSV = os.path.join(BASE, "input_filtered.csv")


def build_with_edges(pdb_path, cutoff=G.CUTOFF, max_atoms=G.MAX_ATOMS):
    coords, elems, resids, names = G.parse_peptide_atoms(pdb_path)
    N_atoms = min(len(coords), max_atoms)
    coords = np.array(coords[:N_atoms], dtype=np.float32)
    elems = elems[:N_atoms]
    x = np.zeros((N_atoms, G.NUM_ATOM_TYPES + 4), dtype=np.float32)
    for i, e in enumerate(elems):
        idx = G.ELEM2I.get(e, 10)
        x[i, idx] = 1.0
        props = G.ELEM_PROPS.get(e, [0.0, 0, 0, 0.0])
        x[i, G.NUM_ATOM_TYPES:G.NUM_ATOM_TYPES + 4] = props
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    src, dst = np.where((dist < cutoff) & (dist > 0))
    if len(src) > 4000:
        order = np.argsort(dist[src, dst])[:4000]
        src, dst = src[order], dst[order]
    edge_index = np.stack([src, dst], axis=0)
    edge_attr = dist[src, dst].astype(np.float32)
    return x, edge_index, edge_attr


def main():
    import csv
    ids = []
    with open(CSV) as f:
        for row in csv.DictReader(f):
            ids.append(row['ID'])
    nodes, edges, edge_attr = [], [], []
    for i, pid in enumerate(ids):
        for suffix in ('mut', 'wt'):
            pdb = os.path.join(BASE, "PDB", f"{pid}_{suffix}_relaxed.pdb")
            x, ei, ea = build_with_edges(pdb)
            nodes.append(x); edges.append(ei); edge_attr.append(ea)
        if (i + 1) % 200 == 0:
            print(f"  已构建 {i+1}/{len(ids)}", flush=True)
    with open(OUT, "wb") as f:
        pickle.dump((nodes, edges, edge_attr), f)
    print(f"已保存 {OUT}: nodes={len(nodes)}, edges={len(edges)}, edge_attr={len(edge_attr)}", flush=True)


if __name__ == "__main__":
    main()
