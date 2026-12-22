# -*- coding: utf-8 -*-
"""原子图构建 + GNN 结构编码器（POTN-3 结构分支升级）
=====================================================
把原来「Cα 距离矩阵 + 2D CNN」的空间块，升级为「全原子图 + GIN」：
  - 节点 = 肽链每个重原子（C/N/O/S + 侧链），特征 = 原子类型 one-hot + 理化属性
  - 边   = 距离 < cutoff 的原子对（kNN 或半径图）
  - 编码 = GIN 消息传递 + 全局池化 → 结构向量

输入 PDB → 输出每肽一个结构向量。可被融合模型调用，替代 spa 分支。
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool

MAX_ATOMS = 200      # 肽链最多重原子数（9mer 约 70–150 重原子）
CUTOFF = 5.0         # 建边距离阈值(Å)
NUM_ATOM_TYPES = 11  # 常见重原子元素类型

# 元素 → one-hot 索引（只取重原子，忽略 H）
ELEM2I = {
    'C': 0, 'N': 1, 'O': 2, 'S': 3, 'P': 4, 'F': 5, 'CL': 6, 'BR': 7, 'I': 8, 'SE': 9, 'OTHER': 10,
}

# 原子理化属性：电荷倾向、氢键供/受体、亲疏水（简化，按元素赋值）
ELEM_PROPS = {
    'C': [0.0, 0, 0, 0.2],   # [电荷, hbond供体, hbond受体, 疏水]
    'N': [0.1, 1, 0, -0.2],
    'O': [-0.1, 0, 1, -0.5],
    'S': [0.0, 0, 0, 0.5],
    'P': [0.2, 0, 0, 0.0],
}


def parse_peptide_atoms(pdb_path):
    """解析肽链(chain B)重原子，返回坐标、元素、残基号、原子名列表。"""
    coords, elems, resids, names = [], [], [], []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')) and line[21] == 'B':
                elem = line[76:78].strip() if len(line) >= 78 else ''
                name = line[12:16].strip()
                # 跳过氢原子（元素为 H 或名称以 H 开头）
                if not elem:
                    elem = name[0]
                if elem.upper() == 'H':
                    continue
                try:
                    x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                except ValueError:
                    continue
                coords.append([x, y, z])
                elems.append(elem.upper())
                resids.append(line[22:26].strip())
                names.append(name)
    return coords, elems, resids, names


def build_atom_graph(pdb_path, cutoff=CUTOFF, max_atoms=MAX_ATOMS):
    """从 PDB 构建肽原子图，返回 (x, edge_index) 的 numpy 形式。
    x: (N, F) 节点特征；edge_index: (2, E) 边。"""
    coords, elems, resids, names = parse_peptide_atoms(pdb_path)
    N = min(len(coords), max_atoms)
    coords = np.array(coords[:N], dtype=np.float32)
    elems = elems[:N]
    # 节点特征：元素 one-hot + 理化属性
    x = np.zeros((N, NUM_ATOM_TYPES + 4), dtype=np.float32)
    for i, e in enumerate(elems):
        idx = ELEM2I.get(e, 10)
        x[i, idx] = 1.0
        props = ELEM_PROPS.get(e, [0.0, 0, 0, 0.0])
        x[i, NUM_ATOM_TYPES:NUM_ATOM_TYPES + 4] = props
    # 建边：半径图（距离 < cutoff）
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    src, dst = np.where((dist < cutoff) & (dist > 0))
    # 限制边数以控显存
    if len(src) > 4000:
        order = np.argsort(dist[src, dst])[:4000]
        src, dst = src[order], dst[order]
    edge_index = np.stack([src, dst], axis=0)
    return x, edge_index, coords


class AtomGNN(nn.Module):
    """全原子图 GIN 编码器 → 64 维结构向量。"""
    def __init__(self, node_dim=NUM_ATOM_TYPES + 4, hidden=64, out=64, layers=3):
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden)
        convs = []
        for _ in range(layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            convs.append(GINConv(mlp))
        self.convs = nn.ModuleList(convs)
        self.bn = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.proj = nn.Linear(hidden * 2, out)  # mean + max pool 拼接

    def forward(self, x, edge_index, batch=None):
        h = self.node_enc(x)
        for conv, bn in zip(self.convs, self.bn):
            h = conv(h, edge_index)
            h = bn(h)
            h = torch.relu(h)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        g_mean = global_mean_pool(h, batch)
        g_max = global_max_pool(h, batch)
        return self.proj(torch.cat([g_mean, g_max], dim=1))  # (B, out)


if __name__ == "__main__":
    import config
    x, ei, coords = build_atom_graph(os.path.join(config.PDB_DIR, "ID_0_mut_relaxed.pdb"))
    print("node feat:", x.shape, "edge_index:", ei.shape, "coords:", coords.shape)
    import torch
    model = AtomGNN()
    out = model(torch.tensor(x), torch.tensor(ei, dtype=torch.long))
    print("GNN out:", tuple(out.shape))
