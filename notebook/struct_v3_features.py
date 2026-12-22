# -*- coding: utf-8 -*-
"""POTN-3 结构分支 v3 特征管道
================================
在 v2（残基感知原子图 48 维 + 修复版表面 10 维）之上**追加**特征，
**不改 v2 的前 48 列**（逐位一致），所以消融脚本、缓存复用方式都不用动。

新增列（48 → 103）：
  48:68   BLOSUM62 行（该残基与 20 种残基的替换相似度 /4）—— 进化相似度
  68:74   6 项补充理化：柔性、螺旋/折叠/转角倾向、摩尔折射率、等电点
  74:76   锚定位标志（P2 / C 端 PΩ）—— HLA-A*02:01 的两个主锚点
  76:83   该原子所属**肽残基**与 HLA 口袋的接触描述
             [HLA 近邻原子数 C/N/O/S, 氢键数, 疏水接触数, 最近 HLA 距离]
  83:103  口袋残基类型接触直方图（接触到的 HLA 残基按 20 种氨基酸计数）

边特征（1 → 5 维）：第 0 列仍是原子间距离（供 RBF），1:5 列为肽内序列间隔
|i-j| 的 one-hot（1 / 2 / 3 / ≥4）——把"骨架拓扑"显式喂给 GINEConv（节点特征
里已有 res_ord，但 GINEConv 的聚合只认边特征，节点序号传不到邻域）。

设计要点：**HLA 只用来派生肽残基的特征，不把 HLA 原子加进图**。
v2full 的教训是加了 HLA 原子反而 −1.0 点（多出 400+ 原子稀释了突变位点信号），
但"这个残基在口袋里被什么围着"这件事本身是结构独有的信息 —— 那就把它压成
肽残基自己的特征，而不是让图变大。

用法：python struct_v3_features.py graph3
"""
import os, sys, math, pickle, time
import numpy as np

import config

sys.path.insert(0, config.BUILD_DIR)
import neoadpred_faithful as N
from struct_v2_features import (AA3, AALIST, AA2I, VOL, POLAR, AROM, BACKBONE, ELEM2I,
                                ELEM_PROPS, N_ELEM, NODE_DIM, res_props, elem_of,
                                parse_structure, K_SURF, F_SURF, surface_points_v2,
                                _node_feats, order_of)

BASE = config.DATA_ROOT
PDBDIR = os.path.join(BASE, "PDB")
CB = os.path.join(BASE, "_build")

# ------------------------------------------------------------------ 新增表
# BLOSUM62（标准矩阵，行/列顺序 = ACDEFGHIKLMNPQRSTVWY）
_B62 = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _parse_b62(text):
    rows = [l.split() for l in text.strip().splitlines()]
    hdr = rows[0]
    m = {}
    for r in rows[1:]:
        m[r[0]] = {h: int(v) for h, v in zip(hdr, r[1:])}
    return m


BLOSUM = _parse_b62(_B62)

# 柔性（Vihinen 归一化 B 因子）
FLEX = {'A': 0.984, 'R': 1.008, 'N': 1.048, 'D': 1.068, 'C': 0.906, 'Q': 1.037, 'E': 1.094,
        'G': 1.031, 'H': 0.950, 'I': 0.927, 'L': 0.935, 'K': 1.102, 'M': 0.952, 'F': 0.915,
        'P': 1.049, 'S': 1.046, 'T': 0.997, 'W': 0.904, 'Y': 0.929, 'V': 0.931}
# Chou-Fasman 螺旋 / 折叠 / 转角倾向
HELIX_P = {'A': 1.42, 'R': 0.98, 'N': 0.67, 'D': 1.01, 'C': 0.70, 'Q': 1.11, 'E': 1.51,
           'G': 0.57, 'H': 1.00, 'I': 1.08, 'L': 1.21, 'K': 1.16, 'M': 1.45, 'F': 1.13,
           'P': 0.57, 'S': 0.77, 'T': 0.83, 'W': 1.08, 'Y': 0.69, 'V': 1.06}
SHEET_P = {'A': 0.83, 'R': 0.93, 'N': 0.89, 'D': 0.54, 'C': 1.19, 'Q': 1.10, 'E': 0.37,
           'G': 0.75, 'H': 0.87, 'I': 1.60, 'L': 1.30, 'K': 0.74, 'M': 1.05, 'F': 1.38,
           'P': 0.55, 'S': 0.75, 'T': 1.19, 'W': 1.37, 'Y': 1.47, 'V': 1.70}
TURN_P = {'A': 0.66, 'R': 0.95, 'N': 1.56, 'D': 1.46, 'C': 1.19, 'Q': 0.98, 'E': 0.74,
          'G': 1.64, 'H': 0.95, 'I': 0.47, 'L': 0.59, 'K': 1.01, 'M': 0.60, 'F': 0.60,
          'P': 1.52, 'S': 1.43, 'T': 0.96, 'W': 0.96, 'Y': 1.14, 'V': 0.50}
# 摩尔折射率 (cm^3/mol)
MOLREF = {'A': 4.34, 'R': 26.66, 'N': 13.28, 'D': 12.00, 'C': 6.35, 'Q': 17.56, 'E': 13.69,
          'G': 3.67, 'H': 18.25, 'I': 21.29, 'L': 21.29, 'K': 23.36, 'M': 20.28, 'F': 29.40,
          'P': 10.93, 'S': 6.25, 'T': 11.09, 'W': 42.55, 'Y': 31.53, 'V': 17.73}
# 等电点
PISO = {'A': 6.00, 'R': 10.76, 'N': 5.41, 'D': 2.77, 'C': 5.07, 'Q': 5.65, 'E': 3.22,
        'G': 5.97, 'H': 7.59, 'I': 6.02, 'L': 5.98, 'K': 9.74, 'M': 5.74, 'F': 5.48,
        'P': 6.30, 'S': 5.68, 'T': 5.60, 'W': 5.89, 'Y': 5.66, 'V': 5.96}

O_B62, O_PROP, O_ANCH, O_CONT, O_POCK = 48, 68, 74, 76, 83
NODE_DIM3 = 103
EDGE_DIM3 = 5
C_CONTACT = 5.0     # 肽-HLA 接触判据
C_HBOND = 3.6       # N/O ... N/O 氢键判据
C_HYDRO = 4.5       # C ... C 疏水接触判据


def res_props3(aa):
    """6 项补充理化"""
    return [FLEX.get(aa, 1.0) - 1.0, HELIX_P.get(aa, 1.0), SHEET_P.get(aa, 1.0),
            TURN_P.get(aa, 1.0), MOLREF.get(aa, 10.0) / 42.55, PISO.get(aa, 6.0) / 10.76]


def blosum_row(aa):
    if aa not in BLOSUM:
        return [0.0] * 20
    return [BLOSUM[aa][b] / 4.0 for b in AALIST]


# ---------------------------------------------------------------- 图（v3）
def build_graph_v3(pep, hla, cutoff=5.0, cut_contact=C_CONTACT,
                   max_edges=8000, max_atoms=800):
    """肽内原子图；HLA 仅用于派生肽残基的接触特征，不入图。"""
    atoms = list(pep)[:max_atoms]
    n_pep = len(atoms)
    coords = np.array([a['coord'] for a in atoms], float)
    cen = coords.mean(0)

    # 肽残基 ordinal
    order = {}
    for a in pep:
        if a['resseq'] not in order:
            order[a['resseq']] = len(order)
    res_ord = np.array([order[a['resseq']] for a in atoms], dtype=np.int32)
    n_res = len(order)

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    dens = (dist < 5.0).sum(1) - 1

    # 前 48 列：与 v2 逐位一致（_node_feats 只产 48 列，先张开到 103 列再回填）
    x = np.zeros((n_pep, NODE_DIM3), dtype=np.float32)
    x[:, :NODE_DIM] = _node_feats(atoms, n_pep, res_ord, cen, dens)

    # 48:103 追加
    for i, a in enumerate(atoms):
        aa = a['res1']
        x[i, O_B62:O_B62 + 20] = blosum_row(aa)
        x[i, O_PROP:O_PROP + 6] = res_props3(aa)
        o = int(res_ord[i])
        x[i, O_ANCH] = 1.0 if o == 1 else 0.0
        x[i, O_ANCH + 1] = 1.0 if o == n_res - 1 else 0.0

    if len(hla) > 0:
        hc = np.array([a['coord'] for a in hla], float)
        he = np.array([elem_of(a['name']) for a in hla])
        D_all = np.linalg.norm(coords[:, None, :] - hc[None, :, :], axis=2)   # (n_pep,H)
        near = D_all < cut_contact
        pep_el = np.array([elem_of(a['name']) for a in atoms])
        pep_no = np.isin(pep_el, ('N', 'O'))[:, None]
        hla_no = np.isin(he, ('N', 'O'))[None, :]
        pep_c = (pep_el == 'C')[:, None]
        hla_c = (he == 'C')[None, :]
        HB = (D_all < C_HBOND) & pep_no & hla_no
        CC = (D_all < C_HYDRO) & pep_c & hla_c
        # HLA 残基分组
        rmap = {}
        for j, rs in enumerate([a['resseq'] for a in hla]):
            rmap.setdefault(int(rs), []).append(j)
        rkeys = list(rmap.keys())
        raa = [hla[rmap[k][0]]['res1'] for k in rkeys]
        R_near = np.zeros((len(rkeys), n_pep), bool)
        for ri, k in enumerate(rkeys):
            R_near[ri] = near[:, rmap[k]].any(1)

        for r in range(n_res):
            ma = (res_ord == r)
            if not ma.any():
                continue
            nC = int((near[ma] & (he == 'C')[None, :]).sum())
            nN = int((near[ma] & (he == 'N')[None, :]).sum())
            nO = int((near[ma] & (he == 'O')[None, :]).sum())
            nS = int((near[ma] & (he == 'S')[None, :]).sum())
            nhb = int(HB[ma].sum())
            ncc = int(CC[ma].sum())
            dmin = float(D_all[ma].min())
            x[ma, O_CONT + 0] = nC / 20.0
            x[ma, O_CONT + 1] = nN / 20.0
            x[ma, O_CONT + 2] = nO / 20.0
            x[ma, O_CONT + 3] = nS / 20.0
            x[ma, O_CONT + 4] = nhb / 10.0
            x[ma, O_CONT + 5] = ncc / 20.0
            x[ma, O_CONT + 6] = min(dmin, 10.0) / 10.0
            # 口袋残基类型直方图
            hit = np.where(R_near[:, ma].any(1))[0]
            for ri in hit:
                aa = raa[ri]
                if aa in AA2I:
                    x[ma, O_POCK + AA2I[aa]] += 1.0 / 5.0

    # 边：距离 + 序列间隔 one-hot
    src, dst = np.where((dist < cutoff) & (dist > 1e-6))
    if len(src) > max_edges:
        o_ = np.argsort(dist[src, dst])[:max_edges]
        src, dst = src[o_], dst[o_]
    dd = dist[src, dst].astype(np.float32)
    sep = np.abs(res_ord[src] - res_ord[dst])
    ea = np.zeros((len(src), EDGE_DIM3), np.float32)
    ea[:, 0] = dd
    ea[:, 1] = (sep == 1)
    ea[:, 2] = (sep == 2)
    ea[:, 3] = (sep == 3)
    ea[:, 4] = (sep >= 4)
    return dict(x=x.astype(np.float32),
                edge_index=np.stack([src, dst], 0).astype(np.int32),
                edge_attr=ea, res_ord=res_ord, n_pep=np.int32(n_pep))


# ---------------------------------------------------------------- 主流程
def main():
    import csv
    t0 = time.time()
    # 自检 1：BLOSUM62 必须对称
    asym = max(abs(BLOSUM[a][b] - BLOSUM[b][a]) for a in AALIST for b in AALIST)
    print(f"[check] BLOSUM62 最大不对称度 = {asym}（应为 0）", flush=True)

    ids = []
    with open(os.path.join(BASE, "input_filtered.csv")) as f:
        for row in csv.DictReader(f):
            ids.append(row['ID'])
    n = len(ids)
    print(f"[v3] {n} pairs  NODE_DIM3={NODE_DIM3} EDGE_DIM3={EDGE_DIM3}", flush=True)

    records = []
    for i, pid in enumerate(ids):
        for tag in ("mut", "wt"):
            pep, hla = parse_structure(os.path.join(PDBDIR, f"{pid}_{tag}_relaxed.pdb"))
            records.append(build_graph_v3(pep, hla))
        if (i + 1) % 200 == 0:
            print(f"  graph3 {i+1}/{n}  ({time.time()-t0:.0f}s)", flush=True)

    gc = os.path.join(CB, "struct_v3_graphs.pkl")
    with open(gc, "wb") as f:
        pickle.dump(records, f, protocol=4)

    # 自检 2：各新增列是否真的非零（防"加了等于没加"）
    X = np.concatenate([r['x'] for r in records[:200]], 0)      # 结构原子数不等，拼行
    blocks = [("BLOSUM62", O_B62, O_B62 + 20), ("补充理化", O_PROP, O_PROP + 6),
              ("锚定位", O_ANCH, O_ANCH + 2), ("HLA接触", O_CONT, O_CONT + 7),
              ("口袋直方图", O_POCK, O_POCK + 20)]
    for nm, a, b in blocks:
        blk = X[:, a:b]
        print(f"[check] {nm:6s} 非零占比 {float((blk != 0).mean()):.3f}  "
              f"均值 {float(blk.mean()):+.4f}  最大 {float(blk.max()):.3f}", flush=True)
    print(f"[check] 每原子平均 HLA-C 接触数 = "
          f"{float(np.mean([r['x'][:, O_CONT].mean() for r in records[:200]]) * 20):.1f}", flush=True)
    print(f"[check] 每结构平均口袋残基类型数 = "
          f"{float(np.mean([(r['x'][:, O_POCK:O_POCK+20].sum(0) > 0).sum() for r in records[:200]])):.1f}",
          flush=True)
    print(f"[check] 每结构平均肽内接触(>=4 间隔)边占比 = "
          f"{float(np.mean([r['edge_attr'][:, 4].mean() for r in records[:200]])):.3f}", flush=True)
    P_ = [len(r['x']) for r in records]
    E_ = [r['edge_index'].shape[1] for r in records]
    print(f"[graph3] atoms mean {np.mean(P_):.1f} max {max(P_)}  edges mean {np.mean(E_):.1f} "
          f"max {max(E_)}  触顶比例 {np.mean([e >= 8000 for e in E_]):.3f}", flush=True)
    print("saved", gc, flush=True)
    print(f"[v3] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
