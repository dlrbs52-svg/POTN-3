# -*- coding: utf-8 -*-
"""POTN-3 结构分支 v3：追加特征 + 参数搜索
============================================
在 v2gs（目前主结果，配对准确率 3 种子均值 78.70%）之上做两件独立的事：

  A) 追加特征（48 → 103 维节点；1 → 5 维边）
       BLOSUM62 行 / 补充理化 / 锚定位 / HLA 接触描述 / 口袋残基直方图 / 序列间隔边
  B) 调参（hidden, layers, dropout, lr, batch, margin, 池化, readout, 损失权重）

**默认超参与 v2gs 逐项一致**（hidden96 / layers3 / dropout0.1 / batch32 / lr5e-4 /
margin0.3 / wd1e-3 / rbf16），所以 A 组任何一个差值都只能来自特征本身，
不会被参数换掉。

用法：
  python struct_v3.py <config> [--folds 10] [--epochs 80] [--seeds 42,1,2]
                      [--tag x] [--sel hybrid] [--in-frac 0.15] [--set k=v,...]
"""
import os, sys, json, time, pickle, csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

import config

sys.path.insert(0, config.BUILD_DIR)
import neoadpred_faithful as N
from struct_v2 import (PairSet, pair_collate, PairBatchSampler, pair_acc, boot_ci,
                       SurfEncV2, CB, DEV)

BASE = config.DATA_ROOT
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# v2gs 的原参数（作为 v3 默认值，保证特征对比干净）
HP_DEFAULT = dict(hidden=96, layers=3, dropout=0.1, lr=5e-4, wd=1e-3, batch=32,
                  margin=0.3, epochs=80, rbf=16, attn=False, residual=True,
                  readout="ql", hid=128, ln=False, w_rank=0.5, w_bce=1.0,
                  patience=12, gnn_mut_site=True, surf_max=True, surf_mut_site=True,
                  use_gnn=True, use_surf=True)


# ------------------------------------------------------------------ 模型
class AtomGNNv3(nn.Module):
    """原子图编码：边 = RBF(距离) ⊕ 额外边特征；池化 = mean ⊕ max ⊕ 突变位点 ⊕(可选)注意力。"""

    def __init__(self, node_dim, hidden=96, layers=3, n_rbf=16, e_extra=4,
                 dropout=0.1, mut_site_pool=True, attn=False, residual=True, ln=False):
        super().__init__()
        from torch_geometric.nn import GINEConv
        self.register_buffer("rbf_centers", torch.linspace(0.0, 6.0, n_rbf))
        self.rbf_gamma = 8.0
        self.mut_site_pool, self.attn, self.residual = mut_site_pool, attn, residual
        self.node_enc = nn.Linear(node_dim, hidden)
        self.edge_enc = nn.Linear(n_rbf + e_extra, hidden)
        self.convs, self.bns, self.lns = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINEConv(mlp, edge_dim=hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            self.lns.append(nn.LayerNorm(hidden) if ln else nn.Identity())
        self.drop = nn.Dropout(dropout)
        n_pool = 2 + int(mut_site_pool) + int(attn)
        if attn:
            self.gate = nn.Sequential(nn.Linear(hidden, max(16, hidden // 4)), nn.ReLU(),
                                      nn.Linear(max(16, hidden // 4), 1))
        self.out_dim = hidden
        self.proj = nn.Linear(hidden * n_pool, self.out_dim)

    def rbf(self, d):
        d = d.unsqueeze(-1) - self.rbf_centers.unsqueeze(0)
        return torch.exp(-self.rbf_gamma * d * d)

    def forward(self, x, edge_index, edge_attr, batch, mut_mask=None):
        from torch_geometric.nn import global_mean_pool, global_max_pool
        h = self.node_enc(x)
        d, extra = edge_attr[:, 0], edge_attr[:, 1:]
        ea = self.edge_enc(torch.cat([self.rbf(d), extra], dim=1))
        for conv, bn, ln in zip(self.convs, self.bns, self.lns):
            z = ln(torch.relu(bn(conv(h, edge_index, ea))))
            if self.drop.p > 0:
                z = self.drop(z)
            h = h + z if self.residual else z
        parts = [global_mean_pool(h, batch), global_max_pool(h, batch)]
        if self.mut_site_pool:
            ng = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            if mut_mask is None:
                parts.append(torch.zeros(ng, h.size(1), device=h.device))
            else:
                m = mut_mask.float().unsqueeze(-1)
                s = torch.zeros(ng, h.size(1), device=h.device).index_add_(0, batch, h * m)
                c = torch.zeros(ng, 1, device=h.device).index_add_(0, batch, m)
                parts.append(s / c.clamp(min=1.0))
        if self.attn:
            from torch_geometric.utils import softmax as gsoftmax
            a = gsoftmax(self.gate(h).squeeze(-1), batch)
            ng = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            parts.append(torch.zeros(ng, h.size(1), device=h.device).index_add_(0, batch, h * a.unsqueeze(-1)))
        return self.proj(torch.cat(parts, dim=1))


class StructV3(nn.Module):
    def __init__(self, gnode_dim, hp=None, surf_fdim=10, e_extra=None):
        super().__init__()
        hp = dict(HP_DEFAULT, **(hp or {}))
        self.hp = hp
        self.readout = hp["readout"]
        self.use_gnn, self.use_surf = hp["use_gnn"], hp["use_surf"]
        # 边特征除距离外的列数：默认 4（v3/v2 缓存），v3x 缓存为 6。
        # 由调用方按实际缓存传入，避免把维数写死。
        if e_extra is None:
            e_extra = hp.get("e_extra", 4)
        n_mod = int(self.use_gnn) + int(self.use_surf)
        d_in = 1 if self.readout == "asym" else 4
        if self.use_gnn:
            self.gnn = AtomGNNv3(gnode_dim, hidden=hp["hidden"], layers=hp["layers"],
                                 n_rbf=hp["rbf"], e_extra=e_extra, dropout=hp["dropout"],
                                 mut_site_pool=hp["gnn_mut_site"], attn=hp["attn"],
                                 residual=hp["residual"], ln=hp["ln"])
            self.fc_g = nn.Sequential(nn.Linear(self.gnn.out_dim * d_in, hp["hid"]), nn.ReLU())
        if self.use_surf:
            self.surf = SurfEncV2(surf_fdim, hidden=64, use_max=hp["surf_max"],
                                  mut_site_pool=hp["surf_mut_site"])
            self.fc_s = nn.Sequential(nn.Linear(self.surf.out_dim * d_in, hp["hid"]), nn.ReLU())
        self.gate = (nn.Sequential(nn.Linear(hp["hid"] * n_mod, hp["hid"] * n_mod), nn.Sigmoid())
                     if (n_mod > 1 and self.readout != "asym") else None)
        self.proj = nn.Sequential(nn.Linear(hp["hid"] * n_mod, hp["hid"]), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(hp["hid"], 1))

    @staticmethod
    def _diff(a, b, mode):
        if mode == "asym":
            return a - b                      # 严格反对称：score(a,b) = -score(b,a)
        return N.qualinear_diff(a, b)         # [a, b, a-b, |a-b|]

    def forward(self, g):
        parts = []
        if self.use_gnn:
            vm = self.gnn(g["gx_m"], g["ei_m"], g["ea_m"], g["b_m"], g.get("mm_m"))
            vw = self.gnn(g["gx_w"], g["ei_w"], g["ea_w"], g["b_w"], g.get("mm_w"))
            parts.append(self.fc_g(self._diff(vm, vw, self.readout)))
        if self.use_surf:
            sm = self.surf(g["sf_m"], g["sfk_m"], g.get("som_m"))
            sw = self.surf(g["sf_w"], g["sfk_w"], g.get("sow_w"))
            parts.append(self.fc_s(self._diff(sm, sw, self.readout)))
        z = torch.cat(parts, dim=1)
        if self.gate is not None:
            z = z * self.gate(z)
        return self.proj(z).squeeze(-1)


# ------------------------------------------------------------------ 特征装载
GRAPH_CACHE = "struct_v3_graphs.pkl"

FEAT_SPECS = {
    #               图缓存                      置零的列区间（消融用）
    "v3":          (GRAPH_CACHE,                 []),
    "v3_nores":    (GRAPH_CACHE,                 [(15, 35)]),
    "v3_nob62":    (GRAPH_CACHE,                 [(48, 68)]),
    "v3_nopys":    (GRAPH_CACHE,                 [(68, 74)]),
    "v3_noanchor": (GRAPH_CACHE,                 [(74, 76)]),
    "v3_nocont":   (GRAPH_CACHE,                 [(76, 83)]),
    "v3_nopock":   (GRAPH_CACHE,                 [(83, 103)]),
    "v3_nostruct": (GRAPH_CACHE,                 [(76, 103)]),
    "v3_nonew":    (GRAPH_CACHE,                 [(48, 103)]),   # 只留 v2 的 48 列
    "v2gsref":     ("struct_v2_graphs.pkl",      []),             # 回到 v2 特征
    # ---- 第二轮：v3b（103 列 + 纯结构派生物理量 8 列 = 111 列）----
    "v3b":         ("struct_v3b_graphs.pkl",      []),
    "v3b_nophys":  ("struct_v3b_graphs.pkl",      [(103, 111)]),   # 只去掉物理量
    "v3b_noexp":   ("struct_v3b_graphs.pkl",      [(103, 104)]),   # 去 per-atom 暴露度
    "v3b_noint":   ("struct_v3b_graphs.pkl",      [(104, 110)]),   # 去界面能 6 项
    "v3b_nobur":   ("struct_v3b_graphs.pkl",      [(110, 111)]),   # 去埋藏比例
    "v3b_nocont":  ("struct_v3b_graphs.pkl",      [(76, 103)]),    # 去 v3 的结构派生（留物理量）
    "v3b_nores":   ("struct_v3b_graphs.pkl",      [(15, 35)]),     # 去残基身份
    # ---- 第三轮：v3c（v3b 111 列 + 残基级物理量的结构内 z-score 8 列 = 119 列）----
    "v3c":         ("struct_v3c_graphs.pkl",      []),
    "v3c_zonly":   ("struct_v3c_graphs.pkl",      [(103, 111)]),   # 只留 z，抹掉原始物理量
    # ---- 第三轮：身份族消融（两级）----
    # L1：删「残基型身份」= 残基 one-hot(15:35) + 残基理化(35:41) + BLOSUM62(48:68) + 补充理化(68:74)
    #     保留原子级化学（元素 one-hot / 元素理化）——所以模型仍能从原子组成部分推断残基
    "v3_noident":  (GRAPH_CACHE,                  [(15, 41), (48, 74)]),
    # L2：再把原子级化学也删掉 → 只剩几何 + HLA 接触 + 口袋 + 物理量（最接近「纯结构」）
    "v3_nochem":   (GRAPH_CACHE,                  [(0, 41), (48, 74)]),
    # ---- 第四轮：泄漏通道封堵 ----
    # L3：在上面 L2 之上，再堵两条被实测定位到的身份泄漏通道
    #     ① 残基内「是否主链」标志的均值 ≈ 骨架原子占比 ≈ 原子数代理（Gly→1.0, Trp→0.29）
    #     ② 邻接密度 ≈ 体积代理
    "v3_blk12":    (GRAPH_CACHE,                  [(0, 41), (48, 74), (43, 45), (47, 48)]),
    # L4：在 L3 之上，再抹掉置换重要性前 10 名里非物理量的 3 列（78/80/81，HLA 接触计数）
    #     → 身份反推率从 L2 的 82% 一路压到约 55%
    "v3_blkL4":    (GRAPH_CACHE,                  [(0, 41), (48, 74), (43, 45), (47, 48),
                                                   (78, 79), (80, 82)]),
    # ---- 第五轮：v4「HLA 入图」的缺陷回归（在 v3 管线上复现 v4 的特征缺陷）----
    # D1 回归：v4 把 35:41 填成了 68:74 的复制品（见 struct_v4_features.py 第 129/154 行），
    #   等价于「35:41 这 6 列不再携带 v2 残基理化信息」。置零即可复现该信息损失。
    "v3_d1":       (GRAPH_CACHE,                  [(35, 41)]),
    # ---- 第六轮：「去序列、只留结构」对照（本轮新增）----
    # 序列簇通道在 v3 里一共**四处**，前几轮只堵了节点列中的前两处：
    #   ① 节点 15:41 = AA one-hot 20 + 残基理化 6      （身份）
    #   ② 节点 48:74 = BLOSUM62 20 + 补充理化 6        （身份，且 BLOSUM 行可逆）
    #   ③ 边    1:5  = 肽内序列间隔 |i-j| one-hot       （从线性序列算出）
    #   ④ 表面  0:3  = HYDRO / CHARGE / HBOND          （由 res1 查表）← 从未被掩过
    # S1 = ①②③④ 全堵（去身份），但保留元素类型、链/主链/位置、HLA 接触、口袋
    "v3_S1":       (GRAPH_CACHE,                  [(15, 41), (48, 74)]),
    # S2 = S1 + 再去「位置/主链代理」：
    #   74:76 锚定位标志（P2 / C 端 PΩ）＝序列位置；45:46 残基序号；43:45 主链标志
    #   （主链标志是已知的身份代理：残基内均值 ≈ 骨架原子占比 ≈ 原子数 ≈ 残基大小）
    "v3_S2":       (GRAPH_CACHE,                  [(15, 41), (48, 74), (43, 45), (45, 46), (74, 76)]),
    # S3 = S2 + 连元素类型（0:15）也去掉 → 只剩纯几何：
    #   链标志 2 + 距中心/密度 2 + HLA 接触 7 + 口袋残基直方图 20 = 31 维
    "v3_S3":       (GRAPH_CACHE,                  [(0, 41), (48, 74), (43, 45), (45, 46), (74, 76)]),
    # S4 = S3 + 再抹掉「肽/HLA 链标志」2 维（41:43，属原子标签）
    #   → 节点剩 46:48（到质心距离、邻接密度）+ 76:103（HLA 接触 7 + 口袋直方图 20）= 29
    #     边   剩 0:1（原子间距）= 1
    #     表面 剩 3:10（几何 7 项）= 7
    #   合计 37 维，全部由坐标 x/y/z 算出（无字母、无元素类型、无原子名、无链号）
    "v3_S4":       (GRAPH_CACHE,                  [(0, 46), (48, 76)]),
    # ---- 第七轮：v3x = v3 的 103 列 + 20 列纯坐标派生（节点）+ 2 列（边）----
    # 新增列全部由原子坐标 x/y/z 算出（见 struct_v3x_features.py），基座沿用
    # v3_S4 的置零方式，所以 v3x_S4 与 v3_S4 的差别**只来自这 22 列坐标特征**。
    "v3x_S4":        ("struct_v3x_graphs.pkl", [(0, 46), (48, 76)]),
    # 分组对照：砍掉「壳层配位数 + 近邻距离」共 7 列（103:110，残基大小的代理）
    "v3x_S4_nodens": ("struct_v3x_graphs.pkl", [(0, 46), (48, 76), (103, 110)]),
    # 分组对照：砍掉「局部形状 PCA + 局部回旋半径」共 4 列（110:114，与残基大小关系最弱）
    "v3x_S4_noshape":("struct_v3x_graphs.pkl", [(0, 46), (48, 76), (110, 114)]),
    # ---- 第八轮：v3x2 = v3x 的 123 列 + 10 列「朝向 / 肽构象」坐标特征（133 列）----
    "v3x2_S4":        ("struct_v3x2_graphs.pkl", [(0, 46), (48, 76)]),
    # 只留朝向/构象这 10 列，砍掉第七轮那 20 列
    "v3x2_S4_only2":  ("struct_v3x2_graphs.pkl", [(0, 46), (48, 76), (103, 123)]),
    # ---- 复核用：v3 全量 103 列 + 只叠加第八轮那 10 列（朝向/肽构象）----
    # 与 "v3" 的唯一差别就是这 10 列（两者都不置零，边 5 + 表面 10 全留）
    # 注意：这里填的是**置零**区间 ⇒ 只把中间那 20 列（103:123）抹掉
    "v3x2_full":      ("struct_v3x2_graphs.pkl", [(103, 123)]),
    # ---- 第九轮：突变位点局部口袋图（肽+HLA 原子只保留突变残基周围 R Å 内）----
    # 节点 60 列 = 纯几何 9 + 元素 11 + 肽残基 one-hot 20 + HLA 残基 one-hot 20
    "pk8":            ("struct_pk8_graphs.pkl",  [(9, 60)]),   # 只留几何 9 列
    "pk8_id":         ("struct_pk8_graphs.pkl",  []),          # 几何 + 身份
    "pk12":           ("struct_pk12_graphs.pkl", [(9, 60)]),
    # ---- 第九轮：结构差分（v3x2 的 133 列 + 3 列 wt→mut 配对位移差分 = 136）----
    # 有值 116 列 = v3 103 + 朝向 10 + 差分 3（与 v3x2_full 只差那 3 列差分）
    # ⚠️ 首版含"局部RMSD"列时单列即可认出 97.9% 的 mut 行（行不对称伪影）→ 已删
    "v3d_full":       ("struct_v3d_graphs.pkl",  [(103, 123)]),
    # ---- 架构对照：同一份 v3 缓存，只换超参 ----
    "v3_small":       (GRAPH_CACHE,              []),
    "v3_attn":        (GRAPH_CACHE,              []),
}

# FEAT_SPECS 只描述**节点列**。这张表补上「边特征」与「表面点特征」的置零区间
# （v3_S1/S2/S3 需要同时堵住 ③ 边序列间隔 与 ④ 表面身份三列）。
EXTRA_ZEROS = {
    "v3_S1": {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3_S2": {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3_S3": {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3_S4": {"edge": [(1, 5)], "surf": [(0, 3)]},
    # v3x 三档：同样堵住边 1:5（序列间隔）与表面 0:3（由字母查表的化学三列），
    # 保留新增的边 5:7（边方向 / 到质心距离差）。
    "v3x_S4":         {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3x_S4_nodens":  {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3x_S4_noshape": {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3x2_S4":        {"edge": [(1, 5)], "surf": [(0, 3)]},
    "v3x2_S4_only2":  {"edge": [(1, 5)], "surf": [(0, 3)]},
    # 复核用：与 "v3" 全量口径完全一致（不抹边 1:5、不抹表面 0:3），
    # 只把新增的边 5:7 抹掉 ⇒ 与 v3 的唯一差别就是节点那 10 列。
    "v3x2_full":      {"edge": [(5, 7)]},
    # pk 系列边只有距离（无额外列）；几何版与 v3_S4 同样只留表面几何 7 列
    "pk8":            {"surf": [(0, 3)]},
    "pk8_id":         {},
    "pk12":           {"surf": [(0, 3)]},
    # v3d_full 与 v3x2_full 同口径：抹掉第七轮 20 列与新增边 2 列
    "v3d_full":       {"edge": [(5, 7)]},
}


def load_features_v3(feat):
    pack = {}
    d = np.load(os.path.join(CB, "neoadpred_features.npz"), allow_pickle=True)
    n = len(d["ids"])
    pack["n"] = n

    gfile, zeros = FEAT_SPECS[feat]
    with open(os.path.join(CB, gfile), "rb") as f:
        recs = pickle.load(f)
    inter = [np.array(r["x"], dtype=np.float32) for r in recs]
    for a, b in zeros:
        for i in range(len(inter)):
            inter[i][:, a:b] = 0.0
    ei = [r["edge_index"] for r in recs]
    ez = EXTRA_ZEROS.get(feat, {}).get("edge", [])
    ea = []
    for r in recs:
        e = np.asarray(r["edge_attr"], dtype=np.float32)
        if e.ndim == 1:                       # v2 缓存：只有距离
            e2 = np.zeros((len(e), 5), np.float32); e2[:, 0] = e; e = e2
        for a, b in ez:                       # 边列置零（如序列间隔 one-hot）
            e[:, a:b] = 0.0
        ea.append(e)
    ro = [r["res_ord"] for r in recs]

    gx = inter[0::2] + inter[1::2]            # [mut*900, wt*900]
    gi = ei[0::2] + ei[1::2]
    gg = ea[0::2] + ea[1::2]
    pack["gx"], pack["gi"], pack["ea"] = gx, gi, gg
    pack["ro"] = ro[0::2] + ro[1::2]
    pack["node_dim"] = gx[0].shape[1]
    pack["edge_extra"] = gg[0].shape[1] - 1     # 边特征除距离外的列数（v3=4, v3x=6）

    z = np.load(os.path.join(CB, "struct_v2_surface.npz"))
    sm, sw, om, ow = z["sm"], z["sw"], z["om"], z["ow"]
    pack["som"] = np.concatenate([om, ow], 0)
    pack["sow"] = np.concatenate([ow, om], 0)
    pack["surf_fdim"] = sm.shape[-1]

    pack["lab"] = np.array([1.0] * n + [0.0] * n)
    pack["sf"] = np.concatenate([sm, sw], 0)
    pack["sr"] = np.concatenate([sw, sm], 0)
    pack["sfk"] = (np.abs(pack["sf"]).sum(-1) > 0)
    pack["srk"] = (np.abs(pack["sr"]).sum(-1) > 0)
    # 表面列置零放在 sfk/srk 之后：有效性掩码保持原语义（否则「三列全为 0 的点」
    # 会从有效点变成无效点，池化分母被改动，等于额外做了一次采样消融）
    for a, b in EXTRA_ZEROS.get(feat, {}).get("surf", []):
        pack["sf"][:, :, a:b] = 0.0
        pack["sr"][:, :, a:b] = 0.0
    pack["gxr"] = gx[n:] + gx[:n]
    pack["gir"] = gi[n:] + gi[:n]
    pack["ear"] = gg[n:] + gg[:n]
    pack["ror"] = pack["ro"][n:] + pack["ro"][:n]

    mut_ords = []
    with open(os.path.join(BASE, "input_filtered.csv")) as f:
        for row in csv.DictReader(f):
            w, m = row["WT"], row["Mut"]
            mut_ords.append([i for i in range(min(len(w), len(m))) if w[i] != m[i]])
    pack["mut_ords"] = mut_ords
    return pack


# ------------------------------------------------------------------ 训练
def run(feat, seed=42, n_folds=10, tag="", sel_mode="hybrid", in_frac=0.15,
        hp=None, verbose=True, flip_frac=0.0, flip_seed=7,
        save_dir=None, fold_ids=None):
    """flip_frac>0 → 方向对照（协议层控制）。

    随机把训练对里的**方向标注**翻过来（行本身不动，只把该对两行的标签对调，
    等于告诉模型"这一对的 wt 更好"）。三处必须**同步换向**，缺一处对照就作废：
      ① BCE 标签        lab_tr
      ② 排序损失的 target  dir_tr（否则它与翻转后的 BCE 对抗，把方向又掰回来）
      ③ 折内早停的标签与配对准确率 dir_in（否则早停专挑"仍把原方向做对"的那轮）
    评测**始终按原始方向**算 → 管线若无泄漏，pair_acc 应落到 1-flip_frac 附近。
    flip_frac=0.5 是方向随机化阴性对照（期望 ≈0.50）；=1.0 是整体翻转（期望 ≈1-正常水平）。
    """
    hp = dict(HP_DEFAULT, **(hp or {}))
    pack = load_features_v3(feat)
    n = pack["n"]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    oof = np.zeros(2 * n)
    t0 = time.time()

    folds = list(enumerate(kf.split(np.arange(n))))
    if fold_ids is not None:              # 只跑指定折（分块训练/导出权重用）
        folds = [folds[i] for i in fold_ids]
    for fi, (tr_pair, va_pair) in folds:
        torch.manual_seed(seed + 100 * fi); np.random.seed(seed + 100 * fi)
        rows_tr = np.concatenate([tr_pair, tr_pair + n])
        rows_va = np.concatenate([va_pair, va_pair + n])

        # ---- ① 训练标签 + ② 排序 target 的方向 ----
        lab_tr = pack["lab"][rows_tr].copy()
        dir_tr = np.ones(len(tr_pair), np.float32)
        if flip_frac > 0:
            rngf = np.random.RandomState(seed + flip_seed)
            fl = rngf.rand(len(tr_pair)) < flip_frac
            L_ = len(tr_pair)
            fl_idx = np.where(fl)[0]          # 注意：lab_tr 按**行**索引，fl 按**对**
            lab_tr[fl_idx] = 0.0              # 位置 p 的 mut-query 行 → 标 0
            lab_tr[fl_idx + L_] = 1.0         # 位置 p 的 wt-query 行 → 标 1
            dir_tr = np.where(fl, -1.0, 1.0).astype(np.float32)

        sampler = PairBatchSampler(len(tr_pair), hp["batch"], shuffle=True, seed=seed + 1000 * fi)
        ld_tr = DataLoader(PairSet(pack, rows_tr, lab_tr), batch_sampler=sampler,
                           collate_fn=lambda b: pair_collate(b, pack))

        rng = np.random.RandomState(42 + fi)
        n_in = max(16, int(in_frac * len(tr_pair)))
        sel = rng.permutation(len(tr_pair))[:n_in]
        in_mut = tr_pair[sel]
        rows_in = np.concatenate([in_mut, in_mut + n])
        # ---- ③ 折内早停集用同一套翻转 ----
        lab_in = pack["lab"][rows_in].copy()
        dir_in = np.ones(n_in, np.float32)
        if flip_frac > 0:
            dir_in = dir_tr[sel]
            fl_in = np.where(dir_in < 0)[0]
            lab_in[fl_in] = 0.0
            lab_in[fl_in + n_in] = 1.0
        ld_in = DataLoader(PairSet(pack, rows_in, lab_in), batch_size=hp["batch"], shuffle=False,
                           collate_fn=lambda b: pair_collate(b, pack))
        ld_va = DataLoader(PairSet(pack, rows_va), batch_size=hp["batch"], shuffle=False,
                           collate_fn=lambda b: pair_collate(b, pack))

        model = StructV3(gnode_dim=pack["node_dim"], hp=hp, surf_fdim=pack["surf_fdim"],
                         e_extra=pack["edge_extra"]).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
        crit = nn.BCEWithLogitsLoss()
        rank = nn.MarginRankingLoss(margin=hp["margin"])
        dir_dev = (torch.as_tensor(dir_tr, dtype=torch.float32, device=DEV)
                   if flip_frac > 0 else None)

        best, best_state, patience = -1.0, None, 0
        for ep in range(hp["epochs"]):
            model.train()
            for b in ld_tr:
                b = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()}
                logit = model(b)
                loss = hp["w_bce"] * crit(logit, b["y"])
                L = logit.size(0) // 2
                if L >= 1 and logit.size(0) % 2 == 0:
                    tgt = (dir_dev[b["k_"][:L]] if dir_dev is not None
                           else torch.ones_like(logit[:L]))
                    loss = loss + hp["w_rank"] * rank(logit[:L], logit[L:], tgt)
                opt.zero_grad(); loss.backward(); opt.step()

            model.eval(); ps, ys = [], []
            with torch.no_grad():
                for b in ld_in:
                    b = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()}
                    ps.extend(torch.sigmoid(model(b)).cpu().numpy())
                    ys.extend(b["y"].cpu().numpy())
            ps, ys = np.array(ps), np.array(ys)
            L = len(ps) // 2
            if flip_frac > 0 and L > 0:
                hit = np.where(dir_in > 0, ps[:L] > ps[L:], ps[L:] > ps[:L])
                cur = float(hit.mean() + 0.5 * (ps[:L] == ps[L:]).mean())
            else:
                cur = pair_acc(ps[:L], ps[L:]) if L > 0 else 0.5
            edge = roc_auc_score(ys, ps) if len(np.unique(ys)) > 1 else 0.5
            keep = {"pair": cur, "hybrid": cur + 1e-3 * edge, "auroc": edge}[sel_mode]
            if keep > best + 1e-4:
                best, patience = keep, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= hp["patience"]:
                    break
        model.load_state_dict(best_state); model.eval()
        if save_dir:                      # 导出该折权重（网站推理用）
            os.makedirs(save_dir, exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in best_state.items()},
                        "hp": hp, "feat": feat, "seed": seed, "fold": fi,
                        "n_folds": n_folds, "n": n, "sel_score": float(best),
                        "node_dim": pack["node_dim"], "surf_fdim": pack["surf_fdim"],
                        "edge_extra": pack["edge_extra"]},
                       os.path.join(save_dir, "fold%d.pt" % fi))
        with torch.no_grad():
            ps = []
            for b in ld_va:
                b = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()}
                ps.extend(torch.sigmoid(model(b)).cpu().numpy())
        oof[rows_va] = np.array(ps)
        if verbose:
            print(f"  [{tag or feat}/s{seed}] fold {fi} sel={best:.4f} "
                  f"pair={pair_acc(oof[va_pair], oof[va_pair+n]):.4f} ({time.time()-t0:.0f}s)",
                  flush=True)

    sm, sw = oof[:n], oof[n:]
    lo, hi = boot_ci(sm, sw)
    pa = pair_acc(sm, sw)
    return dict(feat=feat, seed=seed, n_folds=n_folds, tag=tag or feat, hp=hp,
                sel_mode=sel_mode, in_frac=in_frac, flip_frac=flip_frac,
                pair_acc=pa, pair_acc_flipped=1.0 - pa,
                ci_lo=lo, ci_hi=hi, auroc=float(roc_auc_score(pack["lab"], oof)),
                antisym=float((sm + sw).mean()), elapsed=time.time() - t0), oof


# ------------------------------------------------------------------ 配置表
def cfg(feat, **hp):
    return dict(feat=feat, hp=hp)


CONFIGS = {
    # ---- A 特征阶梯（超参全部等于 v2gs）----
    "v3":          cfg("v3"),
    "v3_nores":    cfg("v3_nores"),
    "v3_nob62":    cfg("v3_nob62"),
    "v3_nopys":    cfg("v3_nopys"),
    "v3_noanchor": cfg("v3_noanchor"),
    "v3_nocont":   cfg("v3_nocont"),
    "v3_nopock":   cfg("v3_nopock"),
    "v3_nostruct": cfg("v3_nostruct"),
    "v3_nonew":    cfg("v3_nonew"),
    "v2gsref":     cfg("v2gsref"),
    # ---- B 参数阶梯（特征固定用 v3 全量）----
    "v3_p_h192":   cfg("v3", hidden=192),
    "v3_p_l5":     cfg("v3", layers=5),
    "v3_p_do3":    cfg("v3", dropout=0.3),
    "v3_p_lr1e3":  cfg("v3", lr=1e-3),
    "v3_p_bs64":   cfg("v3", batch=64),
    "v3_p_attn":   cfg("v3", attn=True),
    "v3_p_asym":   cfg("v3", readout="asym"),
    "v3_p_m6":     cfg("v3", margin=0.6, epochs=140, patience=20),
    "v3_p_nosurf": cfg("v3", use_surf=False),
    "v3_p_rank1":  cfg("v3", w_rank=1.0),
    "v3_p_ln":     cfg("v3", ln=True),
    "v3_p_lr2e4":  cfg("v3", lr=2e-4, epochs=140, patience=20),
    # ---- D 第二轮：纯结构派生物理量 ----
    "v3b":         cfg("v3b"),
    "v3b_nophys":  cfg("v3b_nophys"),
    "v3b_noexp":   cfg("v3b_noexp"),
    "v3b_noint":   cfg("v3b_noint"),
    "v3b_nobur":   cfg("v3b_nobur"),
    "v3b_nocont":  cfg("v3b_nocont"),
    "v3b_nores":   cfg("v3b_nores"),
    # 基于证据的组合：v3b 特征 + 去掉被证伪的表面分支 + batch 64（更快）
    "v3b_best":    cfg("v3b", use_surf=False, batch=64),
    # ---- E 第三轮：残基级物理量（v3c）----
    "v3c":         cfg("v3c"),
    "v3c_zonly":   cfg("v3c_zonly"),
    # ---- F 第三轮：身份族消融（两级）----
    "v3_noident":  cfg("v3_noident"),
    "v3_nochem":   cfg("v3_nochem"),
    # ---- G 第四轮：泄漏封堵 + 协议层方向对照 ----
    "v3_blk12":    cfg("v3_blk12"),
    "v3_blkL4":    cfg("v3_blkL4"),
    "v3_flipall":  cfg("v3", flip_frac=1.0),     # 方向整体翻转（期望 pair_acc ≈ 1-正常水平）
    "v3_randdir":  cfg("v3", flip_frac=0.5),     # 方向随机化阴性对照（期望 ≈ 0.50）
    # ---- H 第五轮：v4 缺陷回归（在 v3 管线上，成本是 v4 的 1/10）----
    "v3_d1":       cfg("v3_d1"),                 # 复现 v4 的 35:41 信息损失
    # ---- I 第六轮：去序列 / 只留结构 ----
    "v3_S1":       cfg("v3_S1"),
    "v3_S2":       cfg("v3_S2"),
    "v3_S3":       cfg("v3_S3"),
    # ---- C 组合（下面用 --set 覆盖，命名占位）----
    "v3_best":     cfg("v3"),
}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--tag", default="")
    ap.add_argument("--sel", default="hybrid", choices=["pair", "hybrid", "auroc"])
    ap.add_argument("--in-frac", type=float, default=0.15)
    ap.add_argument("--set", default="", help="覆盖超参，如 lr=1e-3,hidden=192")
    ap.add_argument("--flip-frac", type=float, default=0.0,
                    help="方向对照：随机翻转多少比例训练对的标签方向（0.5=阴性对照）")
    a = ap.parse_args()

    c = CONFIGS[a.config]
    hp = dict(c["hp"])
    if a.epochs:
        hp["epochs"] = a.epochs
    for kv in [x for x in a.set.split(",") if x.strip()]:
        k, v = kv.split("=")
        cur = hp.get(k, HP_DEFAULT.get(k))
        if isinstance(cur, bool):
            hp[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int) and not isinstance(cur, bool):
            hp[k] = int(v)
        elif isinstance(cur, float):
            hp[k] = float(v)
        else:
            hp[k] = type(cur)(v) if cur is not None else v
    tag = a.tag or a.config
    seeds = [int(x) for x in a.seeds.split(",")]
    fl = float(hp.pop("flip_frac", 0.0))          # 配置表里带的 flip_frac
    if a.flip_frac:                                # 命令行优先
        fl = a.flip_frac

    all_res, oofs = [], {}
    for s in seeds:
        r, oof = run(c["feat"], seed=s, n_folds=a.folds, tag=tag, sel_mode=a.sel,
                     in_frac=a.in_frac, hp=hp, flip_frac=fl)
        all_res.append(r); oofs[s] = oof
        print(json.dumps({k: v for k, v in r.items() if k != "hp"}, ensure_ascii=False),
              flush=True)

    outp = os.path.join(CB, f"struct_v3_{tag}_f{a.folds}.json")
    np.savez(outp.replace(".json", ".npz"), **{f"seed{k}": v for k, v in oofs.items()})
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print("saved:", outp, flush=True)
