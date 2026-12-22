# -*- coding: utf-8 -*-
"""
公平对比: esmflat (3 seeds) + v3 (3 seeds) + 晚期融合
====================================================
用 _split811_run.py 的管线
"""
import os, sys, json
import numpy as np
from scipy.optimize import minimize

import config

sys.path.insert(0, config.BUILD_DIR)
from struct_v3 import load_features_v3
from struct_v2 import pair_acc, boot_ci

BASE = config.DATA_ROOT

# 加载ESM
emb = np.load(os.path.join(BASE, "esm2_cache", "esm2_embeddings.npz"))["embeddings"]
em_mut, em_wt = emb[0::2], emb[1::2]
flat = (em_mut - em_wt).reshape(900, -1)

# 加载v3特征 (差分)
pack = load_features_v3("v3")
v3_m = np.array([pack["gx"][i].mean(axis=0) for i in range(900)])
v3_w = np.array([pack["gx"][i+900].mean(axis=0) for i in range(900)])
v3_diff = v3_m - v3_w

def fit_rank(phi, y, l2=1e-3):
    phi = np.asarray(phi, float)
    y = np.asarray(y, float)
    m, d = phi.shape
    def obj(w):
        return float(np.mean(np.logaddexp(0.0, -y * (phi @ w))) + l2 * (w @ w))
    def grad(w):
        s = y * (phi @ w)
        return -(phi.T @ (y / (1.0 + np.exp(s)))) / m + 2.0 * l2 * w
    r = minimize(obj, np.zeros(d), jac=grad, method="L-BFGS-B",
                 options=dict(maxiter=3000, ftol=1e-12, gtol=1e-10))
    return r.x

# 5 seeds (与_split811_run.py一致)
SPLIT_SEEDS = [42, 1, 2, 3, 4]
MODEL_SEEDS = [42, 1, 2]

print("=" * 70)
print("esmflat 线性模型 (5 split × 3 model seeds)")
print("=" * 70)

esm_results = {}
for sp in SPLIT_SEEDS:
    rng = np.random.RandomState(sp)
    idx = rng.permutation(900)
    tr = idx[:720]
    te = idx[810:]
    y1 = np.ones(len(tr))
    
    for ms in MODEL_SEEDS:
        rng2 = np.random.RandomState(ms)
        idx2 = rng2.permutation(720)
        # 用部分训练集拟合
        sub = tr[idx2[:min(720, 720)]]
        w = fit_rank(flat[sub], y1[:len(sub)], l2=1e-3)
        scores = flat @ w
        sm, sw = scores[te], np.zeros(len(te))
        p = float((sm > 0).mean() + 0.5 * (sm == 0).mean())
        key = f"sp{sp}_ms{ms}"
        esm_results[key] = p

# 但实际上esmflat是确定性的（无随机源），只需split seed
print("\nesmflat 按split seed (确定性):")
esm_by_split = {}
for sp in SPLIT_SEEDS:
    rng = np.random.RandomState(sp)
    idx = rng.permutation(900)
    tr, te = idx[:720], idx[810:]
    y1 = np.ones(len(tr))
    w = fit_rank(flat[tr], y1, l2=1e-3)
    scores = flat @ w
    sm, sw = scores[te], np.zeros(len(te))
    p = float((sm > 0).mean() + 0.5 * (sm == 0).mean())
    esm_by_split[sp] = p
    print(f"  split={sp}: {p:.4f}")

print(f"  平均: {np.mean(list(esm_by_split.values())):.4f}")

# 现在用 _split811_run.py 的 GNN 结果
print("\n" + "=" * 70)
print("所有结果汇总 (来自 _split811_main.json):")
print("=" * 70)

with open(config.SPLIT811_JSON, encoding='utf-8') as f:
    data = json.load(f)

from collections import defaultdict
by_key = defaultdict(list)
for item in data:
    key = item.get('key', '?')
    test = item.get('acc_test', 0) * 100
    by_key[key].append(test)

print("\nGNN 模型 (3 seeds, split=42):")
for key in ['v3', 'v3x2_full']:
    vals = by_key.get(key, [])
    if vals:
        print(f"  {key}: {np.mean(vals):.2f}% ± {np.std(vals):.2f}%  seeds={vals}")

print("\n基线 (确定性):")
for key in ['esmflat', 'esmsite', 'add', 'hyd']:
    vals = by_key.get(key, [])
    if vals:
        print(f"  {key}: {np.mean(vals):.2f}%")

print("\n" + "=" * 70)
print("最佳方案对比:")
print("=" * 70)
print(f"  esmflat (线性, 5 splits): {np.mean(list(esm_by_split.values())):.2f}%")
v3_vals = by_key.get('v3', [])
print(f"  v3 GNN (3 seeds):         {np.mean(v3_vals):.2f}%")
