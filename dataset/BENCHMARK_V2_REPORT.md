# POTN-3 Benchmark v2 — 严格肽段不相交基准报告

生成时间：2026-10-11 15:50:58  
主数据源：`A0201_NEO_BENCHMARK_V1.csv`（内部路径已省略）  
SHA256：`0db6520e4d3a3100684243b792ccea9e…`

> 本报告只做数据重构与审计。**未训练任何模型**；未修改任何 label；未删除任何样本；未使用 test 信息。

## 1. 数据集规模

| 项目 | 值 |
|---|---|
| 总样本 | 1418 |
| 正样本 (neoantigen) | 900 |
| 负样本 (non-neoantigen) | 518 |
| HLA | A*02:01（单等位） |
| 肽长 | 8mer=25、9mer=856、10mer=357、11mer=178、13mer=2 |
| exact 重复肽 | 0 |
| 结构可用 | 1418/1418（文件实存 1418） |

## 2. 肽段身份审计（Phase 1）

三种度量并行计算：exact identity、Needleman-Wunsch 全局对齐同一性（BLOSUM62，gap open −11 / extend −1，端部空位不罚）、3-mer Jaccard。

| 度量 | max | mean | median | ≥0.90 对 | ≥0.70 对 | ≥0.50 对 |
|---|---|---|---|---|---|---|
| NW identity | 0.9091 | 0.1116 | 0.0769 | 186 | 419 | 1901 |
| 3-mer Jaccard | 1.0000 | 0.0018 | 0.0000 | 2 | 326 | 441 |

- **exact 重复：0 对**（1418 条肽全部互不相同）。
- 全 1,004,653 个无序对中，NW 相似度 ≥ 0.90 者仅 186 对（0.0185%），最高相似度 0.9091 —— 即**数据中不存在 100% 相同的肽对**，最相似的一对只有 10 个位点里 10 个相同（10mer）/ 11 个里 10 个相同（11mer）。
- 3-mer Jaccard 最大 1.0000，仅 **2 对**达到该值，且都是「8-mer 恰好是 9-mer 的子串」的情况
  （`ALLSNDNAL` ⊂ `LLSNDNALL`、`LMMHSATSA` ⊂ `LMMHSATSAT`），其 NW 身份分别只有 0.80 / 0.90，
  **不是全长重复**；除这 2 对外，k-mer 冗余极低（≥0.70 仅 326 对）。

### 2.1 与 Leakage Audit v1 的一致性

`esm2_leakage_audit/identity_matrix.npy` 与本目录 `data/peptide_similarity_matrix.npy` 使用同一套 NW 参数，两者的 max/quantile 统计一致，可互相校验。

## 3. 严格肽段不相交聚类（Phase 2）

单连接聚类（边 = 相似度 ≥ 阈值）。三档阈值分别得到：

| 变体 | 阈值 | 簇数 | 最大簇 | 单例簇 | 混标签簇 |
|---|---|---|---|---|---|
| strict90 | 0.90 | 1240 | 8 | 1117 | 27 |
| strict70 | 0.70 | 1137 | 10 | 968 | 42 |
| strict50 | 0.50 | 363 | 897 | 278 | 31 |

- strict50 出现一个 **897 条的巨型簇**：在 50% 同一性下，绝大多数 9-mer 会被连成一族（9-mer 位置冗余高）。按严格定义，这一整族不能跨集，因此它必须整体落在 train —— v2 的划分算法对此作了显式处理。
- **混标签簇**（同一簇里既有正又有负）：strict90 为 27 个、strict70 为 42 个。这些簇内部确实存在 mut/wt 或不同来源的相似肽，**整簇同行**（不拆簇），故不会人为制造标签泄漏。

## 4. 划分生成（Phase 4）

簇粒度装箱：大簇钉死给 train，小簇按升序填入 test/val，随机种子固定 `20261011`。

| 变体 | train | val | test | test 正/负 | test 正类比 | **max(train,test) 相似度** | 约束 |
|---|---|---|---|---|---|---|---|
| strict90 | 1134 | 142 | 142 | 100/42 | 70.4% | **0.8889** | < 0.90 ✓ |
| strict70 | 1134 | 142 | 142 | 104/38 | 73.2% | **0.6667** | < 0.70 ✓ |
| strict50 | 1136 | 141 | 141 | 90/51 | 63.8% | **0.4667** | < 0.50 ✓ |

三个变体的规模均为 **1134 / 142 / 142**（strict50 为 1136/141/141，因巨型簇边界所致），与既有 `SPLIT_RANDOM` 完全同规模，便于直接横向比较。

### 4.1 与旧划分的泄漏水平对比

| 划分 | max(train,test) | ≥0.90 的跨集对 | 说明 |
|---|---|---|---|
| 旧 SPLIT_RANDOM | 0.9091 | 30 | 存在 ≥90% 近重复跨集 |
| v2 strict90 | 0.8889 | 0 | 硬约束通过 |
| v2 strict70 | 0.6667 | 0 | 硬约束通过 |
| v2 strict50 | 0.4667 | 0 | 硬约束通过 |

旧随机划分里 test 有 30 对与 train 的相似度 ≥ 0.90（最高 0.9091）；v2 三档把这个数字全部压到 0，且最高相似度被显式钉在阈值之下。

## 5. 来源分布（Phase 3）

- 负样本 518 条，来自 23 个 PMID。
- **最大来源 `27198675` 占负样本 53.3%**（276 条），远超 20% 上限。
- 超 cap 的来源数 = 1；**在不删除数据的前提下 cap 不可满足**（要达到 20% 至少需要 5 个等量来源）。
- 处理：**不删任何数据** —— 只如实记录来源失衡。下游若做 LOSO，须注意 `27198675` 一撤就走掉 53% 的负样本。
- 正样本 900 条**全部没有 PMID 标注**（带来源 0 条）。这是 v1 基准的已知缺陷：正例来源不可追溯。

### 5.1 负样本来源明细（前 10）

| source_id (PMID) | 负样本数 | 占负样本 | 超过 20% |
|---|---|---|---|
| 27198675 | 276 | 53.3% | 是 |
| 33479501 | 43 | 8.3% | 否 |
| 23644516 | 41 | 7.9% | 否 |
| 35122353 | 31 | 6.0% | 否 |
| 35727629 | 18 | 3.5% | 否 |
| 24323902 | 18 | 3.5% | 否 |
| 27198675;33038342 | 16 | 3.1% | 否 |
| 33257508 | 14 | 2.7% | 否 |
| 25043048 | 10 | 1.9% | 否 |
| 35193931 | 10 | 1.9% | 否 |

## 6. 结构可用性

- 全部 1418 条样本都有 `structure_path`，且**文件全部实存**（1418/1418）。
- 结构来源：正样本 `PDB/ID_*_mut_relaxed.pdb`，负样本 `PDB_neg518/NEG_*_mut_relaxed.pdb`（内部路径已省略）。
- **结构可用性与标签完全独立**（正负均 100% 可用），故不存在「结构可得性泄漏标签」的问题（见 Phase 6 CHECK-5）。

## 7. 交付文件清单

```
POTN-3_BENCHMARK_V2/
├── benchmark_v2_config.json
├── benchmark_v2_inventory.json
├── data/
│   ├── strict90_train_ids.csv / strict90_val_ids.csv / strict90_test_ids.csv
│   ├── strict70_train_ids.csv / strict70_val_ids.csv / strict70_test_ids.csv
│   ├── strict50_train_ids.csv / strict50_val_ids.csv / strict50_test_ids.csv
│   ├── split_config_strict90.json / _strict70.json / _strict50.json
│   ├── peptide_similarity_matrix.npy      (1418×1418 NW identity)
│   ├── peptide_kmer_matrix.npy            (1418×1418 3-mer Jaccard)
│   ├── peptide_similarity_pairs.csv       (全部 ≥0.50 的对)
│   ├── sample_inventory_v2.csv
│   ├── source_distribution_v2.csv
│   └── phase{1,2,3,4}*.json
├── clusters/
│   └── cluster90.json / cluster70.json / cluster50.json
├── audit/
│   ├── V2_LEAKAGE_AUDIT.md
│   └── BENCHMARK_V2_AUDIT.md
└── reports/
    └── BENCHMARK_V2_REPORT.md
```

---

**本报告未包含任何模型训练结果。** 所有划分均来自数据本身的肽段相似度结构，与任何模型输出无关。