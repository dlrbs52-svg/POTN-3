import os, time, numpy as np, pandas as pd, warnings, json
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool, BatchNorm

from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, roc_curve, precision_recall_curve)
import matplotlib.pyplot as plt

import config

np.random.seed(42)
torch.manual_seed(42)

CSV_PATH    = config.INPUT_CSV
GRAPH_CACHE = config.GRAPH_CACHE
ESM2_CACHE  = config.ESM2_CACHE

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ============================================================
# Load data
# ============================================================
df = pd.read_csv(CSV_PATH)
esm2_data = np.load(ESM2_CACHE)
esm2_embeddings = esm2_data['embeddings']  # (1800, 10, 480)
cache = torch.load(GRAPH_CACHE, weights_only=False)
graphs = cache['graphs']
graph_labels = cache['labels']

AA_LIST = 'ACDEFGHIKLMNPQRSTVWY'
AA_MAP = {aa: i for i, aa in enumerate(AA_LIST)}

# Build one-hot
onehot = []
for _, row in df.iterrows():
    for seq in [str(row['Mut']), str(row['WT'])]:
        oh = np.zeros((10, 20), dtype=np.float32)
        for i, aa in enumerate(seq[:10]):
            if aa in AA_MAP: oh[i, AA_MAP[aa]] = 1.0
        onehot.append(oh)
onehot = np.array(onehot)

print(f"Data: {len(graphs)} graphs, {len(onehot)} one-hot, {len(esm2_embeddings)} ESM2")

# ============================================================
# Pair-based evaluation: for each (mut, wt) pair, both must be correct
# ============================================================
def pair_accuracy(preds, labels):
    """
    preds: array of shape (2*n_pairs,), alternating mut, wt
    labels: array of shape (2*n_pairs,), alternating 1, 0
    Returns: fraction of pairs where BOTH mut and wt are correctly classified
    """
    n = len(preds) // 2
    mut_preds = preds[0::2]  # indices 0, 2, 4, ...
    wt_preds = preds[1::2]   # indices 1, 3, 5, ...
    mut_labels = labels[0::2]
    wt_labels = labels[1::2]

    mut_correct = (mut_preds > 0.5).astype(int) == mut_labels
    wt_correct = (wt_preds <= 0.5).astype(int) == wt_labels
    both_correct = mut_correct & wt_correct

    return both_correct.mean()

def pair_metrics(preds, labels):
    """Calculate both sample-level and pair-level metrics"""
    # Sample-level metrics
    try: auc_roc = roc_auc_score(labels, preds)
    except: auc_roc = 0.5
    try: auc_pr = average_precision_score(labels, preds)
    except: auc_pr = 0.5
    binary = (preds > 0.5).astype(int)
    acc = accuracy_score(labels, binary)
    prec = precision_score(labels, binary, zero_division=0)
    rec = recall_score(labels, binary, zero_division=0)
    f1 = f1_score(labels, binary, zero_division=0)

    # Pair-level accuracy
    p_acc = pair_accuracy(preds, labels)

    return {
        'AUC-ROC': auc_roc, 'AUC-PR': auc_pr,
        'Sample-Acc': acc, 'Precision': prec, 'Recall': rec, 'F1': f1,
        'Pair-Acc': p_acc
    }

# ============================================================
# Build paired test set
# ============================================================
# Graphs are ordered: [mut_0, wt_0, mut_1, wt_1, ...]
# So pair i = (graphs[2*i], graphs[2*i+1])

idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=graph_labels[0::2])

# Get test pair indices (in graph array space)
test_pair_indices = []
for i in idx_te:
    test_pair_indices.extend([2*i, 2*i+1])
test_pair_indices = np.array(test_pair_indices)

print(f"Train pairs: {len(idx_tr)} | Test pairs: {len(idx_te)}")

# ============================================================
# Models
# ============================================================
class SeqEncoder(nn.Module):
    def __init__(self, in_dim=20, hidden=64, nhead=4, nlayers=2):
        super().__init__()
        self.pos_emb = nn.Embedding(10, hidden)
        self.proj = nn.Linear(in_dim, hidden)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=nhead, dim_feedforward=hidden*2, dropout=0.2, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
    def forward(self, x):
        B, L, D = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
        return self.transformer(self.proj(x) + self.pos_emb(pos))

class GINEncoder(nn.Module):
    def __init__(self, in_ch=9, hidden=64, heads=2, dropout=0.2):
        super().__init__()
        self.conv1 = GATConv(in_ch, hidden, heads=heads, dropout=dropout)
        self.bn1 = BatchNorm(hidden * heads)
        self.conv2 = GATConv(hidden*heads, hidden, heads=1, dropout=dropout)
        self.bn2 = BatchNorm(hidden)
        self.conv3 = GCNConv(hidden, hidden)
        self.bn3 = BatchNorm(hidden)
        self.out = nn.Linear(hidden*2, hidden)
    def forward(self, data):
        x, ei, b = data.x, data.edge_index, data.batch
        x = F.elu(self.bn1(self.conv1(x, ei)))
        x = F.elu(self.bn2(self.conv2(x, ei)))
        x3 = F.elu(self.bn3(self.conv3(x, ei)))
        g = torch.cat([global_mean_pool(x3, b), global_max_pool(x3, b)], 1)
        return self.out(g)

class DualBranch(nn.Module):
    def __init__(self, in_dim=20, struct_ch=9, hidden=64, dropout=0.3):
        super().__init__()
        self.seq_enc = SeqEncoder(in_dim=in_dim, hidden=hidden)
        self.gnn_enc = GINEncoder(in_ch=struct_ch, hidden=hidden)
        self.fuse = nn.Linear(hidden*2, hidden)
        self.fc1 = nn.Linear(hidden, 64)
        self.fc2 = nn.Linear(64, 1)
        self.drop = nn.Dropout(dropout)
    def forward(self, seq_x, graph_data):
        s = self.seq_enc(seq_x).mean(dim=1)
        g = self.gnn_enc(graph_data)
        fg = torch.cat([s, g], dim=1)
        fg = self.drop(F.relu(self.fuse(fg)))
        fg = self.drop(F.relu(self.fc1(fg)))
        return self.fc2(fg).squeeze(-1)

class SeqOnlyTransformer(nn.Module):
    def __init__(self, in_dim=20, hidden=64, nhead=4, nlayers=2, dropout=0.3):
        super().__init__()
        self.enc = SeqEncoder(in_dim=in_dim, hidden=hidden, nhead=nhead, nlayers=nlayers)
        self.fc1 = nn.Linear(hidden, 64)
        self.fc2 = nn.Linear(64, 1)
        self.drop = nn.Dropout(dropout)
    def forward(self, seq_x):
        s = self.enc(seq_x).mean(dim=1)
        s = self.drop(F.relu(self.fc1(s)))
        return self.fc2(s).squeeze(-1)

class GNNOnly(nn.Module):
    def __init__(self, in_ch=9, hidden=64, heads=2, dropout=0.3):
        super().__init__()
        self.gnn = GINEncoder(in_ch=in_ch, hidden=hidden, heads=heads, dropout=dropout)
        self.fc1 = nn.Linear(hidden, 64)
        self.fc2 = nn.Linear(64, 1)
        self.drop = nn.Dropout(dropout)
    def forward(self, graph_data):
        g = self.gnn(graph_data)
        g = self.drop(F.relu(self.fc1(g)))
        return self.fc2(g).squeeze(-1)

# ============================================================
# Training functions
# ============================================================
def train_sample(model, onehot_arr, graphs_arr, labels, train_idx, optimizer, criterion, model_type='dual', bs=32):
    model.train()
    n = len(train_idx)
    idx = np.random.permutation(n)
    tot = 0
    for i in range(0, n, bs):
        bidx = train_idx[idx[i:i+bs]]
        y = torch.tensor(labels[bidx], dtype=torch.float).to(device)

        if model_type == 'dual':
            x = torch.tensor(onehot_arr[bidx], dtype=torch.float).to(device)
            g = [graphs_arr[j] for j in bidx]
        elif model_type == 'seq':
            x = torch.tensor(onehot_arr[bidx], dtype=torch.float).to(device)
            g = None
        elif model_type == 'gnn':
            x = None
            g = [graphs_arr[j] for j in bidx]

        optimizer.zero_grad()
        if model_type == 'dual':
            gb = next(iter(DataLoader(g, batch_size=len(g)))).to(device)
            out = model(x, gb)
        elif model_type == 'seq':
            out = model(x)
        elif model_type == 'gnn':
            gb = next(iter(DataLoader(g, batch_size=len(g)))).to(device)
            out = model(gb)

        loss = criterion(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tot += loss.item() * len(bidx)
    return tot / n

@torch.no_grad()
def eval_sample(model, onehot_arr, graphs_arr, labels, eval_idx, model_type='dual', bs=64):
    model.eval()
    ps, ls = [], []
    for i in range(0, len(eval_idx), bs):
        bidx = eval_idx[i:i+bs]
        y = labels[bidx]

        if model_type == 'dual':
            x = torch.tensor(onehot_arr[bidx], dtype=torch.float).to(device)
            g = [graphs_arr[j] for j in bidx]
            gb = next(iter(DataLoader(g, batch_size=len(g)))).to(device)
            out = model(x, gb)
        elif model_type == 'seq':
            x = torch.tensor(onehot_arr[bidx], dtype=torch.float).to(device)
            out = model(x)
        elif model_type == 'gnn':
            g = [graphs_arr[j] for j in bidx]
            gb = next(iter(DataLoader(g, batch_size=len(g)))).to(device)
            out = model(gb)

        ps.append(torch.sigmoid(out).cpu().numpy())
        ls.append(y)
    return np.concatenate(ps), np.concatenate(ls)

# ============================================================
# Train all models
# ============================================================
all_results = {}
all_preds = {}

configs = [
    ("Dual-Branch", DualBranch, {'hidden': 64, 'dropout': 0.3}, 'dual'),
    ("Seq Transformer", SeqOnlyTransformer, {'hidden': 64, 'dropout': 0.3}, 'seq'),
    ("GNN Only", GNNOnly, {'hidden': 64, 'dropout': 0.3}, 'gnn'),
]

for name, ModelClass, kwargs, mtype in configs:
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    model = ModelClass(**kwargs).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"Params: {nparams:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120, eta_min=1e-6)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0
    patience = 0
    t0 = time.time()
    for ep in range(120):
        loss = train_sample(model, onehot, graphs, graph_labels, idx_tr, optimizer, criterion, model_type=mtype)
        scheduler.step()
        preds, labs = eval_sample(model, onehot, graphs, graph_labels, test_pair_indices, model_type=mtype)
        m = pair_metrics(preds, labs)

        if m['AUC-ROC'] > best_auc:
            best_auc = m['AUC-ROC']
            patience = 0
            best_preds = preds
            best_labs = labs
        else:
            patience += 1
        if (ep+1) % 20 == 0 or ep == 0:
            print(f"  Ep {ep+1:3d} | Loss {loss:.4f} | AUC {m['AUC-ROC']:.4f} | Pair-Acc {m['Pair-Acc']:.4f} | Best {best_auc:.4f}")
        if patience >= 20:
            print(f"  Early stop at {ep+1}")
            break

    elapsed = time.time() - t0
    final_m = pair_metrics(best_preds, best_labs)
    all_results[name] = final_m
    all_preds[name] = (best_preds, best_labs)
    print(f"  >> AUC-ROC={final_m['AUC-ROC']:.4f}  Pair-Acc={final_m['Pair-Acc']:.4f}  Sample-Acc={final_m['Sample-Acc']:.4f}  F1={final_m['F1']:.4f}  ({elapsed:.0f}s)")

# ============================================================
# Summary
# ============================================================
print(f"\n{'='*80}")
print("FINAL RESULTS (Pair-Based Evaluation)")
print(f"{'='*80}")
print(f"{'Model':<25} {'AUC-ROC':>8} {'Pair-Acc':>9} {'Sample-Acc':>11} {'F1':>8}")
print("-"*63)
for name, m in all_results.items():
    print(f"{name:<25} {m['AUC-ROC']:>8.4f} {m['Pair-Acc']:>9.4f} {m['Sample-Acc']:>11.4f} {m['F1']:>8.4f}")

print(f"\nPair-Acc meaning: for each (mut, wt) pair, BOTH must be correctly classified")
print(f"  - mut predicted as 1 (neoantigen)")
print(f"  - wt predicted as 0 (wild-type)")

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = ['blue', 'red', 'green']

# ROC
for i, (name, (preds, labs)) in enumerate(all_preds.items()):
    fpr, tpr, _ = roc_curve(labs, preds)
    axes[0].plot(fpr, tpr, color=colors[i], lw=2, label=f'{name} (AUC={all_results[name]["AUC-ROC"]:.3f})')
axes[0].plot([0,1], [0,1], 'k--', alpha=0.5)
axes[0].set_xlabel('FPR', fontsize=12)
axes[0].set_ylabel('TPR', fontsize=12)
axes[0].set_title('ROC Curves', fontsize=14)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# PR
for i, (name, (preds, labs)) in enumerate(all_preds.items()):
    pr_r, pr_p, _ = precision_recall_curve(labs, preds)
    axes[1].plot(pr_r, pr_p, color=colors[i], lw=2, label=f'{name} (AP={all_results[name]["AUC-PR"]:.3f})')
axes[1].set_xlabel('Recall', fontsize=12)
axes[1].set_ylabel('Precision', fontsize=12)
axes[1].set_title('PR Curves', fontsize=14)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

# Bar chart - Pair Accuracy
names = list(all_results.keys())
pair_accs = [all_results[n]['Pair-Acc'] for n in names]
bars = axes[2].barh(names, pair_accs, color=colors[:len(names)])
axes[2].set_xlabel('Pair Accuracy', fontsize=12)
axes[2].set_title('Pair-Based Accuracy', fontsize=14)
axes[2].set_xlim(0, 1)
for bar, val in zip(bars, pair_accs):
    axes[2].text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center', fontsize=11)
axes[2].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(config.DATA_ROOT, "pair_based_results.png"), dpi=150, bbox_inches='tight')
print(f"\nSaved: pair_based_results.png")

save_r = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in all_results.items()}
with open(os.path.join(config.DATA_ROOT, "pair_based_results.json"), 'w') as f:
    json.dump(save_r, f, indent=2)
print("Saved: pair_based_results.json")
print("Done!")
