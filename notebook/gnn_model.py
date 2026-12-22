import os, sys, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool, BatchNorm

from Bio.PDB import PDBParser, NeighborSearch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, roc_curve, precision_recall_curve)
import matplotlib.pyplot as plt

import config

np.random.seed(42)
torch.manual_seed(42)

CSV_PATH   = config.INPUT_CSV
PDB_DIR    = config.PDB_DIR
ELEMENT_MAP = {'C':0,'N':1,'O':2,'S':3,'P':4,'FE':5,'ZN':6,'CA':7,'MG':8,'NA':9,'K':10,'CL':11,'OTHER':12}
POCKET_CUTOFF = 10.0
BOND_CUTOFF   = 2.0
CONTACT_CUTOFF = 5.0
MAX_ATOMS     = 300
ELEMENTS_SKIP = {'H','D'}

def parse_pocket(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('pdb', pdb_path)

    pep_atoms = []
    for model in structure:
        for chain in model:
            if chain.get_id() == 'B':
                for res in chain:
                    for atom in res:
                        if atom.element.strip().upper() in ELEMENTS_SKIP:
                            continue
                        pep_atoms.append({
                            'coord': atom.get_vector().get_array(),
                            'element': atom.element.strip().upper(),
                            'bfactor': atom.get_bfactor(),
                            'chain': 'B',
                            'resname': res.get_resname(),
                            'resid': res.get_id()[1],
                        })

    if len(pep_atoms) == 0:
        return []

    pep_coords = np.array([a['coord'] for a in pep_atoms])
    center = pep_coords.mean(axis=0)

    pocket_atoms = list(pep_atoms)

    all_atoms = [atom for model in structure for chain in model for res in chain for atom in res
                         if atom.element.strip().upper() not in ELEMENTS_SKIP]
    ns = NeighborSearch(all_atoms)

    nearby = ns.search(center, POCKET_CUTOFF, level='A')
    seen = set()
    for atom in nearby:
        aid = id(atom)
        if aid in seen:
            continue
        seen.add(aid)
        chain = atom.get_parent().get_parent()
        res = atom.get_parent()
        pocket_atoms.append({
            'coord': atom.get_vector().get_array(),
            'element': atom.element.strip().upper(),
            'bfactor': atom.get_bfactor(),
            'chain': chain.get_id(),
            'resname': res.get_resname(),
            'resid': res.get_id()[1],
        })

    return pocket_atoms

def build_graph(atoms, label):
    n = len(atoms)
    if n > MAX_ATOMS:
        idx = np.random.choice(n, MAX_ATOMS, replace=False)
        atoms = [atoms[i] for i in idx]
        n = MAX_ATOMS
    if n < 5:
        return None

    coords = np.array([a['coord'] for a in atoms])

    x = np.zeros((n, 9), dtype=np.float32)
    for i, a in enumerate(atoms):
        elem = a['element']
        x[i, 0] = ELEMENT_MAP.get(elem, 12)
        x[i, 1:4] = a['coord'] / 50.0
        x[i, 4] = a['bfactor'] / 100.0
        x[i, 5] = 1.0 if a['chain'] == 'A' else 0.0
        x[i, 6] = 1.0 if a['chain'] == 'B' else 0.0
        x[i, 7] = 1.0 if elem == 'C' else 0.0
        x[i, 8] = 1.0 if elem in ('N','O') else 0.0

    edges = []
    for i in range(n):
        for j in range(i+1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            if d < CONTACT_CUTOFF:
                edges.append([i, j])
                edges.append([j, i])

    if len(edges) == 0:
        from scipy.spatial import KDTree
        tree = KDTree(coords)
        pairs = tree.query_pairs(r=5.0)
        for i, j in pairs:
            edges.append([i, j])
            edges.append([j, i])
        if len(edges) == 0:
            for i in range(n-1):
                edges.append([i, i+1])
                edges.append([i+1, i])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    data = Data(x=torch.tensor(x, dtype=torch.float), edge_index=edge_index, y=torch.tensor([label], dtype=torch.long))
    return data

CACHE_PATH   = config.GRAPH_CACHE

def load_dataset():
    if os.path.exists(CACHE_PATH):
        print("Loading cached graphs...", flush=True)
        cache = torch.load(CACHE_PATH, weights_only=False)
        return cache['graphs'], cache['labels']

    df = pd.read_csv(CSV_PATH)
    ids = df['ID'].values
    graphs, labels = [], []

    for i, mid in enumerate(ids):
        for suffix, label in [('_mut_relaxed.pdb', 1), ('_wt_relaxed.pdb', 0)]:
            fpath = os.path.join(PDB_DIR, f"{mid}{suffix}")
            if os.path.exists(fpath):
                atoms = parse_pocket(fpath)
                g = build_graph(atoms, label)
                if g is not None:
                    graphs.append(g)
                    labels.append(label)

        if (i+1) % 100 == 0:
            print(f"  {i+1}/{len(ids)} done ({len(graphs)} graphs)...", flush=True)

    torch.save({'graphs': graphs, 'labels': np.array(labels)}, CACHE_PATH)
    print("Cache saved.", flush=True)
    return graphs, np.array(labels)

class GNN(nn.Module):
    def __init__(self, in_ch=9, hidden=128, heads=4, dropout=0.3):
        super().__init__()
        self.conv1 = GATConv(in_ch, hidden, heads=heads, dropout=dropout)
        self.bn1   = BatchNorm(hidden * heads)
        self.conv2 = GATConv(hidden*heads, hidden, heads=2, dropout=dropout)
        self.bn2   = BatchNorm(hidden * 2)
        self.conv3 = GCNConv(hidden*2, hidden)
        self.bn3   = BatchNorm(hidden)
        self.conv4 = GCNConv(hidden, hidden//2)
        self.bn4   = BatchNorm(hidden//2)

        self.fc1 = nn.Linear(hidden*2 + hidden//2, hidden)
        self.fc2 = nn.Linear(hidden, 64)
        self.fc3 = nn.Linear(64, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, data):
        x, ei, b = data.x, data.edge_index, data.batch
        x = F.elu(self.bn1(self.conv1(x, ei)))
        x = self.drop(x)
        x = F.elu(self.bn2(self.conv2(x, ei)))
        x = self.drop(x)
        x3 = F.elu(self.bn3(self.conv3(x, ei)))
        x = self.drop(x3)
        x4 = F.elu(self.bn4(self.conv4(x3, ei)))

        g = torch.cat([global_mean_pool(x3,b), global_max_pool(x3,b), global_mean_pool(x4,b)], 1)
        g = self.drop(F.relu(self.fc1(g)))
        g = self.drop(F.relu(self.fc2(g)))
        return self.fc3(g).squeeze(-1)

def train_epoch(model, loader, opt, crit):
    model.train()
    tot = 0
    for d in loader:
        d = d.to(device)
        opt.zero_grad()
        out = model(d)
        loss = crit(out, d.y.float())
        loss.backward()
        opt.step()
        tot += loss.item() * d.num_graphs
    return tot / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ps, ls = [], []
    for d in loader:
        d = d.to(device)
        ps.append(torch.sigmoid(model(d)).cpu().numpy())
        ls.append(d.y.cpu().numpy())
    return np.concatenate(ps), np.concatenate(ls)

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    t0 = time.time()
    graphs, labels = load_dataset()
    print(f"Loaded {len(graphs)} graphs (mut={sum(labels==1)}, wt={sum(labels==0)}) in {time.time()-t0:.1f}s")

    X_tr, X_te, y_tr, y_te = train_test_split(graphs, labels, test_size=0.2, random_state=42, stratify=labels)
    tr_loader = DataLoader(X_tr, batch_size=16, shuffle=True)
    te_loader = DataLoader(X_te, batch_size=16, shuffle=False)

    model = GNN(in_ch=9, hidden=64, heads=4, dropout=0.3).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"Model params: {nparams}")

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-6)
    crit = nn.BCEWithLogitsLoss()

    best_auc = 0
    patience = 0

    print("\nTraining...")
    for epoch in range(120):
        loss = train_epoch(model, tr_loader, opt, crit)
        sched.step()
        preds, labs = evaluate(model, te_loader)
        try: auc = roc_auc_score(labs, preds)
        except: auc = 0.5
        if auc > best_auc:
            best_auc = auc
            patience = 0
            torch.save(model.state_dict(), os.path.join(config.DATA_ROOT, "gnn_best.pt"))
        else:
            patience += 1
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1:3d} | Loss {loss:.4f} | AUC {auc:.4f} | Best {best_auc:.4f} | LR {opt.param_groups[0]['lr']:.6f}", flush=True)
        if patience >= 20:
            print(f"  Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(os.path.join(config.DATA_ROOT, "gnn_best.pt"), weights_only=True))
    preds, labs = evaluate(model, te_loader)

    try: auc_roc = roc_auc_score(labs, preds)
    except: auc_roc = 0.5
    try: auc_pr = average_precision_score(labs, preds)
    except: auc_pr = 0.5
    binary = (preds > 0.5).astype(int)
    acc  = accuracy_score(labs, binary)
    prec = precision_score(labs, binary, zero_division=0)
    rec  = recall_score(labs, binary, zero_division=0)
    f1   = f1_score(labs, binary, zero_division=0)

    print(f"\n{'='*60}")
    print(f"GNN RESULTS")
    print(f"{'='*60}")
    print(f"  AUC-ROC:    {auc_roc:.4f}")
    print(f"  AUC-PR:     {auc_pr:.4f}")
    print(f"  Accuracy:   {acc:.4f}")
    print(f"  Precision:  {prec:.4f}")
    print(f"  Recall:     {rec:.4f}")
    print(f"  F1:         {f1:.4f}")

    fpr, tpr, _ = roc_curve(labs, preds)
    pr_r, pr_p, _ = precision_recall_curve(labs, preds)
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    axes[0].plot(fpr,tpr,'b-',lw=2,label=f'GNN (AUC={auc_roc:.4f})')
    axes[0].plot([0,1],[0,1],'k--',alpha=0.5)
    axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
    axes[0].set_title('ROC'); axes[0].legend(); axes[0].grid(True,alpha=0.3)
    axes[1].plot(pr_r,pr_p,'r-',lw=2,label=f'GNN (AP={auc_pr:.4f})')
    axes[1].axhline(y=labs.mean(),color='k',ls='--',alpha=0.5,label=f'Base={labs.mean():.2f}')
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
    axes[1].set_title('PR'); axes[1].legend(); axes[1].grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.DATA_ROOT, "gnn_roc_pr.png"), dpi=150, bbox_inches='tight')
    print(f"\nSaved: gnn_roc_pr.png")
    print("Done!")
