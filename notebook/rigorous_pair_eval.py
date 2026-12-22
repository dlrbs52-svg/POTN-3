"""
严格的5-fold CV配对准确率
每个fold内部：训练模型 + 优化阈值 + 测试
避免阈值过拟合
"""
import numpy as np, csv, json, os
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

import config

np.random.seed(42)

def load_csv():
    ids, wt_seqs, mut_seqs = [], [], []
    with open(config.INPUT_CSV) as f:
        for row in csv.DictReader(f):
            ids.append(row['ID'])
            wt_seqs.append(row['WT'])
            mut_seqs.append(row['Mut'])
    return ids, wt_seqs, mut_seqs

def load_binding_energies():
    energies = {}
    with open(config.BINDING_ENERGY) as f:
        for row in csv.DictReader(f):
            energies[row['ID']] = float(row['binding_energies'])
    return energies

def load_esm2():
    data = np.load(os.path.join(config.DATA_ROOT, 'esm2_cache', 'esm2_embeddings.npz'), allow_pickle=True)
    return data['embeddings'], data['labels'], data['ids']

def parse_pdb(pdb_path):
    atoms = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith('ATOM') or line.startswith('HETATM'):
                try:
                    atoms.append({
                        'name': line[12:16].strip(),
                        'chain': line[21],
                        'x': float(line[30:38].strip()),
                        'y': float(line[38:46].strip()),
                        'z': float(line[46:54].strip()),
                        'bfactor': float(line[60:66].strip()) if line[60:66].strip() else 0.0
                    })
                except:
                    continue
    return atoms

def compute_pdb_features(pdb_path):
    atoms = parse_pdb(pdb_path)
    if not atoms:
        return np.zeros(34, dtype=np.float32)
    feat = []
    pep_atoms = [a for a in atoms if a['chain'] == 'B']
    hla_atoms = [a for a in atoms if a['chain'] == 'A']
    if pep_atoms and hla_atoms:
        pep_coords = np.array([[a['x'], a['y'], a['z']] for a in pep_atoms])
        hla_coords = np.array([[a['x'], a['y'], a['z']] for a in hla_atoms])
        dists = np.sqrt(((pep_coords[:, None] - hla_coords[None, :]) ** 2).sum(axis=2))
        feat.extend([float(np.min(dists)), float(np.mean(dists)), float(np.median(dists)),
            float(np.std(dists)), float(np.max(dists)),
            int(np.sum(dists < 4.0)), int(np.sum(dists < 5.0)), int(np.sum(dists < 6.0)),
            float(np.sum(dists < 4.0) / dists.size), float(np.sum(dists < 5.0) / dists.size)])
    else:
        feat.extend([0]*10)
    bfactors = [a['bfactor'] for a in atoms]
    pep_bf = [a['bfactor'] for a in atoms if a['chain'] == 'B']
    hla_bf = [a['bfactor'] for a in atoms if a['chain'] == 'A']
    feat.extend([np.mean(bfactors), np.std(bfactors), np.mean(pep_bf), np.std(pep_bf), np.mean(hla_bf), np.std(hla_bf)])
    atom_names = [a['name'] for a in atoms]
    feat.extend([len([n for n in atom_names if n.startswith('N')]), len([n for n in atom_names if n.startswith('C')]),
                 len([n for n in atom_names if n.startswith('O')]), len([n for n in atom_names if n.startswith('S')])])
    pep_res = set((a['chain'], a['name']) for a in atoms if a['chain'] == 'B')
    hla_res = set((a['chain'], a['name']) for a in atoms if a['chain'] == 'A')
    feat.extend([len(pep_res), len(hla_res)])
    all_coords = np.array([[a['x'], a['y'], a['z']] for a in atoms])
    feat.extend(all_coords.mean(axis=0).tolist())
    feat.extend(all_coords.std(axis=0).tolist())
    pep_coords = np.array([[a['x'], a['y'], a['z']] for a in atoms if a['chain'] == 'B'])
    if len(pep_coords) > 0:
        feat.extend(pep_coords.mean(axis=0).tolist())
        feat.extend(pep_coords.std(axis=0).tolist())
    else:
        feat.extend([0]*6)
    return np.array(feat, dtype=np.float32)

AA_MAP = {aa: i for i, aa in enumerate('ACDEFGHIKLMNPQRSTVWY')}
AA_HYDRO = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,
            'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,
            'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
AA_CHARGE = {'R':1,'K':1,'H':0.5,'D':-1,'E':-1}
AA_MW = {'A':89,'R':174,'N':132,'D':133,'C':121,'Q':146,'E':147,
         'G':75,'H':155,'I':131,'L':131,'K':146,'M':149,'F':165,
         'P':115,'S':105,'T':119,'W':204,'Y':181,'V':117}

def compute_seq_features(seq, max_len=12):
    feat = []; hydro = []; charge = []; mw = []
    for aa in seq[:max_len]:
        feat.append(AA_MAP.get(aa, 0) / 20.0); hydro.append(AA_HYDRO.get(aa, 0))
        charge.append(AA_CHARGE.get(aa, 0)); mw.append(AA_MW.get(aa, 0))
    while len(feat) < max_len: feat.append(0); hydro.append(0); charge.append(0); mw.append(0)
    feat.extend(hydro[:max_len]); feat.extend(charge[:max_len]); feat.extend(mw[:max_len])
    return np.array(feat, dtype=np.float32)

def compute_single_features(pdb_path, seq, esm_emb, energy):
    pdb_feat = compute_pdb_features(pdb_path)
    seq_feat = compute_seq_features(seq)
    esm_feat = esm_emb[:128]
    return np.concatenate([pdb_feat, seq_feat, esm_feat, [energy]])

def find_best_thresholds(prob_mut, prob_wt):
    """在给定数据上搜索最优阈值组合"""
    best_pair = 0
    best_t_mut = 0.5
    best_t_wt = 0.5
    n = len(prob_mut)
    
    for t_mut in np.arange(0.1, 0.9, 0.05):
        for t_wt in np.arange(0.1, 0.9, 0.05):
            pred_mut = (prob_mut >= t_mut).astype(int)
            pred_wt = (prob_wt >= t_wt).astype(int)
            correct = sum(1 for i in range(n) if pred_mut[i] == 1 and pred_wt[i] == 0)
            pair_acc = correct / n
            if pair_acc > best_pair:
                best_pair = pair_acc
                best_t_mut = t_mut
                best_t_wt = t_wt
    return best_t_mut, best_t_wt, best_pair

def main():
    print("="*70)
    print("严格的5-fold CV配对准确率（每个fold内部优化阈值）")
    print("="*70)
    
    ids, wt_seqs, mut_seqs = load_csv()
    n_pairs = len(ids)
    energies = load_binding_energies()
    esm_embs, _, esm_ids = load_esm2()
    
    esm_dict = {eid: i for i, eid in enumerate(esm_ids)}
    
    print(f"\n数据: {n_pairs}对 ({n_pairs*2}个样本)")
    
    # 计算特征
    print("\n计算特征...")
    mut_features = []
    wt_features = []
    
    for i, pid in enumerate(ids):
        mut_pdb = os.path.join(config.PDB_DIR, f'{pid}_mut_relaxed.pdb')
        wt_pdb = os.path.join(config.PDB_DIR, f'{pid}_wt_relaxed.pdb')
        
        mut_esm = esm_embs[esm_dict.get(f"{pid}_mut", 0)].mean(axis=0) if f"{pid}_mut" in esm_dict else np.zeros(480)
        wt_esm = esm_embs[esm_dict.get(f"{pid}_wt", 0)].mean(axis=0) if f"{pid}_wt" in esm_dict else np.zeros(480)
        
        energy = energies.get(pid, 0)
        
        mut_feat = compute_single_features(mut_pdb, mut_seqs[i], mut_esm, energy)
        wt_feat = compute_single_features(wt_pdb, wt_seqs[i], wt_esm, energy)
        
        mut_features.append(mut_feat)
        wt_features.append(wt_feat)
    
    mut_features = np.array(mut_features)
    wt_features = np.array(wt_features)
    print(f"特征维度: {mut_features.shape[1]}")
    
    # 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=10, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, random_state=42),
        'SVM': SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        'MLP': MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=42),
    }
    
    for model_name, model_template in models.items():
        print(f"\n{'='*70}")
        print(f"模型: {model_name}")
        print(f"{'='*70}")
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(n_pairs), np.zeros(n_pairs))):
            n_train = len(train_idx)
            n_val = len(val_idx)
            
            # === 训练集: 标准化 + 特征选择 ===
            X_train_raw = np.vstack([mut_features[train_idx], wt_features[train_idx]])
            y_train = np.array([1]*n_train + [0]*n_train)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_raw)
            
            selector = SelectKBest(f_classif, k=min(200, X_train_scaled.shape[1]))
            X_train_selected = selector.fit_transform(X_train_scaled, y_train)
            
            # === 验证集: 用训练集的scaler和selector ===
            X_val_mut_scaled = scaler.transform(mut_features[val_idx])
            X_val_wt_scaled = scaler.transform(wt_features[val_idx])
            X_val_mut = selector.transform(X_val_mut_scaled)
            X_val_wt = selector.transform(X_val_wt_scaled)
            
            # === 训练模型 ===
            from sklearn.base import clone
            model = clone(model_template)
            model.fit(X_train_selected, y_train)
            
            # === 获取验证集概率 ===
            prob_mut = model.predict_proba(X_val_mut)[:, 1]
            prob_wt = model.predict_proba(X_val_wt)[:, 1]
            
            # === 方法A: 标准阈值 (0.5) ===
            pred_mut_05 = (prob_mut >= 0.5).astype(int)
            pred_wt_05 = (prob_wt >= 0.5).astype(int)
            acc_mut_05 = np.mean(pred_mut_05 == 1)
            acc_wt_05 = np.mean(pred_wt_05 == 0)
            pair_05 = sum(1 for i in range(n_val) if pred_mut_05[i] == 1 and pred_wt_05[i] == 0) / n_val
            
            # === 方法B: 在训练集上优化阈值 ===
            # 用训练集的概率来优化阈值
            prob_mut_train = model.predict_proba(X_train_selected[:n_train])[:, 1]
            prob_wt_train = model.predict_proba(X_train_selected[n_train:])[:, 1]
            best_t_mut, best_t_wt, _ = find_best_thresholds(prob_mut_train, prob_wt_train)
            
            # 用优化的阈值在验证集上测试
            pred_mut_opt = (prob_mut >= best_t_mut).astype(int)
            pred_wt_opt = (prob_wt >= best_t_wt).astype(int)
            acc_mut_opt = np.mean(pred_mut_opt == 1)
            acc_wt_opt = np.mean(pred_wt_opt == 0)
            pair_opt = sum(1 for i in range(n_val) if pred_mut_opt[i] == 1 and pred_wt_opt[i] == 0) / n_val
            
            # === AUC ===
            y_true = np.array([1]*n_val + [0]*n_val)
            y_prob = np.concatenate([prob_mut, prob_wt])
            auc = roc_auc_score(y_true, y_prob)
            
            fold_results.append({
                'pair_05': pair_05,
                'pair_opt': pair_opt,
                'acc_mut_05': acc_mut_05,
                'acc_wt_05': acc_wt_05,
                'acc_mut_opt': acc_mut_opt,
                'acc_wt_opt': acc_wt_opt,
                'auc': auc,
                't_mut': best_t_mut,
                't_wt': best_t_wt,
            })
            
            print(f"  Fold {fold+1}: 标准={pair_05:.4f}  优化={pair_opt:.4f}  "
                  f"阈值=({best_t_mut:.2f},{best_t_wt:.2f})  AUC={auc:.4f}")
        
        # 汇总
        avg_pair_05 = np.mean([r['pair_05'] for r in fold_results])
        std_pair_05 = np.std([r['pair_05'] for r in fold_results])
        avg_pair_opt = np.mean([r['pair_opt'] for r in fold_results])
        std_pair_opt = np.std([r['pair_opt'] for r in fold_results])
        avg_auc = np.mean([r['auc'] for r in fold_results])
        avg_acc_mut_05 = np.mean([r['acc_mut_05'] for r in fold_results])
        avg_acc_wt_05 = np.mean([r['acc_wt_05'] for r in fold_results])
        avg_t_mut = np.mean([r['t_mut'] for r in fold_results])
        avg_t_wt = np.mean([r['t_wt'] for r in fold_results])
        
        print(f"\n  --- 汇总 ---")
        print(f"  标准阈值(0.5): Pair-Acc = {avg_pair_05:.4f} ± {std_pair_05:.4f}")
        print(f"    Mut-Acc: {avg_acc_mut_05:.4f}  Wt-Acc: {avg_acc_wt_05:.4f}")
        print(f"  优化阈值:     Pair-Acc = {avg_pair_opt:.4f} ± {std_pair_opt:.4f}")
        print(f"    平均阈值: t_mut={avg_t_mut:.2f}, t_wt={avg_t_wt:.2f}")
        print(f"  AUC: {avg_auc:.4f}")
    
    print(f"\n{'='*70}")
    print(f"结论:")
    print(f"  标准阈值(0.5)的配对准确率 = 模型的真实判别能力")
    print(f"  优化阈值的配对准确率 = 模型在特定阈值下的最大潜力")
    print(f"  两者差距越大, 说明模型的概率分布越不对称")

if __name__ == '__main__':
    main()
