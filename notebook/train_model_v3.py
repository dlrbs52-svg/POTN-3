import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score,
                             roc_curve, precision_recall_curve, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, json
import warnings
warnings.filterwarnings('ignore')

import config

OUTPUT_DIR = config.DATA_ROOT
RANDOM_STATE = 42

# ========== Load ==========
print('Loading features...')
df = pd.read_csv(os.path.join(OUTPUT_DIR, 'features_v3.csv'))
X = df.drop(columns=['ID', 'label']).values
y = df['label'].values
feat_names = [c for c in df.columns if c not in ['ID', 'label']]
print(f'Samples: {X.shape[0]}, Features: {X.shape[1]}')

# ========== Split ==========
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(df)), test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f'Train: {len(y_train)} (mut={sum(y_train==1)}, wt={sum(y_train==0)})')
print(f'Test:  {len(y_test)} (mut={sum(y_test==1)}, wt={sum(y_test==0)})')

# ========== Feature Processing ==========
# Remove constant/low-variance
var = np.var(X_train, axis=0)
keep = var > 1e-8
X_train, X_test = X_train[:, keep], X_test[:, keep]
fnames = [feat_names[i] for i in range(len(feat_names)) if keep[i]]

# Remove highly correlated
corr = np.corrcoef(X_train, rowvar=False)
upper = np.triu(np.abs(corr), k=1)
drop_idx = set()
for i in range(upper.shape[0]):
    for j in range(i+1, upper.shape[1]):
        if upper[i,j] > 0.95:
            drop_idx.add(j)
keep_mask = [i not in drop_idx for i in range(X_train.shape[1])]
X_train, X_test = X_train[:, keep_mask], X_test[:, keep_mask]
fnames = [fnames[i] for i in range(len(fnames)) if keep_mask[i]]
print(f'After cleaning: {X_train.shape[1]} features')

# Quantile transform for better distribution
qt = QuantileTransformer(output_distribution='normal', random_state=RANDOM_STATE)
X_train_qt = qt.fit_transform(X_train)
X_test_qt = qt.transform(X_test)

# Mutual information selection
n_feat = min(200, X_train.shape[1])
mi = mutual_info_classif(X_train_qt, y_train, random_state=RANDOM_STATE)
top_idx = np.argsort(mi)[-n_feat:]
X_tr = X_train_qt[:, top_idx]
X_te = X_test_qt[:, top_idx]
fn_top = [fnames[i] for i in top_idx]

# Standardize
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)
print(f'Selected {n_feat} features')

# ========== Models ==========
models = {
    'XGBoost': xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=3.0,
        min_child_weight=5, gamma=0.1,
        random_state=RANDOM_STATE, eval_metric='logloss',
        use_label_encoder=False, n_jobs=-1
    ),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=3.0,
        min_child_samples=10, random_state=RANDOM_STATE, n_jobs=-1,
        verbose=-1
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=500, max_depth=15, min_samples_split=5,
        min_samples_leaf=3, max_features='sqrt',
        random_state=RANDOM_STATE, n_jobs=-1
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=5, random_state=RANDOM_STATE
    ),
    'LogisticReg': LogisticRegression(
        C=0.1, max_iter=2000, random_state=RANDOM_STATE
    ),
}

results = {}
roc_data = {}
pr_data = {}

for name, model in models.items():
    print(f'\n--- {name} ---')
    use_sc = name == 'LogisticReg'
    Xtr = X_tr_sc if use_sc else X_tr
    Xte = X_te_sc if use_sc else X_te

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr = average_precision_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        'AUC-ROC': auc_roc, 'AUC-PR': auc_pr,
        'Accuracy': acc, 'Precision': prec,
        'Recall': rec, 'F1-score': f1
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pc, rc, _ = precision_recall_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr)
    pr_data[name] = (rc, pc)

    print(f'  AUC-ROC:  {auc_roc:.4f}')
    print(f'  AUC-PR:   {auc_pr:.4f}')
    print(f'  Accuracy: {acc:.4f}')
    print(f'  Precision:{prec:.4f}')
    print(f'  Recall:   {rec:.4f}')
    print(f'  F1:       {f1:.4f}')
    print(f'  CM: {cm}')

# ========== Ensemble ==========
print('\n--- Ensemble (XGB+LGBM+RF) ---')
ensemble = VotingClassifier(
    estimators=[
        ('xgb', models['XGBoost']),
        ('lgbm', models['LightGBM']),
        ('rf', models['RandomForest']),
    ],
    voting='soft'
)
ensemble.fit(X_tr, y_train)
y_prob_ens = ensemble.predict_proba(X_te)[:, 1]
y_pred_ens = ensemble.predict(X_te)

auc_roc = roc_auc_score(y_test, y_prob_ens)
auc_pr = average_precision_score(y_test, y_prob_ens)
acc = accuracy_score(y_test, y_pred_ens)
prec = precision_score(y_test, y_pred_ens)
rec = recall_score(y_test, y_pred_ens)
f1 = f1_score(y_test, y_pred_ens)
results['Ensemble'] = {
    'AUC-ROC': auc_roc, 'AUC-PR': auc_pr,
    'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-score': f1
}
fpr, tpr, _ = roc_curve(y_test, y_prob_ens)
pc, rc, _ = precision_recall_curve(y_test, y_prob_ens)
roc_data['Ensemble'] = (fpr, tpr)
pr_data['Ensemble'] = (rc, pc)
print(f'  AUC-ROC:  {auc_roc:.4f}')
print(f'  AUC-PR:   {auc_pr:.4f}')
print(f'  Accuracy: {acc:.4f}')
print(f'  Precision:{prec:.4f}')
print(f'  Recall:   {rec:.4f}')
print(f'  F1:       {f1:.4f}')

# ========== CV ==========
print('\n--- XGBoost 5-Fold CV ---')
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_auc = cross_val_score(xgb.XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.03, subsample=0.8,
    colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
    random_state=RANDOM_STATE, eval_metric='logloss', use_label_encoder=False),
    X_tr, y_train, cv=cv, scoring='roc_auc')
cv_pr = cross_val_score(xgb.XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.03, subsample=0.8,
    colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=3.0, min_child_weight=5,
    random_state=RANDOM_STATE, eval_metric='logloss', use_label_encoder=False),
    X_tr, y_train, cv=cv, scoring='average_precision')
print(f'CV AUC-ROC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}')
print(f'CV AUC-PR:  {cv_pr.mean():.4f} +/- {cv_pr.std():.4f}')

# ========== Feature Importance ==========
print('\n--- Top 30 Features (XGBoost) ---')
importances = models['XGBoost'].feature_importances_
top30 = np.argsort(importances)[-30:][::-1]
for r, idx in enumerate(top30):
    print(f'  {r+1:2d}. {fn_top[idx]:45s} {importances[idx]:.4f}')

# LightGBM importance
print('\n--- Top 30 Features (LightGBM) ---')
importances_lgb = models['LightGBM'].feature_importances_
importances_lgb_norm = importances_lgb / importances_lgb.sum()
top30_lgb = np.argsort(importances_lgb_norm)[-30:][::-1]
for r, idx in enumerate(top30_lgb):
    print(f'  {r+1:2d}. {fn_top[idx]:45s} {importances_lgb_norm[idx]:.4f}')

# ========== Plots ==========
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
for name, (fpr, tpr) in roc_data.items():
    ax.plot(fpr, tpr, label=f'{name} ({results[name]["AUC-ROC"]:.3f})', linewidth=2)
ax.plot([0,1],[0,1],'k--',alpha=0.5)
ax.set_xlabel('FPR', fontsize=12)
ax.set_ylabel('TPR', fontsize=12)
ax.set_title('ROC Curves', fontsize=14)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1]
for name, (rc, pc) in pr_data.items():
    ax.plot(rc, pc, label=f'{name} ({results[name]["AUC-PR"]:.3f})', linewidth=2)
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves', fontsize=14)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison_v3.png'), dpi=150, bbox_inches='tight')
print(f'\nROC/PR plot saved')

# Feature importance plot
fig2, ax2 = plt.subplots(figsize=(10, 8))
top15 = np.argsort(importances)[-15:][::-1]
ax2.barh(range(15), importances[top15][::-1], color='steelblue')
ax2.set_yticks(range(15))
ax2.set_yticklabels([fn_top[i] for i in top15][::-1], fontsize=10)
ax2.set_xlabel('Importance', fontsize=12)
ax2.set_title('Top 15 Features (XGBoost)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance_v3.png'), dpi=150, bbox_inches='tight')
print('Feature importance plot saved')

# ========== Summary ==========
print('\n' + '='*60)
print('MODEL COMPARISON SUMMARY (v3)')
print('='*60)
summary = pd.DataFrame(results).T
print(summary.to_string())
summary.to_csv(os.path.join(OUTPUT_DIR, 'model_results_v3.csv'))
print(f'\nResults saved: {os.path.join(OUTPUT_DIR, "model_results_v3.csv")}')
