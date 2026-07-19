"""
MuleNet AI - Model Training (uses sklearn GradientBoosting + RandomForest ensemble)
No XGBoost/SHAP required — works with standard sklearn
"""
import pandas as pd
import numpy as np
import pickle, os, json
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, f1_score)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

FEATURES = [
    'account_age_days','avg_txn_amount','daily_txn_freq','inbound_ratio',
    'unique_senders','geo_diversity','withdrawal_freq','upi_ratio',
    'credit_debit_gap_hr','night_txn_ratio','dormancy_flag','reversal_count',
    'device_count','kyc_score','network_flag','lifestyle_ratio','intl_flag',
    'balance_velocity','round_amt_ratio','new_counterparty_ratio','monthly_zscore'
]
TARGET = 'is_mule'

def compute_shap_approx(model, X_sample, feature_names):
    """Approximate feature importance using permutation"""
    base_pred = model.predict_proba(X_sample)[:, 1].mean()
    importances = []
    for i, feat in enumerate(feature_names):
        X_perm = X_sample.copy()
        np.random.shuffle(X_perm[:, i])
        perm_pred = model.predict_proba(X_perm)[:, 1].mean()
        importances.append(abs(base_pred - perm_pred))
    total = sum(importances) or 1
    return [v / total for v in importances]

def train():
    print("=" * 55)
    print("   MuleNet AI — Model Training")
    print("=" * 55)

    if not os.path.exists('data/transactions.csv'):
        print("Generating dataset...")
        from generate_data import generate_dataset
        generate_dataset(5000)

    df = pd.read_csv('data/transactions.csv')
    print(f"\nDataset: {len(df)} rows | Mule accounts: {df[TARGET].sum()}")

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    print(f"\nClass weight ratio: {scale_pos:.1f}:1")

    # ── Ensemble: GBM + RF + LR ─────────────────────────────
    print("Training ensemble model (GBM + RandomForest + LogReg)...")
    gbm = GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                      learning_rate=0.05, random_state=42)
    rf  = RandomForestClassifier(n_estimators=200, max_depth=8,
                                  class_weight='balanced', random_state=42, n_jobs=-1)
    lr  = LogisticRegression(class_weight='balanced', max_iter=500, random_state=42)

    model = VotingClassifier([('gbm', gbm), ('rf', rf), ('lr', lr)],
                              voting='soft', weights=[3, 2, 1])
    model.fit(X_train_s, y_train)

    # ── Evaluate ─────────────────────────────────────────────
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    f1      = f1_score(y_test, y_pred)
    cm      = confusion_matrix(y_test, y_pred)

    print(f"\n{'─'*45}")
    print(f"  AUC-ROC Score : {auc:.4f}")
    print(f"  F1 Score      : {f1:.4f}")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")
    print(f"{'─'*45}")
    print(classification_report(y_test, y_pred, target_names=['Legitimate','Mule']))

    # ── Feature Importance (RF component) ────────────────────
    rf_model   = model.estimators_[1]
    importances= rf_model.feature_importances_
    fi_df = pd.DataFrame({'feature': FEATURES, 'mean_shap_value': importances})
    fi_df = fi_df.sort_values('mean_shap_value', ascending=False)
    print("\nTop 10 Features:")
    for _, row in fi_df.head(10).iterrows():
        bar = '█' * int(row['mean_shap_value'] * 200)
        print(f"  {row['feature']:<28} {bar[:25]} {row['mean_shap_value']:.4f}")

    # ── Score full dataset ────────────────────────────────────
    X_all_s = scaler.transform(df[FEATURES].values)
    df['risk_score'] = (model.predict_proba(X_all_s)[:, 1] * 100).round(1)
    df['risk_level'] = df['risk_score'].apply(
        lambda s: 'CRITICAL' if s >= 80 else ('HIGH' if s >= 60 else
                  ('MEDIUM' if s >= 35 else 'LOW')))
    df.to_csv('data/transactions_scored.csv', index=False)
    print(f"\nScored dataset saved → data/transactions_scored.csv")
    print(f"  CRITICAL: {(df['risk_level']=='CRITICAL').sum()}")
    print(f"  HIGH    : {(df['risk_level']=='HIGH').sum()}")
    print(f"  MEDIUM  : {(df['risk_level']=='MEDIUM').sum()}")
    print(f"  LOW     : {(df['risk_level']=='LOW').sum()}")

    # ── Save ──────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    with open('models/model.pkl',  'wb') as f: pickle.dump(model,  f)
    with open('models/scaler.pkl', 'wb') as f: pickle.dump(scaler, f)

    metrics = {
        'auc': round(auc, 4), 'f1': round(f1, 4),
        'tp': int(cm[1,1]), 'fp': int(cm[0,1]),
        'tn': int(cm[0,0]), 'fn': int(cm[1,0]),
        'total_accounts': len(df), 'features': FEATURES
    }
    with open('models/metrics.json', 'w') as f: json.dump(metrics, f)
    fi_df.to_csv('models/feature_importance.csv', index=False)
    print("\nAll files saved to models/")
    print("Training Complete! ✅")
    return model, scaler, metrics

if __name__ == "__main__":
    train()
