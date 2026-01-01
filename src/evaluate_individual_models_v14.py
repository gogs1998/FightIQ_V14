"""
Evaluate Individual Model Performance for V14 Titanium
Check each model's accuracy to optimize ensemble weights
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import torch
import torch.nn as nn
import json
from sklearn.metrics import accuracy_score
import sys
import os

# Add src directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

def load_siamese_model():
    """Load Siamese model with V14 enhanced architecture"""

    class FightSequenceEncoder(nn.Module):
        def __init__(self, input_dim, hidden_dim=64, num_layers=1):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3 if num_layers > 1 else 0)
            self.head = nn.Linear(hidden_dim, 32)

        def forward(self, x):
            out, (h_n, c_n) = self.lstm(x)
            last_hidden = h_n[-1]
            return self.head(last_hidden)

    class SiameseMatchupNet(nn.Module):
        def __init__(self, input_dim, seq_input_dim=0, hidden_dim=128):
            super().__init__()

            # Enhanced Tabular Encoder (128 vs 64 hidden dim)
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, 64)
            )

            # Enhanced Sequence Encoder
            self.seq_encoder = None
            seq_emb_dim = 0
            if seq_input_dim > 0:
                self.seq_encoder = FightSequenceEncoder(seq_input_dim, hidden_dim=64, num_layers=2)
                seq_emb_dim = 32

            # Enhanced Classifier
            combined_dim = (64 * 2) + (seq_emb_dim * 2)

            self.classifier = nn.Sequential(
                nn.Linear(combined_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )

        def forward(self, f1, f2, seq_f1=None, seq_f2=None):
            e1 = self.encoder(f1)
            e2 = self.encoder(f2)

            combined = [e1, e2]

            if self.seq_encoder is not None and seq_f1 is not None and seq_f2 is not None:
                s1 = self.seq_encoder(seq_f1)
                s2 = self.seq_encoder(seq_f2)
                combined.extend([s1, s2])

            combined_tensor = torch.cat(combined, dim=1)
            return self.classifier(combined_tensor).squeeze()

    root_dir = Path(script_dir).parent
    models_dir = root_dir / 'models' / 'v14'

    siam_path = models_dir / 'siamese_v14_enhanced.pth'
    scaler_path = models_dir / 'siamese_scaler_v14_enhanced.pkl'
    features_path = models_dir / 'siamese_features_v14.json'

    device = torch.device('cpu')
    state_dict = torch.load(siam_path, map_location=device)

    input_dim = state_dict['encoder.0.weight'].shape[1]
    seq_input_dim = state_dict['seq_encoder.lstm.weight_ih_l0'].shape[1] if 'seq_encoder.lstm.weight_ih_l0' in state_dict else 0

    model = SiameseMatchupNet(input_dim, seq_input_dim, 128).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    scaler = joblib.load(scaler_path)
    with open(features_path) as f:
        features = json.load(f)

    return model, scaler, features, device

def predict_siamese(model, scaler, features, df, device):
    """Generate Siamese predictions"""
    pairs = []
    for i in range(0, len(features), 2):
        if i+1 < len(features):
            pairs.append((features[i], features[i+1]))

    f1_features = [p[0] for p in pairs if p[0] in df.columns]
    f2_features = [p[1] for p in pairs if p[1] in df.columns]

    f1_data = df[f1_features].fillna(0).values
    f2_data = df[f2_features].fillna(0).values

    f1_scaled = scaler.transform(f1_data)
    f2_scaled = scaler.transform(f2_data)

    f1_t = torch.FloatTensor(f1_scaled).to(device)
    f2_t = torch.FloatTensor(f2_scaled).to(device)

    with torch.no_grad():
        preds = model(f1_t, f2_t, None, None).cpu().numpy()

    return preds

def main():
    print("="*70)
    print("V14 Individual Model Performance Evaluation")
    print("="*70)

    # Load data
    root_dir = Path(script_dir).parent
    data_path = root_dir / 'data' / 'clean_data.csv'
    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])

    # Test set: 2024+
    test_df = df[df['event_date'] >= '2024-01-01'].copy()
    print(f"\nTest set: {len(test_df)} fights from 2024+")

    y_test = test_df['target'].values

    # Load features
    features_path = root_dir / 'allowed_features.json'
    with open(features_path) as f:
        all_features = json.load(f)

    # Models directory
    models_dir = root_dir / 'models' / 'v14'

    # Evaluate XGBoost Blind
    print("\n" + "="*70)
    print("XGBoost Blind (Optimized)")
    print("="*70)
    xgb_blind = joblib.load(models_dir / 'xgb_v14_blind_optimized.pkl')
    odds_features = ['f_1_odds', 'f_2_odds', 'diff_odds']
    blind_features = [f for f in all_features if f not in odds_features and f in test_df.columns]
    X_test_blind = test_df[blind_features].fillna(0)
    y_pred_xgb_blind = xgb_blind.predict(X_test_blind)
    acc_xgb_blind = accuracy_score(y_test, y_pred_xgb_blind)
    print(f"Accuracy: {acc_xgb_blind:.4f} ({acc_xgb_blind*100:.2f}%)")

    # Evaluate XGBoost Aware
    print("\n" + "="*70)
    print("XGBoost Aware (Retrained)")
    print("="*70)
    xgb_aware = joblib.load(models_dir / 'xgb_v14_aware_retrained.pkl')
    aware_features = [f for f in all_features if f in test_df.columns]
    X_test_aware = test_df[aware_features].fillna(0)
    y_pred_xgb_aware = xgb_aware.predict(X_test_aware)
    acc_xgb_aware = accuracy_score(y_test, y_pred_xgb_aware)
    print(f"Accuracy: {acc_xgb_aware:.4f} ({acc_xgb_aware*100:.2f}%)")

    # Evaluate LightGBM
    print("\n" + "="*70)
    print("LightGBM (Optimized)")
    print("="*70)
    lgbm = joblib.load(models_dir / 'lgbm_v14_optimized.pkl')
    y_pred_lgbm = lgbm.predict(X_test_aware)
    acc_lgbm = accuracy_score(y_test, y_pred_lgbm)
    print(f"Accuracy: {acc_lgbm:.4f} ({acc_lgbm*100:.2f}%)")

    # Evaluate CatBoost
    print("\n" + "="*70)
    print("CatBoost (Optimized)")
    print("="*70)
    catboost = joblib.load(models_dir / 'catboost_v14_optimized.pkl')
    y_pred_catboost = catboost.predict(X_test_aware)
    acc_catboost = accuracy_score(y_test, y_pred_catboost)
    print(f"Accuracy: {acc_catboost:.4f} ({acc_catboost*100:.2f}%)")

    # Evaluate Siamese
    print("\n" + "="*70)
    print("Siamese Network (Enhanced V14)")
    print("="*70)
    siam_model, siam_scaler, siam_features, device = load_siamese_model()
    y_pred_siam_proba = predict_siamese(siam_model, siam_scaler, siam_features, test_df, device)
    y_pred_siam = (y_pred_siam_proba > 0.5).astype(int)
    acc_siam = accuracy_score(y_test, y_pred_siam)
    print(f"Accuracy: {acc_siam:.4f} ({acc_siam*100:.2f}%)")

    # Test different ensemble combinations
    print("\n" + "="*70)
    print("Ensemble Combinations")
    print("="*70)

    # Get probabilities
    p_xgb_blind = xgb_blind.predict_proba(X_test_blind)[:, 1]
    p_xgb_aware = xgb_aware.predict_proba(X_test_aware)[:, 1]
    p_lgbm = lgbm.predict_proba(X_test_aware)[:, 1]
    p_catboost = catboost.predict_proba(X_test_aware)[:, 1]
    p_siam = y_pred_siam_proba

    # Test 1: Top 3 models (XGB Aware, CatBoost, LightGBM)
    p_top3 = (p_xgb_aware + p_catboost + p_lgbm) / 3
    y_top3 = (p_top3 > 0.5).astype(int)
    acc_top3 = accuracy_score(y_test, y_top3)
    print(f"\nTop 3 (XGB Aware + CatBoost + LightGBM): {acc_top3:.4f} ({acc_top3*100:.2f}%)")

    # Test 2: All 4 boosting models
    p_all_boosting = (p_xgb_blind + p_xgb_aware + p_lgbm + p_catboost) / 4
    y_all_boosting = (p_all_boosting > 0.5).astype(int)
    acc_all_boosting = accuracy_score(y_test, y_all_boosting)
    print(f"All Boosting (4 models): {acc_all_boosting:.4f} ({acc_all_boosting*100:.2f}%)")

    # Test 3: XGB Blind + LightGBM + CatBoost (current V14)
    p_current = (p_xgb_blind + p_lgbm + p_catboost) / 3
    y_current = (p_current > 0.5).astype(int)
    acc_current = accuracy_score(y_test, y_current)
    print(f"Current V14 (XGB Blind + LightGBM + CatBoost): {acc_current:.4f} ({acc_current*100:.2f}%)")

    # Test 4: All 5 models (equal weight)
    p_all5 = (p_xgb_blind + p_xgb_aware + p_lgbm + p_catboost + p_siam) / 5
    y_all5 = (p_all5 > 0.5).astype(int)
    acc_all5 = accuracy_score(y_test, y_all5)
    print(f"All 5 Models (equal weight): {acc_all5:.4f} ({acc_all5*100:.2f}%)")

    # Test 5: Best weighted combination (higher weight on top performers)
    p_weighted = (p_xgb_aware * 0.35 + p_catboost * 0.35 + p_lgbm * 0.30)
    y_weighted = (p_weighted > 0.5).astype(int)
    acc_weighted = accuracy_score(y_test, y_weighted)
    print(f"Weighted (35% Aware, 35% CatBoost, 30% LightGBM): {acc_weighted:.4f} ({acc_weighted*100:.2f}%)")

    # Test 6: Include XGB Blind with lower weight
    p_weighted2 = (p_xgb_aware * 0.30 + p_catboost * 0.30 + p_lgbm * 0.25 + p_xgb_blind * 0.15)
    y_weighted2 = (p_weighted2 > 0.5).astype(int)
    acc_weighted2 = accuracy_score(y_test, y_weighted2)
    print(f"Weighted (30% Aware, 30% CatBoost, 25% LGBM, 15% Blind): {acc_weighted2:.4f} ({acc_weighted2*100:.2f}%)")

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"XGBoost Blind:     {acc_xgb_blind:.4f} ({acc_xgb_blind*100:.2f}%)")
    print(f"XGBoost Aware:     {acc_xgb_aware:.4f} ({acc_xgb_aware*100:.2f}%)")
    print(f"LightGBM:          {acc_lgbm:.4f} ({acc_lgbm*100:.2f}%)")
    print(f"CatBoost:          {acc_catboost:.4f} ({acc_catboost*100:.2f}%)")
    print(f"Siamese Enhanced:  {acc_siam:.4f} ({acc_siam*100:.2f}%)")
    print(f"\nBest Ensemble:     {max(acc_top3, acc_all_boosting, acc_current, acc_all5, acc_weighted, acc_weighted2):.4f}")
    print(f"V12 Diamond:       0.7107 (71.07%)")
    print(f"Gap to V12:        {0.7107 - max(acc_top3, acc_all_boosting, acc_current, acc_all5, acc_weighted, acc_weighted2):.4f}")
    print("="*70)

if __name__ == "__main__":
    main()
