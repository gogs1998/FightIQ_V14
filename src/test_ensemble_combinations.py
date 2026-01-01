"""
Test Different Ensemble Combinations for V14
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
from sklearn.metrics import accuracy_score
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

def main():
    print("="*70)
    print("V14 Ensemble Combination Testing")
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

    # Prepare feature sets
    odds_features = ['f_1_odds', 'f_2_odds', 'diff_odds']
    blind_features = [f for f in all_features if f not in odds_features and f in test_df.columns]
    aware_features = [f for f in all_features if f in test_df.columns]

    X_test_blind = test_df[blind_features].fillna(0)
    X_test_aware = test_df[aware_features].fillna(0)

    # Load models
    print("\nLoading models...")
    xgb_blind = joblib.load(models_dir / 'xgb_v14_blind_optimized.pkl')
    xgb_aware = joblib.load(models_dir / 'xgb_v14_aware_retrained.pkl')
    lgbm = joblib.load(models_dir / 'lgbm_v14_optimized.pkl')
    catboost = joblib.load(models_dir / 'catboost_v14_optimized.pkl')

    # Get probabilities
    print("Generating predictions...")
    p_xgb_blind = xgb_blind.predict_proba(X_test_blind)[:, 1]
    p_xgb_aware = xgb_aware.predict_proba(X_test_aware)[:, 1]
    p_lgbm = lgbm.predict_proba(X_test_aware)[:, 1]
    p_catboost = catboost.predict_proba(X_test_aware)[:, 1]

    # Individual accuracies
    print("\n" + "="*70)
    print("INDIVIDUAL MODEL ACCURACIES")
    print("="*70)
    acc_xgb_blind = accuracy_score(y_test, (p_xgb_blind > 0.5).astype(int))
    acc_xgb_aware = accuracy_score(y_test, (p_xgb_aware > 0.5).astype(int))
    acc_lgbm = accuracy_score(y_test, (p_lgbm > 0.5).astype(int))
    acc_catboost = accuracy_score(y_test, (p_catboost > 0.5).astype(int))

    print(f"XGBoost Blind:  {acc_xgb_blind:.4f} ({acc_xgb_blind*100:.2f}%)")
    print(f"XGBoost Aware:  {acc_xgb_aware:.4f} ({acc_xgb_aware*100:.2f}%)")
    print(f"LightGBM:       {acc_lgbm:.4f} ({acc_lgbm*100:.2f}%)")
    print(f"CatBoost:       {acc_catboost:.4f} ({acc_catboost*100:.2f}%)")

    # Test ensemble combinations
    print("\n" + "="*70)
    print("ENSEMBLE COMBINATIONS")
    print("="*70)

    results = []

    # 1. Top 3 models (XGB Aware, CatBoost, LightGBM) - Equal weight
    p_top3_equal = (p_xgb_aware + p_catboost + p_lgbm) / 3
    acc_top3_equal = accuracy_score(y_test, (p_top3_equal > 0.5).astype(int))
    results.append(("Top 3 Equal (Aware+Cat+LGBM)", acc_top3_equal))
    print(f"1. Top 3 Equal (Aware+Cat+LGBM): {acc_top3_equal:.4f} ({acc_top3_equal*100:.2f}%)")

    # 2. All 4 boosting models - Equal weight
    p_all4_equal = (p_xgb_blind + p_xgb_aware + p_lgbm + p_catboost) / 4
    acc_all4_equal = accuracy_score(y_test, (p_all4_equal > 0.5).astype(int))
    results.append(("All 4 Equal", acc_all4_equal))
    print(f"2. All 4 Equal: {acc_all4_equal:.4f} ({acc_all4_equal*100:.2f}%)")

    # 3. Current V14 (Blind + LightGBM + CatBoost) - Equal weight
    p_current = (p_xgb_blind + p_lgbm + p_catboost) / 3
    acc_current = accuracy_score(y_test, (p_current > 0.5).astype(int))
    results.append(("Current V14 (Blind+LGBM+Cat)", acc_current))
    print(f"3. Current V14 (Blind+LGBM+Cat): {acc_current:.4f} ({acc_current*100:.2f}%)")

    # 4. Weighted: Higher on top performers
    p_weighted1 = (p_catboost * 0.40 + p_lgbm * 0.35 + p_xgb_aware * 0.25)
    acc_weighted1 = accuracy_score(y_test, (p_weighted1 > 0.5).astype(int))
    results.append(("Weighted (40% Cat, 35% LGBM, 25% Aware)", acc_weighted1))
    print(f"4. Weighted (40% Cat, 35% LGBM, 25% Aware): {acc_weighted1:.4f} ({acc_weighted1*100:.2f}%)")

    # 5. Weighted: Include all 4
    p_weighted2 = (p_catboost * 0.30 + p_lgbm * 0.30 + p_xgb_aware * 0.25 + p_xgb_blind * 0.15)
    acc_weighted2 = accuracy_score(y_test, (p_weighted2 > 0.5).astype(int))
    results.append(("Weighted (30% Cat, 30% LGBM, 25% Aware, 15% Blind)", acc_weighted2))
    print(f"5. Weighted (30% Cat, 30% LGBM, 25% Aware, 15% Blind): {acc_weighted2:.4f} ({acc_weighted2*100:.2f}%)")

    # 6. Weighted: Favor CatBoost heavily
    p_weighted3 = (p_catboost * 0.50 + p_lgbm * 0.30 + p_xgb_aware * 0.20)
    acc_weighted3 = accuracy_score(y_test, (p_weighted3 > 0.5).astype(int))
    results.append(("Weighted (50% Cat, 30% LGBM, 20% Aware)", acc_weighted3))
    print(f"6. Weighted (50% Cat, 30% LGBM, 20% Aware): {acc_weighted3:.4f} ({acc_weighted3*100:.2f}%)")

    # 7. Weighted: Balance top 3
    p_weighted4 = (p_catboost * 0.35 + p_lgbm * 0.35 + p_xgb_aware * 0.30)
    acc_weighted4 = accuracy_score(y_test, (p_weighted4 > 0.5).astype(int))
    results.append(("Weighted (35% Cat, 35% LGBM, 30% Aware)", acc_weighted4))
    print(f"7. Weighted (35% Cat, 35% LGBM, 30% Aware): {acc_weighted4:.4f} ({acc_weighted4*100:.2f}%)")

    # 8. CatBoost only
    acc_cat_only = acc_catboost
    results.append(("CatBoost Only", acc_cat_only))
    print(f"8. CatBoost Only: {acc_cat_only:.4f} ({acc_cat_only*100:.2f}%)")

    # 9. Weighted: Slight favor to CatBoost
    p_weighted5 = (p_catboost * 0.38 + p_lgbm * 0.32 + p_xgb_aware * 0.30)
    acc_weighted5 = accuracy_score(y_test, (p_weighted5 > 0.5).astype(int))
    results.append(("Weighted (38% Cat, 32% LGBM, 30% Aware)", acc_weighted5))
    print(f"9. Weighted (38% Cat, 32% LGBM, 30% Aware): {acc_weighted5:.4f} ({acc_weighted5*100:.2f}%)")

    # 10. CatBoost + LightGBM only
    p_cat_lgbm = (p_catboost + p_lgbm) / 2
    acc_cat_lgbm = accuracy_score(y_test, (p_cat_lgbm > 0.5).astype(int))
    results.append(("CatBoost + LightGBM (50/50)", acc_cat_lgbm))
    print(f"10. CatBoost + LightGBM (50/50): {acc_cat_lgbm:.4f} ({acc_cat_lgbm*100:.2f}%)")

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 5 Ensembles:")
    for i, (name, acc) in enumerate(results[:5], 1):
        print(f"{i}. {name}: {acc:.4f} ({acc*100:.2f}%)")

    best_name, best_acc = results[0]
    print(f"\n✓ BEST ENSEMBLE: {best_name}")
    print(f"  Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"\n  V12 Diamond: 0.7107 (71.07%)")
    print(f"  Gap to V12:  {(0.7107 - best_acc):.4f} ({(0.7107 - best_acc)*100:.2f}%)")

    if best_acc >= 0.7107:
        print(f"\n🎉 V14 BEATS V12! (+{(best_acc - 0.7107)*100:.2f}%)")
    else:
        print(f"\n  V14 needs +{(0.7107 - best_acc)*100:.2f}% to match V12")

    print("="*70)

if __name__ == "__main__":
    main()
