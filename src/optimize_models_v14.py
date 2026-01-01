"""
Hyperparameter Optimization for V14 Models
Optimizes XGBoost, LightGBM, and CatBoost for maximum accuracy
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgbm
from catboost import CatBoostClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss
import joblib
import json
from pathlib import Path
from scipy.stats import randint, uniform

def optimize_all_models():
    print("="*70)
    print("V14 HYPERPARAMETER OPTIMIZATION")
    print("="*70)

    # Load data
    script_dir = Path(__file__).parent
    root_dir = script_dir.parent
    data_path = root_dir / 'data' / 'clean_data.csv'

    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])

    # Load allowed features
    features_path = root_dir / 'allowed_features.json'
    with open(features_path) as f:
        all_features = json.load(f)

    # Time-based split
    split_date = '2024-01-01'
    train_df = df[df['event_date'] < split_date].copy()
    test_df = df[df['event_date'] >= split_date].copy()

    print(f"\nTraining set: {len(train_df)} fights")
    print(f"Test set: {len(test_df)} fights")

    # Prepare features for blind models (no odds)
    odds_features = ['f_1_odds', 'f_2_odds', 'diff_odds']
    blind_features = [f for f in all_features if f not in odds_features and f in df.columns]

    X_train_blind = train_df[blind_features].fillna(0)
    y_train = train_df['target']
    X_test_blind = test_df[blind_features].fillna(0)
    y_test = test_df['target']

    # Prepare features for aware models (with odds)
    aware_features = [f for f in all_features if f in df.columns]
    X_train_aware = train_df[aware_features].fillna(0)
    X_test_aware = test_df[aware_features].fillna(0)

    print(f"Blind features: {len(blind_features)}")
    print(f"Aware features: {len(aware_features)}")

    models_dir = root_dir / 'models' / 'v14'
    models_dir.mkdir(parents=True, exist_ok=True)

    # Use TimeSeriesSplit for cross-validation
    tscv = TimeSeriesSplit(n_splits=3)

    # ========== OPTIMIZE XGBOOST BLIND ==========
    print(f"\n{'='*70}")
    print("OPTIMIZING XGBOOST BLIND")
    print("="*70)

    xgb_param_dist = {
        'max_depth': randint(4, 10),
        'learning_rate': uniform(0.01, 0.15),
        'n_estimators': randint(150, 400),
        'min_child_weight': randint(1, 5),
        'subsample': uniform(0.7, 0.3),
        'colsample_bytree': uniform(0.7, 0.3),
        'gamma': uniform(0, 0.5),
        'reg_alpha': uniform(0, 1.0),
        'reg_lambda': uniform(0.5, 2.0)
    }

    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )

    xgb_random = RandomizedSearchCV(
        xgb_model,
        param_distributions=xgb_param_dist,
        n_iter=30,
        scoring='accuracy',
        cv=tscv,
        verbose=2,
        random_state=42,
        n_jobs=-1
    )

    print("\nRunning RandomizedSearchCV for XGBoost Blind (30 iterations)...")
    xgb_random.fit(X_train_blind, y_train)

    print(f"\nBest params: {xgb_random.best_params_}")
    print(f"Best CV score: {xgb_random.best_score_:.4f}")

    # Test best model
    xgb_best = xgb_random.best_estimator_
    xgb_test_acc = accuracy_score(y_test, xgb_best.predict(X_test_blind))
    print(f"Test accuracy: {xgb_test_acc:.4f}")

    # Save
    joblib.dump(xgb_best, models_dir / 'xgb_v14_blind_optimized.pkl')
    print("✓ Saved: xgb_v14_blind_optimized.pkl")

    # ========== OPTIMIZE LIGHTGBM ==========
    print(f"\n{'='*70}")
    print("OPTIMIZING LIGHTGBM")
    print("="*70)

    lgbm_param_dist = {
        'num_leaves': randint(20, 60),
        'learning_rate': uniform(0.01, 0.10),
        'n_estimators': randint(150, 500),
        'max_depth': randint(4, 10),
        'min_data_in_leaf': randint(15, 40),
        'feature_fraction': uniform(0.7, 0.3),
        'bagging_fraction': uniform(0.7, 0.3),
        'bagging_freq': randint(3, 8),
        'reg_alpha': uniform(0, 1.0),
        'reg_lambda': uniform(0, 2.0)
    }

    lgbm_model = lgbm.LGBMClassifier(
        objective='binary',
        metric='binary_logloss',
        boosting_type='gbdt',
        verbose=-1,
        random_state=42,
        n_jobs=-1
    )

    lgbm_random = RandomizedSearchCV(
        lgbm_model,
        param_distributions=lgbm_param_dist,
        n_iter=30,
        scoring='accuracy',
        cv=tscv,
        verbose=2,
        random_state=42,
        n_jobs=-1
    )

    print("\nRunning RandomizedSearchCV for LightGBM (30 iterations)...")
    lgbm_random.fit(X_train_aware, y_train)

    print(f"\nBest params: {lgbm_random.best_params_}")
    print(f"Best CV score: {lgbm_random.best_score_:.4f}")

    lgbm_best = lgbm_random.best_estimator_
    lgbm_test_acc = accuracy_score(y_test, lgbm_best.predict(X_test_aware))
    print(f"Test accuracy: {lgbm_test_acc:.4f}")

    joblib.dump(lgbm_best, models_dir / 'lgbm_v14_optimized.pkl')
    print("✓ Saved: lgbm_v14_optimized.pkl")

    # ========== OPTIMIZE CATBOOST ==========
    print(f"\n{'='*70}")
    print("OPTIMIZING CATBOOST")
    print("="*70)

    catboost_param_dist = {
        'iterations': randint(200, 700),
        'learning_rate': uniform(0.01, 0.10),
        'depth': randint(4, 10),
        'l2_leaf_reg': uniform(1, 5),
        'border_count': randint(32, 255),
        'bagging_temperature': uniform(0, 1.0)
    }

    catboost_model = CatBoostClassifier(
        loss_function='Logloss',
        eval_metric='Accuracy',
        random_seed=42,
        verbose=0,
        thread_count=-1
    )

    catboost_random = RandomizedSearchCV(
        catboost_model,
        param_distributions=catboost_param_dist,
        n_iter=20,  # Fewer iterations (CatBoost is slower)
        scoring='accuracy',
        cv=tscv,
        verbose=2,
        random_state=42,
        n_jobs=1  # CatBoost handles parallelism internally
    )

    print("\nRunning RandomizedSearchCV for CatBoost (20 iterations)...")
    catboost_random.fit(X_train_aware, y_train)

    print(f"\nBest params: {catboost_random.best_params_}")
    print(f"Best CV score: {catboost_random.best_score_:.4f}")

    catboost_best = catboost_random.best_estimator_
    catboost_test_acc = accuracy_score(y_test, catboost_best.predict(X_test_aware))
    print(f"Test accuracy: {catboost_test_acc:.4f}")

    joblib.dump(catboost_best, models_dir / 'catboost_v14_optimized.pkl')
    print("✓ Saved: catboost_v14_optimized.pkl")

    # ========== SUMMARY ==========
    print(f"\n{'='*70}")
    print("OPTIMIZATION SUMMARY")
    print("="*70)
    print(f"XGBoost Blind:  {xgb_test_acc:.4f} ({xgb_test_acc*100:.2f}%)")
    print(f"LightGBM:       {lgbm_test_acc:.4f} ({lgbm_test_acc*100:.2f}%)")
    print(f"CatBoost:       {catboost_test_acc:.4f} ({catboost_test_acc*100:.2f}%)")
    print(f"Average:        {np.mean([xgb_test_acc, lgbm_test_acc, catboost_test_acc]):.4f}")
    print("="*70)

    # Save optimization results
    results = {
        'xgb_blind': {
            'accuracy': float(xgb_test_acc),
            'params': xgb_random.best_params_,
            'cv_score': float(xgb_random.best_score_)
        },
        'lgbm': {
            'accuracy': float(lgbm_test_acc),
            'params': lgbm_random.best_params_,
            'cv_score': float(lgbm_random.best_score_)
        },
        'catboost': {
            'accuracy': float(catboost_test_acc),
            'params': {k: float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v
                      for k, v in catboost_random.best_params_.items()},
            'cv_score': float(catboost_random.best_score_)
        }
    }

    with open(models_dir / 'optimization_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n✓ Optimization results saved to: optimization_results.json")

    return results

if __name__ == "__main__":
    optimize_all_models()
