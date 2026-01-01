"""
FightIQ V14 - LightGBM Model Training
Gradient boosting with leaf-wise growth strategy
"""

import lightgbm as lgb
import pandas as pd
import numpy as np
import joblib
import json
import os
from pathlib import Path

def train_lgbm_v14():
    print("="*60)
    print("FightIQ V14 - LightGBM Training")
    print("="*60)

    # Paths
    script_dir = Path(__file__).parent
    root_dir = script_dir.parent
    data_path = root_dir / 'data' / 'clean_data.csv'
    models_dir = root_dir / 'models' / 'v14'
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"\nLoading data from: {data_path}")
    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])
    df = df.sort_values('event_date')

    # Load features
    features_path = root_dir / 'allowed_features.json'
    with open(features_path) as f:
        features = json.load(f)

    print(f"Loaded {len(features)} features")

    # Time split
    split_date = '2024-01-01'
    train = df[df['event_date'] < split_date]
    test = df[df['event_date'] >= split_date]

    print(f"Train: {len(train)} fights (pre-2024)")
    print(f"Test:  {len(test)} fights (2024+)")

    # Prepare data
    X_train = train[features].fillna(0)
    y_train = train['target']
    X_test = test[features].fillna(0)
    y_test = test['target']

    # LightGBM parameters (optimized for UFC data)
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'max_depth': 6,
        'min_data_in_leaf': 20,
        'verbose': -1,
        'seed': 42
    }

    print("\nTraining LightGBM...")

    # Train
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
    )

    # Evaluate
    print("\nEvaluating on test set...")
    preds = model.predict(X_test)
    pred_labels = (preds > 0.5).astype(int)
    acc = (pred_labels == y_test).mean()

    print(f"\nLightGBM V14 Accuracy: {acc:.2%}")
    print(f"Mean prediction: {preds.mean():.4f}")
    print(f"Prediction std: {preds.std():.4f}")

    # Save
    model_path = models_dir / 'lgbm_v14.pkl'
    joblib.dump(model, model_path)
    print(f"\n✓ Saved: {model_path}")

    # Feature importance
    importance = model.feature_importance(importance_type='gain')
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': importance
    }).sort_values('importance', ascending=False)

    print("\nTop 10 Features:")
    print(feature_importance.head(10).to_string(index=False))

    return model

if __name__ == "__main__":
    train_lgbm_v14()
