"""
FightIQ V14 - CatBoost Model Training
Handles categorical features natively, different boosting strategy
"""

from catboost import CatBoostClassifier
import pandas as pd
import numpy as np
import json
import joblib
import os
from pathlib import Path

def train_catboost_v14():
    print("="*60)
    print("FightIQ V14 - CatBoost Training")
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

    # CatBoost parameters
    print("\nTraining CatBoost...")
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        eval_metric='Accuracy',
        random_seed=42,
        verbose=50,
        early_stopping_rounds=50
    )

    # Train
    model.fit(
        X_train, y_train,
        eval_set=(X_test, y_test),
        use_best_model=True
    )

    # Evaluate
    print("\nEvaluating on test set...")
    preds = model.predict_proba(X_test)[:, 1]
    pred_labels = (preds > 0.5).astype(int)
    acc = (pred_labels == y_test).mean()

    print(f"\nCatBoost V14 Accuracy: {acc:.2%}")
    print(f"Mean prediction: {preds.mean():.4f}")
    print(f"Prediction std: {preds.std():.4f}")

    # Save
    model_path = models_dir / 'catboost_v14.pkl'
    joblib.dump(model, model_path)
    print(f"\n✓ Saved: {model_path}")

    # Feature importance
    importance = model.get_feature_importance()
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': importance
    }).sort_values('importance', ascending=False)

    print("\nTop 10 Features:")
    print(feature_importance.head(10).to_string(index=False))

    return model

if __name__ == "__main__":
    train_catboost_v14()
