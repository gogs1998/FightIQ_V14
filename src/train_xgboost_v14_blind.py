"""
Train XGBoost Blind Model for V14
No odds features - pure fighter stats only
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
import joblib
import json
from pathlib import Path

def train_xgboost_blind_v14():
    print("="*70)
    print("Training XGBoost Blind V14 (No Odds Features)")
    print("="*70)

    # Load data
    data_path = Path(__file__).parent.parent / 'data' / 'clean_data.csv'
    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])

    # Load allowed features
    features_path = Path(__file__).parent.parent / 'allowed_features.json'
    with open(features_path) as f:
        all_features = json.load(f)

    # Remove odds features for blind model
    odds_features = ['f_1_odds', 'f_2_odds', 'diff_odds', 'f_1_ev', 'f_2_ev']
    blind_features = [f for f in all_features if f not in odds_features and f in df.columns]

    print(f"Using {len(blind_features)} blind features (no odds)")

    # Time-based split
    split_date = '2024-01-01'
    train_df = df[df['event_date'] < split_date].copy()
    test_df = df[df['event_date'] >= split_date].copy()

    print(f"Training set: {len(train_df)} fights (pre-2024)")
    print(f"Test set: {len(test_df)} fights (2024+)")

    # Prepare features
    X_train = train_df[blind_features].fillna(0)
    y_train = train_df['target']
    X_test = test_df[blind_features].fillna(0)
    y_test = test_df['target']

    # XGBoost parameters (same as V12)
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 200,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 1,
        'gamma': 0,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'seed': 42
    }

    # Train model
    print("\nTraining XGBoost Blind...")
    model = xgb.XGBClassifier(**params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # Evaluate
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    train_acc = (train_preds == y_train).mean()
    test_acc = (test_preds == y_test).mean()

    print(f"\nResults:")
    print(f"  Training Accuracy: {train_acc:.2%}")
    print(f"  Test Accuracy: {test_acc:.2%}")

    # Feature importance
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': blind_features,
        'importance': importance
    }).sort_values('importance', ascending=False)

    print(f"\nTop 10 Important Features:")
    for i, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']:40s}: {row['importance']:.1f}")

    # Save model
    output_path = Path(__file__).parent.parent / 'models' / 'v14' / 'xgb_v14_blind_retrained.pkl'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    print(f"\n✓ Model saved to: {output_path.name}")

    return model

if __name__ == "__main__":
    train_xgboost_blind_v14()
