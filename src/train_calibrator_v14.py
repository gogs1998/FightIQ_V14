"""
Train Calibration Layer for V14 Titanium
Uses 2023 data as calibration set
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import sys
import os

# Add src directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from calibration import ProbabilityCalibrator
from predict_v14_titanium import FightIQ_V14_Engine

def train_calibrator():
    print("="*70)
    print("Training V14 Calibration Layer")
    print("="*70)

    # Load data
    root_dir = Path(script_dir).parent
    data_path = root_dir / 'data' / 'clean_data.csv'
    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])

    # Use 2023 as calibration set
    calibration_df = df[(df['event_date'] >= '2023-01-01') & (df['event_date'] < '2024-01-01')].copy()

    print(f"Calibration set: {len(calibration_df)} fights from 2023")

    # Initialize V14 engine
    print("\nInitializing V14 engine...")
    engine = FightIQ_V14_Engine()

    # Generate predictions on calibration set
    print("\nGenerating predictions on calibration set...")
    predictions = engine.predict(calibration_df, return_intervals=False, calculate_bets=False)

    # Extract ensemble predictions and targets
    p_ensemble = predictions['p_ensemble'].values
    y_true = calibration_df['target'].values

    # Train calibrator
    print("\nTraining isotonic regression calibrator...")
    calibrator = ProbabilityCalibrator()
    calibrator.fit(p_ensemble, y_true)

    print(f"\nCalibration Results:")
    print(f"  Brier Score Before: {calibrator.brier_before:.4f}")
    print(f"  Brier Score After:  {calibrator.brier_after:.4f}")
    print(f"  Improvement: {(calibrator.brier_before - calibrator.brier_after):.4f}")

    # Save calibrator
    output_path = root_dir / 'models' / 'v14' / 'calibrator_v14.pkl'
    joblib.dump(calibrator, output_path)
    print(f"\n✓ Calibrator saved to: {output_path.name}")

    return calibrator

if __name__ == "__main__":
    train_calibrator()
