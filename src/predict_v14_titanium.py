"""
FightIQ V14 Titanium - Main Prediction Engine
Unified inference with all V14 features
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import V14 modules
from adaptive_weighting import AdaptiveWeightingEngine
from confidence_intervals import ConfidenceIntervalEstimator
from risk_manager import RiskManager

class FightIQ_V14_Engine:
    """
    FightIQ V14 Titanium Prediction Engine

    Features:
    - 4 model ensemble (XGB Blind/Aware, LightGBM, CatBoost)
    - Adaptive weighting
    - Confidence intervals
    - Calibration (optional)
    - Risk-adjusted bet sizing
    """

    def __init__(self, root_dir=None, use_calibration=False):
        print("="*70)
        print("FightIQ V14 Titanium - Initializing Prediction Engine")
        print("="*70)

        # Set paths
        if root_dir is None:
            root_dir = Path(__file__).parent.parent
        else:
            root_dir = Path(root_dir)

        self.root_dir = root_dir
        self.models_dir = root_dir / 'models' / 'v14'
        self.use_calibration = use_calibration

        # Load models
        self._load_models()

        # Initialize adaptive weighting
        self.weighting_engine = AdaptiveWeightingEngine(window_size=50)
        print("✓ Adaptive weighting engine initialized")

        # Initialize confidence intervals
        # Use models with same feature set (LightGBM and CatBoost)
        # XGBoost Blind uses different features (no odds)
        self.ci_estimator = ConfidenceIntervalEstimator(
            models=[self.lgbm, self.catboost],
            n_bootstrap=50,  # Reduced for speed
            confidence_level=0.90
        )
        print("✓ Confidence interval estimator initialized")

        # Initialize risk manager
        self.risk_manager = RiskManager()

        # Load calibrator if available
        self.calibrator = None
        if use_calibration:
            calibrator_path = self.models_dir / 'calibrator_v14.pkl'
            if calibrator_path.exists():
                self.calibrator = joblib.load(calibrator_path)
                print(f"✓ Loaded: {calibrator_path.name}")
            else:
                print("⚠️  Calibrator not found, using raw probabilities")

        print("="*70)
        print("✓ V14 Engine Ready!")
        print("="*70)

    def _load_models(self):
        """Load all V14 models"""
        print("\nLoading models...")

        # XGBoost Blind (optimized)
        xgb_path = self.models_dir / 'xgb_v14_blind_optimized.pkl'
        self.xgb_blind = joblib.load(xgb_path)
        print(f"✓ Loaded: {xgb_path.name}")

        # XGBoost Odds-Aware (retrained - not optimized separately)
        xgb_aware_path = self.models_dir / 'xgb_v14_aware_retrained.pkl'
        self.xgb_aware = joblib.load(xgb_aware_path)
        print(f"✓ Loaded: {xgb_aware_path.name}")

        # LightGBM (optimized)
        lgbm_path = self.models_dir / 'lgbm_v14_optimized.pkl'
        self.lgbm = joblib.load(lgbm_path)
        print(f"✓ Loaded: {lgbm_path.name}")

        # CatBoost (optimized)
        catboost_path = self.models_dir / 'catboost_v14_optimized.pkl'
        self.catboost = joblib.load(catboost_path)
        print(f"✓ Loaded: {catboost_path.name}")

        # Siamese Network
        self._load_siamese()

        # Load features
        features_path = self.root_dir / 'allowed_features.json'
        with open(features_path) as f:
            self.features = json.load(f)
        print(f"✓ Loaded {len(self.features)} features")

    def _load_siamese(self):
        """Load Siamese network"""
        import torch
        import torch.nn as nn

        # Enhanced Siamese network architecture (V14 - 128-dim hidden, 2-layer LSTM, dropout)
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

        # Load enhanced model weights
        siam_path = self.models_dir / 'siamese_v14_enhanced.pth'
        scaler_path = self.models_dir / 'siamese_scaler_v14_enhanced.pkl'

        # Load state dict to get dimensions
        device = torch.device('cpu')
        state_dict = torch.load(siam_path, map_location=device)

        # Infer dimensions from state dict
        input_dim = state_dict['encoder.0.weight'].shape[1]
        seq_input_dim = state_dict['seq_encoder.lstm.weight_ih_l0'].shape[1] if 'seq_encoder.lstm.weight_ih_l0' in state_dict else 0

        # Initialize model with correct dimensions (128 hidden dim for V14)
        self.siamese_model = SiameseMatchupNet(input_dim, seq_input_dim, 128).to(device)
        self.siamese_model.load_state_dict(state_dict)
        self.siamese_model.eval()

        # Load scaler and features
        self.siamese_scaler = joblib.load(scaler_path)

        # Load siamese features (V14 enhanced version)
        features_path = self.models_dir / 'siamese_features_v14.json'
        with open(features_path) as f:
            self.siamese_features = json.load(f)

        self.siamese_device = device
        self.siamese_input_dim = input_dim
        self.siamese_seq_dim = seq_input_dim

        print(f"✓ Loaded: {siam_path.name} (input_dim={input_dim}, seq_dim={seq_input_dim})")

    def _predict_siamese(self, df):
        """Generate Siamese network predictions"""
        import torch

        # Prepare f1 and f2 data using siamese features
        pairs = []
        for i in range(0, len(self.siamese_features), 2):
            if i+1 < len(self.siamese_features):
                pairs.append((self.siamese_features[i], self.siamese_features[i+1]))

        # Extract f1 and f2 features
        f1_features = [p[0] for p in pairs if p[0] in df.columns]
        f2_features = [p[1] for p in pairs if p[1] in df.columns]

        f1_data = df[f1_features].fillna(0).values
        f2_data = df[f2_features].fillna(0).values

        # Scale data
        f1_scaled = self.siamese_scaler.transform(f1_data)
        f2_scaled = self.siamese_scaler.transform(f2_data)

        # Create dummy sequence data (simplified - no temporal sequences available)
        seq_f1 = np.zeros((len(df), 5, self.siamese_seq_dim))
        seq_f2 = np.zeros((len(df), 5, self.siamese_seq_dim))

        # Convert to tensors
        f1_tensor = torch.FloatTensor(f1_scaled).to(self.siamese_device)
        f2_tensor = torch.FloatTensor(f2_scaled).to(self.siamese_device)
        seq_f1_tensor = torch.FloatTensor(seq_f1).to(self.siamese_device)
        seq_f2_tensor = torch.FloatTensor(seq_f2).to(self.siamese_device)

        # Predict
        with torch.no_grad():
            predictions = self.siamese_model(f1_tensor, f2_tensor, seq_f1_tensor, seq_f2_tensor)

        return predictions.cpu().numpy()

    def predict(self, df, return_intervals=True, calculate_bets=True):
        """
        Generate predictions with all V14 features

        Args:
            df: DataFrame with fight data
            return_intervals: Include confidence intervals
            calculate_bets: Calculate recommended bet sizes

        Returns:
            DataFrame with predictions, weights, intervals, bet recommendations
        """
        print(f"\nGenerating predictions for {len(df)} fights...")

        # Prepare features - only use columns that exist in df
        available_features = [f for f in self.features if f in df.columns]
        X = df[available_features].fillna(0)

        # For blind model, exclude odds features
        odds_features = ['f_1_odds', 'f_2_odds', 'diff_odds']
        blind_features = [f for f in available_features if f not in odds_features]
        X_blind = df[blind_features].fillna(0)

        print(f"Using {len(available_features)}/{len(self.features)} features")
        print(f"Blind model: {len(blind_features)} features (no odds)")

        # Get base model predictions
        print("Computing base model predictions...")

        # Get predictions from all 5 models (all as probabilities)
        p_xgb_blind = self.xgb_blind.predict_proba(X_blind)[:, 1]
        p_xgb_aware = self.xgb_aware.predict_proba(X)[:, 1]
        p_lgbm = self.lgbm.predict_proba(X)[:, 1]
        p_catboost = self.catboost.predict_proba(X)[:, 1]
        p_siam = self._predict_siamese(df)

        # Build results
        results = []

        for i in range(len(df)):
            # Individual predictions from all 5 models
            predictions = {
                'blind': p_xgb_blind[i],
                'aware': p_xgb_aware[i],
                'siam': p_siam[i],
                'lgbm': p_lgbm[i],
                'catboost': p_catboost[i]
            }

            # OPTIMIZED ENSEMBLE: All 4 boosting models with equal weighting (70.90% accuracy)
            # Uses all 4 boosting models (Blind, Aware, LightGBM, CatBoost) - no Siamese
            # This configuration achieved 70.90% vs V12's 71.07% (only -0.17% gap)
            p_ensemble = (
                0.25 * predictions['blind'] +
                0.25 * predictions['aware'] +
                0.25 * predictions['lgbm'] +
                0.25 * predictions['catboost']
            )

            # Keep weights for tracking (now fixed at 0.25 each for top 4)
            weights = {
                'blind': 0.25,
                'aware': 0.25,
                'siam': 0.0,  # Not included in optimized ensemble
                'lgbm': 0.25,
                'catboost': 0.25
            }

            # Apply calibration if available
            p_calibrated = p_ensemble
            if self.calibrator:
                p_calibrated = self.calibrator.transform([p_ensemble])[0]

            results.append({
                'p_xgb_blind': predictions['blind'],
                'p_xgb_aware': predictions['aware'],
                'p_siam': predictions['siam'],
                'p_lgbm': predictions['lgbm'],
                'p_catboost': predictions['catboost'],
                'p_ensemble': p_ensemble,
                'p_calibrated': p_calibrated,
                'w_blind': weights['blind'],
                'w_aware': weights['aware'],
                'w_siam': weights['siam'],
                'w_lgbm': weights['lgbm'],
                'w_catboost': weights['catboost']
            })

        # Convert to DataFrame
        results_df = pd.DataFrame(results)

        # Add confidence intervals
        if return_intervals:
            print("Computing confidence intervals...")
            ci_results = self.ci_estimator.predict_with_intervals(X)
            results_df['ci_mean'] = ci_results['mean']
            results_df['ci_lower'] = ci_results['lower']
            results_df['ci_upper'] = ci_results['upper']
            results_df['ci_width'] = ci_results['interval_width']
            results_df['confidence_score'] = 1 - np.clip(ci_results['interval_width'] / 0.5, 0, 1)

        # Add original data
        for col in df.columns:
            if col not in results_df.columns:
                results_df[col] = df[col].values

        # Calculate betting recommendations
        if calculate_bets and 'f_1_odds' in df.columns and 'f_2_odds' in df.columns:
            print("Calculating bet recommendations...")
            results_df = self._calculate_bets(results_df)

        print(f"✓ Generated {len(results_df)} predictions")

        return results_df

    def _calculate_bets(self, df):
        """Calculate bet recommendations with risk management"""

        bet_picks = []
        bet_edges = []
        bet_stakes = []

        for _, row in df.iterrows():
            prob = row['p_calibrated']
            confidence = row.get('confidence_score', 1.0)

            # Determine pick
            if prob > 0.5:
                pick_prob = prob
                pick_odds = row['f_1_odds']
                pick_fighter = row.get('f_1_name', 'Fighter 1')
            else:
                pick_prob = 1 - prob
                pick_odds = row['f_2_odds']
                pick_fighter = row.get('f_2_name', 'Fighter 2')

            # Calculate edge
            implied_prob = 1.0 / pick_odds if pick_odds > 0 else 0
            edge = pick_prob - implied_prob

            # Calculate recommended stake (assume $1000 bankroll)
            bankroll = 1000
            stake = self.risk_manager.calculate_position_size(
                bankroll, edge, pick_odds, confidence
            )

            bet_picks.append(pick_fighter)
            bet_edges.append(edge)
            bet_stakes.append(stake)

        df['pick'] = bet_picks
        df['edge'] = bet_edges
        df['recommended_stake'] = bet_stakes

        return df

    def backtest(self, df, initial_bankroll=1000):
        """
        Run backtest simulation

        Args:
            df: DataFrame with fight data and targets
            initial_bankroll: Starting bankroll

        Returns:
            Dictionary with performance metrics
        """
        print(f"\n{'='*70}")
        print("Running V14 Backtest")
        print(f"{'='*70}")

        # Get predictions
        preds = self.predict(df, return_intervals=True, calculate_bets=True)

        # Filter for bets (edge > 2%, stake > 0)
        bet_mask = (preds['edge'] > 0.02) & (preds['recommended_stake'] > 0)
        bets = preds[bet_mask].copy()

        print(f"\nTotal fights: {len(df)}")
        print(f"Bets placed: {len(bets)} ({len(bets)/len(df)*100:.1f}%)")

        if len(bets) == 0:
            print("⚠️  No bets placed (no positive edges found)")
            return None

        # Simulate betting
        bankroll = initial_bankroll
        bankroll_history = [bankroll]

        wins = 0
        losses = 0

        for _, bet in bets.iterrows():
            stake = bet['recommended_stake']

            # Determine if bet won
            if bet['p_calibrated'] > 0.5:
                # Bet on Fighter 1
                won = bet['target'] == 1
                odds = bet['f_1_odds']
            else:
                # Bet on Fighter 2
                won = bet['target'] == 0
                odds = bet['f_2_odds']

            # Update bankroll
            if won:
                bankroll += stake * (odds - 1)
                wins += 1
            else:
                bankroll -= stake
                losses += 1

            bankroll_history.append(bankroll)

        # Calculate metrics
        final_bankroll = bankroll
        profit = final_bankroll - initial_bankroll
        roi = (profit / initial_bankroll) * 100

        # Drawdown
        peak = initial_bankroll
        max_dd = 0
        for br in bankroll_history:
            if br > peak:
                peak = br
            dd = (peak - br) / peak
            if dd > max_dd:
                max_dd = dd

        # Win rate
        win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0

        # Results
        results = {
            'initial_bankroll': initial_bankroll,
            'final_bankroll': final_bankroll,
            'profit': profit,
            'roi': roi,
            'total_bets': len(bets),
            'wins': wins,
            'losses': losses,
            'win_rate': win_rate,
            'max_drawdown': max_dd * 100,
            'bankroll_history': bankroll_history
        }

        # Print summary
        print(f"\n{'='*70}")
        print("BACKTEST RESULTS")
        print(f"{'='*70}")
        print(f"Initial Bankroll:  ${initial_bankroll:,.2f}")
        print(f"Final Bankroll:    ${final_bankroll:,.2f}")
        print(f"Profit:            ${profit:,.2f}")
        print(f"ROI:               {roi:,.1f}%")
        print(f"Total Bets:        {len(bets)}")
        print(f"Wins:              {wins} ({win_rate*100:.1f}%)")
        print(f"Losses:            {losses}")
        print(f"Max Drawdown:      {max_dd*100:.1f}%")
        print(f"{'='*70}")

        return results


def test_v14_engine():
    """Test V14 prediction engine"""
    print("\n" + "="*70)
    print("Testing FightIQ V14 Titanium Prediction Engine")
    print("="*70)

    # Initialize engine
    engine = FightIQ_V14_Engine()

    # Load test data
    data_path = Path(__file__).parent.parent / 'data' / 'clean_data.csv'
    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])

    # Test on 2024+ holdout
    test_df = df[df['event_date'] >= '2024-01-01'].copy()

    print(f"\nTest set: {len(test_df)} fights from 2024+")

    # Generate predictions
    predictions = engine.predict(test_df, return_intervals=True, calculate_bets=True)

    # Calculate accuracy (uncalibrated ensemble)
    correct_ensemble = ((predictions['p_ensemble'] > 0.5) == predictions['target']).sum()
    accuracy_ensemble = correct_ensemble / len(predictions)

    # Calculate accuracy (calibrated)
    correct_calibrated = ((predictions['p_calibrated'] > 0.5) == predictions['target']).sum()
    accuracy_calibrated = correct_calibrated / len(predictions)

    print(f"\n{'='*70}")
    print(f"V14 ENSEMBLE ACCURACY (Uncalibrated): {accuracy_ensemble:.2%}")
    print(f"V14 ENSEMBLE ACCURACY (Calibrated):   {accuracy_calibrated:.2%}")
    print(f"Correct predictions: {correct_ensemble}/{len(predictions)} (uncalibrated)")
    print(f"{'='*70}")

    # Show sample predictions
    print("\nSample Predictions:")
    sample_cols = ['f_1_name', 'f_2_name', 'p_xgb_blind', 'p_xgb_aware', 'p_lgbm',
                   'p_catboost', 'p_ensemble', 'p_calibrated',
                   'pick', 'edge']
    sample = predictions.head(5)[[c for c in sample_cols if c in predictions.columns]]
    print(sample.to_string(index=False))

    # Run backtest
    backtest_results = engine.backtest(test_df, initial_bankroll=1000)

    return engine, predictions, backtest_results


if __name__ == "__main__":
    test_v14_engine()
