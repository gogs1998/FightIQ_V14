"""
FightIQ V14 - Adaptive Weighting System
Dynamic ensemble weights based on context and model performance
"""

import numpy as np
import pandas as pd
from collections import defaultdict

class AdaptiveWeightingEngine:
    """
    Compute dynamic ensemble weights based on:
    - Model agreement/disagreement
    - Prediction confidence
    - Fight characteristics
    - Recent model performance
    """

    def __init__(self, window_size=50):
        self.performance_tracker = defaultdict(list)
        self.window_size = window_size

    def compute_features(self, predictions, fight_features=None):
        """
        Extract features for weight prediction

        Args:
            predictions: Dict with 'blind', 'siam', 'lgbm', 'catboost'
            fight_features: Fight-level features (odds, weight class, etc.)

        Returns:
            Feature vector for weight computation
        """
        features = []

        # 1. Model agreement metrics
        pred_array = np.array([
            predictions.get('blind', 0.5),
            predictions.get('siam', 0.5),
            predictions.get('lgbm', 0.5),
            predictions.get('catboost', 0.5)
        ])

        features.append(np.std(pred_array))  # Disagreement
        features.append(np.max(pred_array) - np.min(pred_array))  # Range
        features.append(np.mean(pred_array))  # Average prediction

        # 2. Confidence metrics (distance from 0.5)
        for model in ['blind', 'siam', 'lgbm', 'catboost']:
            prob = predictions.get(model, 0.5)
            confidence = abs(prob - 0.5)
            features.append(confidence)

        # 3. Odds-based features (if available)
        if fight_features:
            if 'f_1_odds' in fight_features and 'f_2_odds' in fight_features:
                odds_fav = min(fight_features['f_1_odds'], fight_features['f_2_odds'])
                odds_dog = max(fight_features['f_1_odds'], fight_features['f_2_odds'])
                features.append(odds_fav)
                features.append(odds_dog / odds_fav if odds_fav > 0 else 1.0)

        # 4. Historical performance
        for model in ['blind', 'siam', 'lgbm', 'catboost']:
            if model in self.performance_tracker and self.performance_tracker[model]:
                recent_acc = np.mean(self.performance_tracker[model][-self.window_size:])
                features.append(recent_acc)
            else:
                features.append(0.65)  # Default baseline

        return np.array(features)

    def compute_weights(self, predictions, fight_features=None):
        """
        Compute adaptive weights for ensemble

        Strategy:
        - Inverse variance weighting (70%)
        - Performance-based weighting (30%)

        Returns:
            Dictionary of weights for each model
        """
        model_names = ['blind', 'siam', 'lgbm', 'catboost']
        weights = {}

        # Strategy 1: Inverse variance weighting
        # More confident predictions get higher weight
        variances = []
        for model in model_names:
            prob = predictions.get(model, 0.5)
            # Uncertainty = prob * (1 - prob), maximized at 0.5
            uncertainty = 4 * prob * (1 - prob)  # Scale to [0, 1]
            variances.append(uncertainty + 0.01)  # Avoid division by zero

        # Inverse weights (lower uncertainty = higher weight)
        inv_var_weights = 1.0 / np.array(variances)
        inv_var_weights /= inv_var_weights.sum()  # Normalize

        # Strategy 2: Performance-based adjustment
        perf_weights = []
        for model in model_names:
            if model in self.performance_tracker and self.performance_tracker[model]:
                recent_perf = self.performance_tracker[model][-self.window_size:]
                recent_acc = np.mean(recent_perf)
                perf_weights.append(max(recent_acc, 0.5))
            else:
                perf_weights.append(0.65)  # Default

        perf_weights = np.array(perf_weights)
        perf_weights /= perf_weights.sum()

        # Combine strategies (70% inverse variance, 30% performance)
        final_weights = 0.7 * inv_var_weights + 0.3 * perf_weights

        # Create weight dictionary
        for i, model in enumerate(model_names):
            weights[model] = final_weights[i]

        return weights

    def update_performance(self, model_name, correct):
        """Update rolling performance tracker"""
        if model_name not in self.performance_tracker:
            self.performance_tracker[model_name] = []

        self.performance_tracker[model_name].append(int(correct))

        # Keep only recent window (avoid memory bloat)
        if len(self.performance_tracker[model_name]) > self.window_size * 2:
            self.performance_tracker[model_name] = \
                self.performance_tracker[model_name][-self.window_size:]

    def get_performance_stats(self):
        """Get current performance statistics"""
        stats = {}
        for model, perf in self.performance_tracker.items():
            if perf:
                stats[model] = {
                    'recent_acc': np.mean(perf[-self.window_size:]),
                    'total_samples': len(perf),
                    'overall_acc': np.mean(perf)
                }
        return stats


def test_adaptive_weighting():
    """Test adaptive weighting engine"""
    print("="*60)
    print("Adaptive Weighting System - Test")
    print("="*60)

    engine = AdaptiveWeightingEngine()

    # Simulate predictions
    predictions = {
        'blind': 0.65,
        'siam': 0.70,
        'lgbm': 0.62,
        'catboost': 0.68
    }

    weights = engine.compute_weights(predictions)
    print("\nComputed Weights:")
    for model, weight in weights.items():
        print(f"  {model:10s}: {weight:.4f}")

    print(f"\nTotal weight: {sum(weights.values()):.4f}")

    # Update performance
    for model in ['blind', 'siam', 'lgbm', 'catboost']:
        for _ in range(10):
            engine.update_performance(model, np.random.random() > 0.3)

    print("\nPerformance Stats:")
    stats = engine.get_performance_stats()
    for model, stat in stats.items():
        print(f"  {model:10s}: {stat['recent_acc']:.2%} ({stat['total_samples']} samples)")

if __name__ == "__main__":
    test_adaptive_weighting()
