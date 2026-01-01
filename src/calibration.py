"""
FightIQ V14 - Probability Calibration Module
Improves probability calibration using isotonic regression
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

class ProbabilityCalibrator:
    """Calibrate ensemble predictions to observed frequencies"""

    def __init__(self):
        self.calibrator = IsotonicRegression(out_of_bounds='clip')
        self.is_fitted = False
        self.brier_before = None
        self.brier_after = None

    def fit(self, predictions, targets):
        """
        Fit calibrator on validation set

        Args:
            predictions: Array of predicted probabilities
            targets: Array of true labels (0 or 1)
        """
        self.calibrator.fit(predictions, targets)
        self.is_fitted = True
        self.brier_before = brier_score_loss(targets, predictions)
        cal_preds = self.transform(predictions)
        self.brier_after = brier_score_loss(targets, cal_preds)

        print(f"Brier Score - Before: {self.brier_before:.4f}, After: {self.brier_after:.4f}")
        print(f"Improvement: {(self.brier_before - self.brier_after):.4f}")

        return self

    def transform(self, predictions):
        """Apply calibration to new predictions"""
        if not self.is_fitted:
            raise ValueError("Calibrator not fitted yet")
        return self.calibrator.transform(predictions)

    def fit_transform(self, predictions, targets):
        """Fit and transform in one step"""
        self.fit(predictions, targets)
        return self.transform(predictions)

    def plot_calibration_curve(self, predictions, targets, n_bins=10, save_path=None):
        """Generate calibration plot"""
        prob_true, prob_pred = calibration_curve(targets, predictions, n_bins=n_bins, strategy='uniform')

        plt.figure(figsize=(10, 6))
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
        plt.plot(prob_pred, prob_true, 'o-', label='Before Calibration',
                linewidth=2, markersize=8, color='red', alpha=0.7)

        if self.is_fitted:
            cal_preds = self.transform(predictions)
            prob_true_cal, prob_pred_cal = calibration_curve(targets, cal_preds, n_bins=n_bins, strategy='uniform')
            plt.plot(prob_pred_cal, prob_true_cal, 's-', label='After Calibration',
                    linewidth=2, markersize=8, color='green', alpha=0.7)

        plt.xlabel('Predicted Probability', fontsize=12)
        plt.ylabel('Observed Frequency', fontsize=12)
        plt.title('Calibration Curve - FightIQ V14', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved calibration plot: {save_path}")
        plt.close()

    def save(self, path):
        """Save calibrator to disk"""
        joblib.dump(self.calibrator, path)
        print(f"✓ Calibrator saved to {path}")

    @classmethod
    def load(cls, path):
        """Load calibrator from disk"""
        instance = cls()
        instance.calibrator = joblib.load(path)
        instance.is_fitted = True
        return instance

def calibrate_ensemble_v14():
    """Calibrate V14 ensemble on validation set"""
    print("="*60)
    print("FightIQ V14 - Calibration Training")
    print("="*60)

    # Note: This will be called after all models are trained
    # For now, create a placeholder that can be called later

    print("\nCalibration module ready.")
    print("Will be trained after ensemble predictions are generated.")

    return ProbabilityCalibrator()

if __name__ == "__main__":
    calibrate_ensemble_v14()
