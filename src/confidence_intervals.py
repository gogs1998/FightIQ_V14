"""
FightIQ V14 - Confidence Intervals Module
Bootstrap-based prediction intervals for uncertainty quantification
"""

import numpy as np
from sklearn.utils import resample

class ConfidenceIntervalEstimator:
    """Generate prediction intervals using bootstrap aggregation"""

    def __init__(self, models, n_bootstrap=100, confidence_level=0.90):
        """
        Args:
            models: List of trained models
            n_bootstrap: Number of bootstrap samples
            confidence_level: CI level (0.90 = 90% interval)
        """
        self.models = models
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.alpha = (1 - confidence_level) / 2

    def predict_with_intervals(self, X):
        """
        Generate predictions with confidence intervals

        Returns:
            dict with mean_pred, lower_bound, upper_bound, std, interval_width
        """
        n_samples = len(X)
        boot_preds = np.zeros((self.n_bootstrap, n_samples))

        # Bootstrap predictions
        for i in range(self.n_bootstrap):
            # Sample models with replacement
            boot_model_idx = np.random.choice(len(self.models), size=len(self.models), replace=True)

            # Average predictions from sampled models
            model_preds = []
            for idx in boot_model_idx:
                model = self.models[idx]

                # Handle different prediction APIs
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X)
                    if len(pred.shape) > 1:
                        pred = pred[:, 1]  # Binary classification
                elif hasattr(model, 'predict'):
                    pred = model.predict(X)
                else:
                    raise ValueError(f"Model {idx} has no predict method")

                model_preds.append(pred)

            boot_preds[i] = np.mean(model_preds, axis=0)

        # Calculate statistics
        mean_pred = np.mean(boot_preds, axis=0)
        std_pred = np.std(boot_preds, axis=0)
        lower_bound = np.percentile(boot_preds, self.alpha * 100, axis=0)
        upper_bound = np.percentile(boot_preds, (1 - self.alpha) * 100, axis=0)

        return {
            'mean': mean_pred,
            'lower': lower_bound,
            'upper': upper_bound,
            'std': std_pred,
            'interval_width': upper_bound - lower_bound
        }

    def get_confidence_score(self, interval_results):
        """
        Convert interval width to confidence score (0-1)
        Narrow intervals = high confidence
        """
        width = interval_results['interval_width']
        # Inverse: smaller width = higher confidence
        # Normalize assuming max reasonable width is 0.5
        confidence = 1 - np.clip(width / 0.5, 0, 1)
        return confidence


def test_confidence_intervals():
    """Test confidence interval estimation"""
    print("Confidence Intervals module ready")
    print("Will be integrated into V14 prediction engine")

if __name__ == "__main__":
    test_confidence_intervals()
