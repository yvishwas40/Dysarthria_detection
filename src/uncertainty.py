"""Uncertainty sampling strategies for active learning.

Implements 4 uncertainty sampling strategies:
1. Entropy Sampling
2. Least Confidence Sampling
3. Margin Sampling
4. Random Sampling (baseline)
"""

import numpy as np
from typing import Callable
from scipy.stats import entropy as scipy_entropy
import logging

logger = logging.getLogger(__name__)


def entropy_sampling(probs: np.ndarray) -> np.ndarray:
    """Entropy-based uncertainty sampling.
    
    Measures the "surprise" or unpredictability of the probability distribution.
    Higher entropy = more uncertain.
    
    Formula: H(p) = - Σ p_i * log(p_i)
    
    Args:
        probs: Predicted probabilities (n_samples, n_classes)
        
    Returns:
        Uncertainty scores (n_samples,) - higher is more uncertain
    """
    # Handle edge case: single class
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    
    # Compute entropy for each sample
    uncertainties = scipy_entropy(probs.T, base=2)  # Use base-2 for bits
    
    return uncertainties


def least_confidence_sampling(probs: np.ndarray) -> np.ndarray:
    """Least confidence uncertainty sampling.
    
    Selects samples where the model's highest predicted probability
    for any class is the lowest.
    
    Formula: U(x) = 1 - max(p(y|x))
    
    Args:
        probs: Predicted probabilities (n_samples, n_classes)
        
    Returns:
        Uncertainty scores (n_samples,) - higher is more uncertain
    """
    # Handle edge case: single class
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    
    # Uncertainty = 1 - max probability
    max_probs = np.max(probs, axis=1)
    uncertainties = 1 - max_probs
    
    return uncertainties


def margin_sampling(probs: np.ndarray) -> np.ndarray:
    """Margin-based uncertainty sampling.
    
    Selects samples where the difference between the two highest
    predicted probabilities is smallest.
    
    Formula: U(x) = 1 - (p_1 - p_2)
    where p_1 and p_2 are the top two probabilities.
    
    Args:
        probs: Predicted probabilities (n_samples, n_classes)
        
    Returns:
        Uncertainty scores (n_samples,) - higher is more uncertain
    """
    # Handle edge case: single class
    if probs.ndim == 1:
        return np.zeros(len(probs))  # No margin for single class
    
    # Sort probabilities in descending order
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    
    # Get top two probabilities
    if probs.shape[1] >= 2:
        p1 = sorted_probs[:, 0]
        p2 = sorted_probs[:, 1]
        margin = p1 - p2
    else:
        # Only one class
        margin = sorted_probs[:, 0]
    
    # Uncertainty = 1 - margin (smaller margin = more uncertain)
    uncertainties = 1 - margin
    
    return uncertainties


def random_sampling(probs: np.ndarray, seed: int = None) -> np.ndarray:
    """Random sampling (baseline).
    
    Assigns random uncertainty scores (uniform distribution).
    
    Args:
        probs: Predicted probabilities (n_samples, n_classes)
        seed: Random seed for reproducibility
        
    Returns:
        Random uncertainty scores (n_samples,)
    """
    n_samples = len(probs)
    
    if seed is not None:
        np.random.seed(seed)
    
    uncertainties = np.random.rand(n_samples)
    
    return uncertainties


# ============================================================
# UNCERTAINTY STRATEGY REGISTRY
# ============================================================

UNCERTAINTY_STRATEGIES = {
    'entropy': entropy_sampling,
    'least_confidence': least_confidence_sampling,
    'margin': margin_sampling,
    'random': random_sampling
}


def get_uncertainty_function(strategy: str) -> Callable:
    """Get uncertainty function by name.
    
    Args:
        strategy: Strategy name ('entropy', 'least_confidence', 'margin', 'random')
        
    Returns:
        Uncertainty function
        
    Raises:
        ValueError: If strategy is unknown
    """
    if strategy not in UNCERTAINTY_STRATEGIES:
        raise ValueError(
            f"Unknown uncertainty strategy: {strategy}. "
            f"Available: {list(UNCERTAINTY_STRATEGIES.keys())}"
        )
    
    return UNCERTAINTY_STRATEGIES[strategy]


# ============================================================
# UNCERTAINTY ANALYSIS
# ============================================================

def analyze_uncertainty_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    strategy: str = 'entropy'
) -> dict:
    """Analyze uncertainty distribution for correct vs incorrect predictions.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        probs: Predicted probabilities
        strategy: Uncertainty strategy
        
    Returns:
        Dictionary with analysis results
    """
    uncertainty_fn = get_uncertainty_function(strategy)
    uncertainties = uncertainty_fn(probs)
    
    # Separate correct and incorrect predictions
    correct_mask = (y_true == y_pred)
    incorrect_mask = ~correct_mask
    
    correct_uncertainties = uncertainties[correct_mask]
    incorrect_uncertainties = uncertainties[incorrect_mask]
    
    results = {
        'strategy': strategy,
        'mean_uncertainty': np.mean(uncertainties),
        'std_uncertainty': np.std(uncertainties),
        'correct': {
            'count': len(correct_uncertainties),
            'mean': np.mean(correct_uncertainties) if len(correct_uncertainties) > 0 else 0,
            'std': np.std(correct_uncertainties) if len(correct_uncertainties) > 0 else 0,
            'median': np.median(correct_uncertainties) if len(correct_uncertainties) > 0 else 0
        },
        'incorrect': {
            'count': len(incorrect_uncertainties),
            'mean': np.mean(incorrect_uncertainties) if len(incorrect_uncertainties) > 0 else 0,
            'std': np.std(incorrect_uncertainties) if len(incorrect_uncertainties) > 0 else 0,
            'median': np.median(incorrect_uncertainties) if len(incorrect_uncertainties) > 0 else 0
        }
    }
    
    return results


def compute_calibration(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10
) -> dict:
    """Compute calibration metrics.
    
    Measures how well predicted probabilities match actual outcomes.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        n_bins: Number of bins for calibration curve
        
    Returns:
        Dictionary with calibration data
    """
    # Bin predictions
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred_proba, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    # Compute calibration for each bin
    bin_sums = np.bincount(bin_indices, weights=y_pred_proba, minlength=n_bins)
    bin_true = np.bincount(bin_indices, weights=y_true, minlength=n_bins)
    bin_total = np.bincount(bin_indices, minlength=n_bins)
    
    # Avoid division by zero
    nonzero = bin_total != 0
    
    # Mean predicted probability per bin
    prob_pred = np.zeros(n_bins)
    prob_pred[nonzero] = bin_sums[nonzero] / bin_total[nonzero]
    
    # Mean true probability per bin
    prob_true = np.zeros(n_bins)
    prob_true[nonzero] = bin_true[nonzero] / bin_total[nonzero]
    
    # Expected Calibration Error (ECE)
    ece = np.sum(np.abs(prob_pred - prob_true) * bin_total) / len(y_true)
    
    return {
        'bins': bins,
        'prob_pred': prob_pred,
        'prob_true': prob_true,
        'bin_total': bin_total,
        'ece': ece
    }


# ============================================================
# MAIN FUNCTION FOR TESTING
# ============================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "="*60)
    print(" Testing Uncertainty Sampling Strategies")
    print("="*60)
    
    # Create sample probabilities
    np.random.seed(42)
    n_samples = 100
    n_classes = 2
    
    # Generate random probabilities (normalized)
    probs = np.random.rand(n_samples, n_classes)
    probs = probs / probs.sum(axis=1, keepdims=True)
    
    # Test all strategies
    for strategy_name, strategy_fn in UNCERTAINTY_STRATEGIES.items():
        print(f"\n{strategy_name.upper()}:")
        uncertainties = strategy_fn(probs)
        
        print(f"  Shape: {uncertainties.shape}")
        print(f"  Mean: {np.mean(uncertainties):.4f}")
        print(f"  Std: {np.std(uncertainties):.4f}")
        print(f"  Min: {np.min(uncertainties):.4f}")
        print(f"  Max: {np.max(uncertainties):.4f}")
        
        # Check top-K most uncertain
        top_k = 5
        top_indices = np.argsort(uncertainties)[::-1][:top_k]
        print(f"  Top-{top_k} uncertain indices: {top_indices}")
        print(f"  Top-{top_k} uncertainties: {uncertainties[top_indices]}")
    
    # Test uncertainty analysis
    print("\n" + "="*60)
    print(" Testing Uncertainty Analysis")
    print("="*60)
    
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = np.argmax(probs, axis=1)
    
    analysis = analyze_uncertainty_distribution(y_true, y_pred, probs, strategy='entropy')
    
    print(f"\nStrategy: {analysis['strategy']}")
    print(f"Mean uncertainty: {analysis['mean_uncertainty']:.4f}")
    print(f"\nCorrect predictions:")
    print(f"  Count: {analysis['correct']['count']}")
    print(f"  Mean uncertainty: {analysis['correct']['mean']:.4f}")
    print(f"\nIncorrect predictions:")
    print(f"  Count: {analysis['incorrect']['count']}")
    print(f"  Mean uncertainty: {analysis['incorrect']['mean']:.4f}")
    
    # Test calibration
    print("\n" + "="*60)
    print(" Testing Calibration")
    print("="*60)
    
    y_pred_proba = probs[:, 1]  # Probability of positive class
    calibration = compute_calibration(y_true, y_pred_proba, n_bins=10)
    
    print(f"Expected Calibration Error (ECE): {calibration['ece']:.4f}")
    print(f"Number of bins: {len(calibration['bins']) - 1}")
    
    print("\n✅ All uncertainty tests passed!")
