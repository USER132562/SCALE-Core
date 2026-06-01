"""
Fixed Quantile Threshold for Anomaly Detection

Uses a fixed threshold computed from warmup sample scores.
"""

import numpy as np


class FixedQuantileThreshold:
    """
    Fixed quantile threshold for anomaly detection
    
    Computes threshold once from warmup samples and keeps it fixed.
    This provides a stable baseline without adaptation.
    """
    
    def __init__(self, quantile=0.95, default_threshold=10.0):
        """
        Initialize fixed quantile threshold
        
        Args:
            quantile: Quantile for threshold (e.g., 0.95 = 95th percentile)
            default_threshold: Default threshold before warmup scores are set
        """
        self.quantile = quantile
        self.default_threshold = default_threshold
        
        # Fixed threshold (computed from warmup scores)
        self.threshold = default_threshold
        
        # Flag to track if threshold has been computed
        self.is_initialized = False
        
        # Statistics
        self.num_warmup_samples = 0
    
    def set_threshold_from_scores(self, warmup_scores):
        """
        Compute and set fixed threshold from warmup scores
        
        Args:
            warmup_scores: List or array of anomaly scores from warmup phase
        """
        if len(warmup_scores) == 0:
            print(f"  [WARN] No warmup scores provided, using default threshold {self.default_threshold}")
            return
        
        # Convert to numpy array
        scores = np.array(warmup_scores)
        
        # Compute quantile
        self.threshold = np.quantile(scores, self.quantile)
        self.num_warmup_samples = len(scores)
        self.is_initialized = True
        
        # Print statistics
        print(f"\n" + "="*80)
        print(f"FIXED QUANTILE THRESHOLD INITIALIZED")
        print(f"="*80)
        print(f"Quantile: {self.quantile:.2%}")
        print(f"Warmup samples: {self.num_warmup_samples}")
        print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
        print(f"Score mean: {scores.mean():.4f} ± {scores.std():.4f}")
        print(f"Fixed threshold: {self.threshold:.4f}")
        print(f"="*80 + "\n")
    
    def update(self, score):
        """
        Update threshold (no-op for fixed threshold)
        
        Args:
            score: Anomaly score (ignored)
        """
        # Fixed threshold doesn't update
        pass
    
    def get_threshold(self):
        """
        Get current threshold
        
        Returns:
            Current threshold value
        """
        return self.threshold
    
    def get_statistics(self):
        """
        Get statistics
        
        Returns:
            Dictionary with threshold statistics
        """
        return {
            'threshold': float(self.threshold),
            'num_warmup_samples': self.num_warmup_samples,
            'quantile': self.quantile,
            'is_initialized': self.is_initialized,
            'using_default': not self.is_initialized
        }
    
    def __repr__(self):
        status = "initialized" if self.is_initialized else "using default"
        return f"FixedQuantileThreshold(threshold={self.threshold:.4f}, quantile={self.quantile:.2%}, {status})"
