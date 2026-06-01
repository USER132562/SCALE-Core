"""
Global Adaptive Threshold for Anomaly Detection

Maintains a single global threshold for anomaly scores across all experts.
"""

import numpy as np
from collections import deque


class GlobalAdaptiveThreshold:
    """
    Global adaptive threshold for anomaly detection
    
    Maintains a single threshold based on score history from all experts.
    This ensures consistent anomaly detection across different domains.
    """
    
    def __init__(self, percentile=95, window_size=200, min_samples=20):
        """
        Initialize global adaptive threshold
        
        Args:
            percentile: Percentile for threshold (e.g., 95 = 95th percentile)
            window_size: Size of sliding window for score history
            min_samples: Minimum samples before using adaptive threshold
        """
        self.percentile = percentile
        self.window_size = window_size
        self.min_samples = min_samples
        
        # Global score history (across all experts)
        self.score_history = deque(maxlen=window_size)
        
        # Conservative default threshold (used when insufficient samples)
        self.default_threshold = 10.0
    
    def update(self, score):
        """
        Update threshold with new score
        
        Args:
            score: Anomaly score
        """
        self.score_history.append(score)
    
    def get_threshold(self):
        """
        Get current threshold
        
        Returns:
            Current threshold value
        """
        if len(self.score_history) < self.min_samples:
            # Not enough samples yet, use conservative default
            return self.default_threshold
        
        # Use percentile of score history
        return np.percentile(list(self.score_history), self.percentile)
    
    def get_statistics(self):
        """
        Get statistics
        
        Returns:
            Dictionary with threshold statistics
        """
        if len(self.score_history) == 0:
            return {
                'threshold': self.default_threshold,
                'num_samples': 0,
                'using_default': True
            }
        
        threshold = self.get_threshold()
        return {
            'threshold': float(threshold),
            'num_samples': len(self.score_history),
            'using_default': len(self.score_history) < self.min_samples,
            'mean_score': float(np.mean(list(self.score_history))),
            'std_score': float(np.std(list(self.score_history)))
        }
    
    def __repr__(self):
        threshold = self.get_threshold()
        return f"GlobalAdaptiveThreshold(threshold={threshold:.4f}, samples={len(self.score_history)}/{self.window_size})"
