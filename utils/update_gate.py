"""
Update Gate Module

Prevents anomaly contamination by filtering which samples can update the model.
Only high-confidence normal samples participate in training.
"""

import torch
import numpy as np


class UpdateGate:
    """
    Update gate for preventing anomaly contamination
    
    Criteria for allowing updates:
    1. Low anomaly score (likely normal)
    2. High routing confidence (expert assignment is certain)
    3. SLR above expert threshold (not drift)
    
    Samples failing these checks are categorized as:
    - 'drift': Low SLR (domain mismatch)
    - 'anomaly': High score (likely anomaly)
    - 'quarantine': Low confidence (ambiguous)
    - 'normal': Passed all checks (can update)
    """
    
    def __init__(self, score_percentile=80, min_confidence=0.5, slr_margin=1.0):
        """
        Initialize update gate
        
        Args:
            score_percentile: Percentile for score threshold (adaptive)
            min_confidence: Minimum routing confidence
            slr_margin: Margin factor for SLR threshold (0.9 = 90% of threshold)
        """
        self.score_percentile = score_percentile
        self.min_confidence = min_confidence
        self.slr_margin = slr_margin
        
        # Current thresholds (updated online)
        self.current_thresholds = {}  # {expert_id: score_threshold}
    
    def should_update(self, expert_id, score, slr_values, slr_threshold):
        """
        Decide if sample should update the expert
        
        Args:
            expert_id: Routed expert ID
            score: Anomaly score
            slr_values: List of SLR values for all experts
            slr_threshold: Expert's SLR threshold
        
        Returns:
            bool: True if should update
        """
        # Get sample category
        category = self.categorize_sample(
            expert_id, score, slr_values, slr_threshold
        )
        
        # Only normal samples can update
        return category == 'normal'
    
    def categorize_sample(self, expert_id, score, slr_values, slr_threshold):
        """
        Categorize sample for routing decision
        
        SLR = nll_0 - nll_opt (optimization improvement space)
        - Low SLR: Small optimization needed → in-domain sample
        - High SLR: Large optimization needed → domain drift
        
        Args:
            expert_id: Routed expert ID
            score: Anomaly score
            slr_values: List of SLR values for all experts
            slr_threshold: Expert's SLR threshold (high percentile, e.g., 90th)
        
        Returns:
            'normal', 'drift', 'anomaly', or 'quarantine'
        """
        expert_slr = slr_values[expert_id]
        
        # Priority 1: Check drift (high SLR = large optimization space = domain shift)
        # SLR = nll_0 - nll_opt: High value means sample needs significant adaptation
        # Use margin to avoid rejecting borderline samples
        if expert_slr > slr_threshold * (2.0 - self.slr_margin):  # If margin=0.9, check if slr > threshold*1.1
            return 'drift'
        
        # Priority 2: Check anomaly score
        if expert_id in self.current_thresholds:
            threshold = self.current_thresholds[expert_id]
            if score > threshold:
                return 'anomaly'
        else:
            # No threshold yet (early stage), use high fixed threshold
            if score > 10.0:  # Very conservative
                return 'anomaly'
        
        # Priority 3: Check routing confidence
        confidence = self._compute_confidence(slr_values, expert_id)
        if confidence < self.min_confidence:
            return 'quarantine'
        
        # Passed all checks
        return 'normal'
    
    def _compute_confidence(self, slr_values, expert_id):
        """
        Compute routing confidence
        
        Confidence = (second_best_slr - best_slr) / (second_best_slr + eps)
        
        Note: Lower SLR = better match, so we want second_best > best
        
        High confidence: Best expert significantly lower than others
        Low confidence: Multiple experts have similar SLR
        
        Args:
            slr_values: List of SLR values
            expert_id: Selected expert
        
        Returns:
            Confidence score [0, 1]
        """
        if len(slr_values) == 1:
            return 1.0  # Only one expert, fully confident
        
        sorted_slr = sorted(slr_values)  # Sort ascending (lower = better)
        best_slr = sorted_slr[0]
        second_best_slr = sorted_slr[1]
        
        # Confidence: relative gap
        if second_best_slr <= 0:
            return 0.0  # Ambiguous
        
        confidence = (second_best_slr - best_slr) / (second_best_slr + 1e-6)
        
        # Normalize to [0, 1]
        confidence = np.clip(confidence, 0.0, 1.0)
        
        return confidence
    
    def update_threshold(self, expert_id, score):
        """
        Update score threshold for expert (online adaptive)
        
        Args:
            expert_id: Expert ID
            score: New score from normal sample
        """
        # Will be handled by AdaptiveThreshold class
        # This method is a placeholder for integration
        pass
    
    def set_threshold(self, expert_id, threshold):
        """
        Set score threshold for expert
        
        Args:
            expert_id: Expert ID
            threshold: Score threshold
        """
        self.current_thresholds[expert_id] = threshold
    
    def get_threshold(self, expert_id):
        """Get current threshold for expert"""
        return self.current_thresholds.get(expert_id, float('inf'))
    
    def __repr__(self):
        return (f"UpdateGate(score_pct={self.score_percentile}, "
                f"min_conf={self.min_confidence}, "
                f"experts={len(self.current_thresholds)})")


class AdaptiveThreshold:
    """
    Adaptive anomaly score threshold (per expert)
    
    Maintains sliding window of recent scores and computes
    percentile-based threshold. Adapts to each expert's score distribution.
    """
    
    def __init__(self, percentile=95, window_size=200, min_samples=20):
        """
        Initialize adaptive threshold
        
        Args:
            percentile: Percentile for threshold (e.g., 95 = 95th percentile)
            window_size: Sliding window size
            min_samples: Minimum samples before threshold is valid
        """
        self.percentile = percentile
        self.window_size = window_size
        self.min_samples = min_samples
        
        # Score history per expert
        self.score_history = {}  # {expert_id: deque}
    
    def update(self, expert_id, score):
        """
        Update score history for expert
        
        Args:
            expert_id: Expert ID
            score: Anomaly score from normal sample
        """
        from collections import deque
        
        if expert_id not in self.score_history:
            self.score_history[expert_id] = deque(maxlen=self.window_size)
        
        self.score_history[expert_id].append(score)
    
    def get_threshold(self, expert_id):
        """
        Get current threshold for expert
        
        Args:
            expert_id: Expert ID
        
        Returns:
            Threshold value (or inf if insufficient data)
        """
        if expert_id not in self.score_history:
            return float('inf')
        
        history = list(self.score_history[expert_id])
        
        if len(history) < self.min_samples:
            return float('inf')  # Not enough data, accept all
        
        threshold = np.percentile(history, self.percentile)
        return threshold
    
    def get_statistics(self, expert_id):
        """Get statistics for expert's score history"""
        if expert_id not in self.score_history:
            return None
        
        history = list(self.score_history[expert_id])
        
        if len(history) == 0:
            return None
        
        return {
            'count': len(history),
            'mean': np.mean(history),
            'std': np.std(history),
            'min': np.min(history),
            'max': np.max(history),
            'median': np.median(history),
            f'{self.percentile}th': np.percentile(history, self.percentile)
        }
    
    def __repr__(self):
        total_scores = sum(len(h) for h in self.score_history.values())
        return f"AdaptiveThreshold(percentile={self.percentile}, experts={len(self.score_history)}, total_scores={total_scores})"
