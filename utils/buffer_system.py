"""
Buffer System for Online Anomaly Detection

Simplified to only use Drift Buffer for domain drift detection and new expert creation.
"""

import torch
import numpy as np
from collections import deque


class DriftBuffer:
    """
    Drift candidate buffer
    
    Accumulates samples that don't fit existing experts well.
    When buffer is full and samples are temporally continuous,
    trigger new expert creation.
    """
    
    def __init__(self, max_size=50, temporal_threshold=2.0):
        """
        Initialize drift buffer
        
        Args:
            max_size: Maximum number of samples
            temporal_threshold: Threshold for temporal continuity check
        """
        self.max_size = max_size
        self.temporal_threshold = temporal_threshold
        self.buffer = deque(maxlen=max_size)
    
    def add(self, sample, timestep, slr_value=None, metadata=None):
        """
        Add drift candidate
        
        Args:
            sample: Sample tensor
            timestep: Timestep index
            slr_value: SLR value (for analysis)
            metadata: Additional info (expert_id, score, etc.)
        """
        if isinstance(sample, torch.Tensor):
            sample = sample.cpu()
        
        item = {
            'sample': sample,
            'timestep': timestep,
            'slr': slr_value,
            'metadata': metadata or {}
        }
        
        self.buffer.append(item)
    
    def is_ready_for_expert_creation(self):
        """
        Check if buffer is ready for new expert creation
        
        Criteria:
        1. Buffer is full (enough samples)
        2. Samples are temporally continuous (not isolated anomalies)
        
        Returns:
            (ready, continuity_ratio)
        """
        if len(self.buffer) < self.max_size:
            return False, 0.0
        
        # Check temporal continuity
        timesteps = [item['timestep'] for item in self.buffer]
        timesteps_sorted = sorted(timesteps)
        
        # Use recent K samples for continuity check
        recent_k = min(int(self.max_size * 0.8), len(timesteps_sorted))
        recent_k = max(recent_k, 10)
        
        recent_timesteps = timesteps_sorted[-recent_k:]
        time_span = recent_timesteps[-1] - recent_timesteps[0]
        expected_span = recent_k
        
        # Continuity ratio: actual_span / expected_span
        # - Ratio ≈ 1.0: perfectly continuous (consecutive samples)
        # - Ratio < 2.0: reasonably continuous (good for new expert)
        # - Ratio >> 1/threshold: sparse (likely isolated anomalies)
        continuity_ratio = time_span / expected_span if expected_span > 0 else float('inf')
        
        # Ready if samples are continuous enough
        # temporal_threshold = 0.3 means "sample density ≥ 30%"
        # Trigger condition: continuity_ratio < 1/temporal_threshold
        # e.g., threshold=0.3 → trigger if ratio < 3.33 (samples within 3.33x expected span)
        max_allowed_ratio = 1.0 / self.temporal_threshold if self.temporal_threshold > 0 else float('inf')
        ready = continuity_ratio < max_allowed_ratio
        
        return ready, continuity_ratio
    
    def get_samples(self):
        """
        Get all samples for new expert initialization
        
        Returns:
            List of sample tensors
        """
        return [item['sample'] for item in self.buffer]
    
    def get_size(self):
        """Get buffer size"""
        return len(self.buffer)
    
    def clear(self):
        """Clear buffer"""
        self.buffer.clear()
    
    def get_statistics(self):
        """Get buffer statistics"""
        if len(self.buffer) == 0:
            return {
                'size': 0,
                'max_size': self.max_size,
                'avg_slr': None,
                'timestep_range': None
            }
        
        timesteps = [item['timestep'] for item in self.buffer]
        slr_values = [item['slr'] for item in self.buffer if item['slr'] is not None]
        
        return {
            'size': len(self.buffer),
            'max_size': self.max_size,
            'avg_slr': np.mean(slr_values) if len(slr_values) > 0 else None,
            'timestep_range': (min(timesteps), max(timesteps))
        }
    
    def __repr__(self):
        ready, ratio = self.is_ready_for_expert_creation()
        return f"DriftBuffer(size={len(self.buffer)}/{self.max_size}, ready={ready}, continuity={ratio:.2f})"


class BufferSystem:
    """
    Simplified buffer system with only Drift Buffer
    """
    
    def __init__(self, drift_max_size=50, drift_temporal_threshold=2.0):
        """
        Initialize buffer system
        
        Args:
            drift_max_size: Max samples in drift buffer
            drift_temporal_threshold: Temporal continuity threshold for drift
        """
        self.drift_buffer = DriftBuffer(
            max_size=drift_max_size, 
            temporal_threshold=drift_temporal_threshold
        )
    
    def add_drift(self, sample, timestep, slr_value=None, metadata=None):
        """Add drift candidate"""
        self.drift_buffer.add(sample, timestep, slr_value, metadata)
    
    def get_statistics(self):
        """Get statistics for drift buffer"""
        return {
            'drift': self.drift_buffer.get_statistics()
        }
    
    def __repr__(self):
        return f"BufferSystem({self.drift_buffer})"
