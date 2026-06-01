"""
Expert Statistics (Incremental Maintenance)

Maintains expert-specific statistics using online/incremental algorithms.
No need to re-scan historical data.
"""

import torch
import numpy as np
from collections import deque


class ExpertStatistics:
    """
    Per-expert statistics with incremental updates
    
    Maintains:
    1. SLR statistics (for drift detection)
    2. Style feature (z_s) statistics (for MAP prior)
    3. Usage statistics
    
    All statistics updated incrementally (no historical re-computation).
    """
    
    def __init__(self, latent_dim_s, device='cpu', slr_quantile=0.90):
        """
        Initialize expert statistics
        
        Args:
            latent_dim_s: Style latent dimension
            device: torch device
            slr_quantile: Quantile for SLR threshold (default 0.90)
        """
        self.latent_dim_s = latent_dim_s
        self.device = device
        self.slr_quantile = slr_quantile
        
        # ========== SLR Statistics ==========
        self.slr_history = deque(maxlen=200)  # Keep recent SLR values
        self.slr_threshold = None  # Threshold percentile (high threshold for drift detection)
        
        # ========== Style Feature (z_s) Statistics ==========
        # Using Welford's algorithm for online mean/variance
        self.z_s_n = 0  # Number of samples
        self.z_s_mean = None  # (latent_dim_s,)
        self.z_s_M2 = None  # Sum of squared differences
        self.z_s_std = None  # Standard deviation
        
        # ========== Usage Statistics ==========
        self.usage_count = 0  # Number of times expert was routed to
        self.update_count = 0  # Number of times expert was updated
        self.created_at = None  # Timestep when expert was created
        
        # ========== Score Statistics ==========
        # Track anomaly scores for this expert (for threshold adaptation)
        self.score_history = deque(maxlen=200)
    
    def update_slr(self, slr_value):
        """
        Update SLR statistics (incremental)
        
        SLR = nll_0 - nll_opt (optimization improvement space)
        - Low SLR: Small optimization needed → in-domain
        - High SLR: Large optimization needed → domain drift
        
        Threshold: Use high percentile (e.g., 90th) to detect drift
        - Sample SLR > threshold → drift
        - Sample SLR <= threshold → normal
        
        Args:
            slr_value: New SLR value
        """
        self.slr_history.append(slr_value)
        
        # Update threshold using high percentile (e.g., 0.90 → 90th percentile)
        if len(self.slr_history) >= 20:
            self.slr_threshold = np.percentile(list(self.slr_history), self.slr_quantile * 100)
    
    def update_z_s(self, z_s):
        """
        Update z_s statistics using Welford's algorithm
        
        Args:
            z_s: Style feature tensor (latent_dim_s,) or (batch_size, latent_dim_s)
        """
        if z_s.dim() == 2:
            # Batch update
            for i in range(z_s.size(0)):
                self._update_z_s_single(z_s[i])
        else:
            # Single sample
            self._update_z_s_single(z_s)
    
    def _update_z_s_single(self, z_s):
        """
        Update z_s statistics for single sample (Welford's algorithm)
        
        Args:
            z_s: Single style feature (latent_dim_s,)
        """
        z_s = z_s.detach().to(self.device)
        
        self.z_s_n += 1
        
        if self.z_s_mean is None:
            # Initialize
            self.z_s_mean = z_s.clone()
            self.z_s_M2 = torch.zeros_like(z_s)
            self.z_s_std = torch.ones_like(z_s) * 1e-6
        else:
            # Welford update
            delta = z_s - self.z_s_mean
            self.z_s_mean += delta / self.z_s_n
            delta2 = z_s - self.z_s_mean
            self.z_s_M2 += delta * delta2
            
            # Update std
            if self.z_s_n > 1:
                variance = self.z_s_M2 / self.z_s_n
                self.z_s_std = torch.sqrt(variance + 1e-8)
    
    def update_score(self, score):
        """
        Update score history
        
        Args:
            score: Anomaly score
        """
        self.score_history.append(score)
    
    def increment_usage(self):
        """Increment usage counter"""
        self.usage_count += 1
    
    def increment_update(self):
        """Increment update counter"""
        self.update_count += 1
    
    def set_created_at(self, timestep):
        """Set creation timestep"""
        self.created_at = timestep
    
    def initialize_from_batch(self, z_s_batch, slr_batch):
        """
        Initialize statistics from batch (e.g., during warm-up or new expert creation)
        
        Args:
            z_s_batch: Batch of style features (N, latent_dim_s)
            slr_batch: Batch of SLR values (N,)
        """
        # Initialize z_s statistics
        if isinstance(z_s_batch, list):
            z_s_batch = torch.stack(z_s_batch)
        
        z_s_batch = z_s_batch.to(self.device)
        
        self.z_s_mean = torch.mean(z_s_batch, dim=0)
        self.z_s_std = torch.std(z_s_batch, dim=0) + 1e-6
        self.z_s_n = z_s_batch.size(0)
        
        # Compute M2 for future incremental updates
        centered = z_s_batch - self.z_s_mean.unsqueeze(0)
        self.z_s_M2 = torch.sum(centered ** 2, dim=0)
        
        # Initialize SLR statistics
        for slr in slr_batch:
            self.slr_history.append(slr)
        
        if len(self.slr_history) >= 20:
            self.slr_threshold = np.percentile(list(self.slr_history), self.slr_quantile * 100)
    
    def get_slr_stats(self):
        """Get SLR statistics"""
        if len(self.slr_history) == 0:
            return {
                'count': 0,
                'mean': None,
                'std': None,
                'threshold': self.slr_threshold
            }
        
        slr_list = list(self.slr_history)
        return {
            'count': len(slr_list),
            'mean': np.mean(slr_list),
            'std': np.std(slr_list),
            'min': np.min(slr_list),
            'max': np.max(slr_list),
            'threshold': self.slr_threshold
        }
    
    def get_z_s_stats(self):
        """Get z_s statistics"""
        if self.z_s_mean is None:
            return {
                'count': 0,
                'mean': None,
                'std': None
            }
        
        return {
            'count': self.z_s_n,
            'mean': self.z_s_mean.cpu().numpy(),
            'std': self.z_s_std.cpu().numpy() if self.z_s_std is not None else None,
            'mean_range': (self.z_s_mean.min().item(), self.z_s_mean.max().item()),
            'std_range': (self.z_s_std.min().item(), self.z_s_std.max().item()) if self.z_s_std is not None else None
        }
    
    def get_usage_stats(self):
        """Get usage statistics"""
        return {
            'usage_count': self.usage_count,
            'update_count': self.update_count,
            'update_rate': self.update_count / self.usage_count if self.usage_count > 0 else 0.0,
            'created_at': self.created_at
        }
    
    def get_score_stats(self):
        """Get score statistics"""
        if len(self.score_history) == 0:
            return {
                'count': 0,
                'mean': None,
                'percentiles': None
            }
        
        scores = list(self.score_history)
        return {
            'count': len(scores),
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores),
            'percentiles': {
                '50th': np.percentile(scores, 50),
                '90th': np.percentile(scores, 90),
                '95th': np.percentile(scores, 95),
                '99th': np.percentile(scores, 99)
            }
        }
    
    def get_all_stats(self):
        """Get all statistics"""
        return {
            'slr': self.get_slr_stats(),
            'z_s': self.get_z_s_stats(),
            'usage': self.get_usage_stats(),
            'score': self.get_score_stats()
        }
    
    def save_state(self):
        """
        Save state for checkpointing
        
        Returns:
            Dictionary of state
        """
        state = {
            'z_s_mean': self.z_s_mean.cpu() if self.z_s_mean is not None else None,
            'z_s_std': self.z_s_std.cpu() if self.z_s_std is not None else None,
            'z_s_M2': self.z_s_M2.cpu() if self.z_s_M2 is not None else None,
            'z_s_n': self.z_s_n,
            'slr_threshold': self.slr_threshold,
            'slr_history': list(self.slr_history),
            'usage_count': self.usage_count,
            'update_count': self.update_count,
            'created_at': self.created_at,
            'score_history': list(self.score_history)
        }
        return state
    
    def load_state(self, state):
        """
        Load state from checkpoint
        
        Args:
            state: State dictionary
        """
        self.z_s_mean = state['z_s_mean'].to(self.device) if state['z_s_mean'] is not None else None
        self.z_s_std = state['z_s_std'].to(self.device) if state['z_s_std'] is not None else None
        self.z_s_M2 = state['z_s_M2'].to(self.device) if state['z_s_M2'] is not None else None
        self.z_s_n = state['z_s_n']
        self.slr_threshold = state['slr_threshold']
        self.slr_history = deque(state['slr_history'], maxlen=200)
        self.usage_count = state['usage_count']
        self.update_count = state['update_count']
        self.created_at = state['created_at']
        self.score_history = deque(state['score_history'], maxlen=200)
    
    def __repr__(self):
        return (f"ExpertStatistics("
                f"usage={self.usage_count}, "
                f"updates={self.update_count}, "
                f"slr_threshold={self.slr_threshold:.6f if self.slr_threshold else 'None'}, "
                f"z_s_n={self.z_s_n})")
