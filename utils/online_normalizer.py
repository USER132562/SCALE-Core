"""
Online Normalization Module

Implements online/incremental normalization using Welford's algorithm.
Prevents future information leakage by only using historical statistics.
"""

import torch
import numpy as np


class OnlineNormalizer:
    """
    Online normalization using Welford's algorithm
    
    Features:
    - O(1) time and space complexity for updates
    - Numerically stable (avoids catastrophic cancellation)
    - Only updates on high-confidence normal samples
    - Initialized during warm-up phase
    
    Algorithm:
        For each new sample x:
        1. n = n + 1
        2. delta = x - mean
        3. mean = mean + delta / n
        4. delta2 = x - mean
        5. M2 = M2 + delta * delta2
        6. variance = M2 / n
    """
    
    def __init__(self, dim, device='cpu', min_samples=10):
        """
        Initialize online normalizer
        
        Args:
            dim: Data dimensionality
            device: torch device
            min_samples: Minimum samples before normalization
        """
        self.dim = dim
        self.device = device
        self.min_samples = min_samples
        
        # Statistics
        self.n = 0
        self.mean = torch.zeros(dim, device=device)
        self.M2 = torch.zeros(dim, device=device)  # Sum of squared differences
        
        # Cache for std computation
        self._std_cache = None
        self._std_cache_n = 0
    
    def update(self, x):
        """
        Update statistics with new sample (Welford's algorithm)
        
        Args:
            x: Sample (numpy array or tensor) (dim,) or (batch_size, dim)
        """
        # Convert to tensor if numpy (avoid from_numpy; use the tensor constructor instead)
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            # If already a tensor, ensure it is on the correct device
            x = x.to(self.device)
        
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        for i in range(x.size(0)):
            x_i = x[i]  # already on the correct device
            
            self.n += 1
            delta = x_i - self.mean
            self.mean += delta / self.n
            delta2 = x_i - self.mean
            self.M2 += delta * delta2
        
        # Invalidate std cache
        self._std_cache = None
    
    def transform(self, x):
        """
        Transform sample using current statistics
        
        Args:
            x: Sample (numpy array or tensor) (dim,) or (batch_size, dim) or (batch_size, dim, seq_len)
        
        Returns:
            Normalized tensor (same shape as input)
        """
        # Convert to tensor if numpy (avoid from_numpy; use the tensor constructor instead)
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            # If already a tensor, ensure it is on the correct device
            x = x.to(self.device)
        
        if self.n < self.min_samples:
            # Not enough samples, return as-is (keep as tensor)
            if is_numpy:
                try:
                    return x.cpu().detach().numpy()
                except RuntimeError:
                    # NumPy unavailable, cannot convert; return tensor instead
                    print("WARNING: Cannot convert to numpy (NumPy incompatible with PyTorch), returning tensor")
                    return x.cpu().detach()
            return x
        
        # Compute std (cached)
        if self._std_cache is None or self._std_cache_n != self.n:
            variance = self.M2 / self.n
            self._std_cache = torch.sqrt(variance + 1e-8)
            self._std_cache_n = self.n
        
        # Handle different input shapes
        original_shape = x.shape
        
        if x.dim() == 1:
            # (dim,)
            x_norm = (x - self.mean) / self._std_cache
        elif x.dim() == 2:
            # (batch_size, dim)
            x_norm = (x - self.mean.unsqueeze(0)) / self._std_cache.unsqueeze(0)
        elif x.dim() == 3:
            # (batch_size, dim, seq_len)
            mean_expanded = self.mean.unsqueeze(0).unsqueeze(2)
            std_expanded = self._std_cache.unsqueeze(0).unsqueeze(2)
            x_norm = (x - mean_expanded) / std_expanded
        else:
            raise ValueError(f"Unsupported input dim: {x.dim()}")
        
        # Convert back to numpy if input was numpy
        if is_numpy:
            try:
                return x_norm.cpu().detach().numpy()
            except RuntimeError:
                # NumPy unavailable, cannot convert; return tensor instead
                print("WARNING: Cannot convert to numpy (NumPy incompatible with PyTorch), returning tensor")
                return x_norm.cpu().detach()
        return x_norm
    
    def fit_transform(self, x, is_normal=True):
        """
        Update statistics then transform (only update if is_normal=True)
        
        Args:
            x: Sample tensor
            is_normal: Whether to update statistics (False for anomalies)
        
        Returns:
            Normalized tensor
        """
        if is_normal:
            self.update(x)
        return self.transform(x)
    
    def inverse_transform(self, x_norm):
        """
        Convert normalized data back to original scale
        
        Args:
            x_norm: Normalized (numpy array or tensor)
        
        Returns:
            Denormalized (same type as input)
        """
        # Convert to tensor if numpy (avoid from_numpy; use the tensor constructor instead)
        is_numpy = isinstance(x_norm, np.ndarray)
        if is_numpy:
            x_norm = torch.tensor(x_norm, dtype=torch.float32, device=self.device)
        else:
            # If already a tensor, ensure it is on the correct device
            x_norm = x_norm.to(self.device)
        
        if self.n < self.min_samples:
            if is_numpy:
                try:
                    return x_norm.cpu().detach().numpy()
                except RuntimeError:
                    # NumPy unavailable, cannot convert; return tensor instead
                    print("WARNING: Cannot convert to numpy (NumPy incompatible with PyTorch), returning tensor")
                    return x_norm.cpu().detach()
            return x_norm
        
        if self._std_cache is None or self._std_cache_n != self.n:
            variance = self.M2 / self.n
            self._std_cache = torch.sqrt(variance + 1e-8)
            self._std_cache_n = self.n
        
        # Handle different shapes
        if x_norm.dim() == 1:
            x = x_norm * self._std_cache + self.mean
        elif x_norm.dim() == 2:
            x = x_norm * self._std_cache.unsqueeze(0) + self.mean.unsqueeze(0)
        elif x_norm.dim() == 3:
            std_expanded = self._std_cache.unsqueeze(0).unsqueeze(2)
            mean_expanded = self.mean.unsqueeze(0).unsqueeze(2)
            x = x_norm * std_expanded + mean_expanded
        else:
            raise ValueError(f"Unsupported input dim: {x_norm.dim()}")
        
        # Convert back to numpy if input was numpy
        if is_numpy:
            try:
                return x.cpu().detach().numpy()
            except RuntimeError:
                # NumPy unavailable, cannot convert; return tensor instead
                print("WARNING: Cannot convert to numpy (NumPy incompatible with PyTorch), returning tensor")
                return x.cpu().detach()
        return x
    
    def get_stats(self):
        """
        Get current statistics
        
        Returns:
            dict with 'mean', 'std', 'n'
        """
        if self._std_cache is None or self._std_cache_n != self.n:
            if self.n > 0:
                variance = self.M2 / self.n
                self._std_cache = torch.sqrt(variance + 1e-8)
                self._std_cache_n = self.n
            else:
                self._std_cache = torch.ones(self.dim, device=self.device)
        
        try:
            return {
                'mean': self.mean.cpu().detach().numpy(),
                'std': self._std_cache.cpu().detach().numpy(),
                'n': self.n
            }
        except RuntimeError:
            # NumPy unavailable; return tensors instead
            return {
                'mean': self.mean.cpu().detach(),
                'std': self._std_cache.cpu().detach(),
                'n': self.n
            }
    
    def load_stats(self, mean, std, n):
        """
        Load statistics from checkpoint
        
        Args:
            mean: Mean vector
            std: Std vector
            n: Number of samples
        """
        self.mean = torch.tensor(mean, device=self.device)
        variance = torch.tensor(std, device=self.device) ** 2 - 1e-8
        self.M2 = variance * n
        self.n = n
        self._std_cache = torch.tensor(std, device=self.device)
        self._std_cache_n = n
    
    def reset(self):
        """Reset statistics"""
        self.n = 0
        self.mean = torch.zeros(self.dim, device=self.device)
        self.M2 = torch.zeros(self.dim, device=self.device)
        self._std_cache = None
        self._std_cache_n = 0
    
    def __repr__(self):
        return f"OnlineNormalizer(dim={self.dim}, n={self.n}, device={self.device})"


class EWMANormalizer:
    """
    Exponentially Weighted Moving Average (EWMA) normalization

    Alternative to Welford's algorithm that gives more weight to recent samples,
    making it better suited for non-stationary data streams with distribution drift.

    Update rule:
        mean_t = alpha * x_t + (1 - alpha) * mean_{t-1}
        var_t  = alpha * (x_t - mean_{t-1})^2 + (1 - alpha) * var_{t-1}

    alpha interpretation:
        - Small alpha (e.g. 0.01): stable, slow adaptation, memory ≈ 1/alpha samples
        - Large alpha (e.g. 0.1):  fast adaptation, more sensitive to recent shifts
    """

    def __init__(self, dim, device='cpu', alpha=0.05, min_samples=10):
        """
        Args:
            dim: Data dimensionality
            device: torch device
            alpha: EWMA smoothing factor (0 < alpha < 1)
            min_samples: Minimum samples seen before normalization is applied
        """
        self.dim = dim
        self.device = device
        self.alpha = alpha
        self.min_samples = min_samples

        self.n = 0
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)

    def update(self, x):
        """
        Update EWMA statistics with new sample(s).

        Args:
            x: numpy array or tensor, shape (dim,) or (batch_size, dim)
        """
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = x.to(self.device)

        if x.dim() == 1:
            x = x.unsqueeze(0)

        for i in range(x.size(0)):
            x_i = x[i]
            # Skip samples containing NaN to avoid polluting statistics
            if torch.isnan(x_i).any():
                continue
            if self.n == 0:
                self.mean = x_i.clone()
                self.var = torch.ones_like(x_i)
            else:
                delta = x_i - self.mean          # delta from OLD mean
                self.mean = self.alpha * x_i + (1 - self.alpha) * self.mean
                self.var = self.alpha * (delta ** 2) + (1 - self.alpha) * self.var
            self.n += 1

    def transform(self, x):
        """
        Normalize sample using current EWMA statistics.

        Args:
            x: numpy array or tensor, shape (dim,), (batch, dim), or (batch, dim, seq)

        Returns:
            Normalized data in the same type (numpy or tensor) as input.
        """
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = x.to(self.device)

        if self.n < self.min_samples:
            if is_numpy:
                try:
                    return x.cpu().detach().numpy()
                except RuntimeError:
                    return x.cpu().detach()
            return x

        std = torch.sqrt(self.var + 1e-8)

        if x.dim() == 1:
            x_norm = (x - self.mean) / std
        elif x.dim() == 2:
            x_norm = (x - self.mean.unsqueeze(0)) / std.unsqueeze(0)
        elif x.dim() == 3:
            mean_exp = self.mean.unsqueeze(0).unsqueeze(2)
            std_exp = std.unsqueeze(0).unsqueeze(2)
            x_norm = (x - mean_exp) / std_exp
        else:
            raise ValueError(f"Unsupported input ndim: {x.dim()}")

        if is_numpy:
            try:
                return x_norm.cpu().detach().numpy()
            except RuntimeError:
                return x_norm.cpu().detach()
        return x_norm

    def fit_transform(self, x, is_normal=True):
        """Update statistics then transform (skip update if is_normal=False)."""
        if is_normal:
            self.update(x)
        return self.transform(x)

    def inverse_transform(self, x_norm):
        """Reverse normalization (numpy or tensor input)."""
        is_numpy = isinstance(x_norm, np.ndarray)
        if is_numpy:
            x_norm = torch.tensor(x_norm, dtype=torch.float32, device=self.device)
        else:
            x_norm = x_norm.to(self.device)

        if self.n < self.min_samples:
            if is_numpy:
                try:
                    return x_norm.cpu().detach().numpy()
                except RuntimeError:
                    return x_norm.cpu().detach()
            return x_norm

        std = torch.sqrt(self.var + 1e-8)
        if x_norm.dim() == 1:
            x = x_norm * std + self.mean
        elif x_norm.dim() == 2:
            x = x_norm * std.unsqueeze(0) + self.mean.unsqueeze(0)
        elif x_norm.dim() == 3:
            x = x_norm * std.unsqueeze(0).unsqueeze(2) + self.mean.unsqueeze(0).unsqueeze(2)
        else:
            raise ValueError(f"Unsupported input ndim: {x_norm.dim()}")

        if is_numpy:
            try:
                return x.cpu().detach().numpy()
            except RuntimeError:
                return x.cpu().detach()
        return x

    def get_stats(self):
        """Return current statistics as dict."""
        try:
            return {
                'mean': self.mean.cpu().detach().numpy(),
                'std': torch.sqrt(self.var + 1e-8).cpu().detach().numpy(),
                'n': self.n
            }
        except RuntimeError:
            return {
                'mean': self.mean.cpu().detach(),
                'std': torch.sqrt(self.var + 1e-8).cpu().detach(),
                'n': self.n
            }

    def reset(self):
        """Reset all statistics."""
        self.n = 0
        self.mean = torch.zeros(self.dim, device=self.device)
        self.var = torch.ones(self.dim, device=self.device)

    def __repr__(self):
        return f"EWMANormalizer(dim={self.dim}, alpha={self.alpha}, n={self.n}, device={self.device})"


class FixedStatsNormalizer:
    """
    Fixed-statistics normalizer.

    Computes mean/std from a batch once via fit(), then uses them permanently.
    The update() method is a no-op; statistics never change after fitting.

    Designed for per-domain normalization:
      - Expert 0: fit on warmup raw samples
      - Expert k: fit on the recent drift-buffer raw samples that triggered creation
    """

    def __init__(self, dim, device='cpu', min_samples=1):
        """
        Args:
            dim:         Data dimensionality (flat feature size)
            device:      torch device
            min_samples: Min samples required before normalization is applied
        """
        self.dim = dim
        self.device = device
        self.min_samples = min_samples

        self.mean = torch.zeros(dim, device=device)
        self.std = torch.ones(dim, device=device)
        self.n = 0
        self._fitted = False

    def fit(self, data):
        """
        Compute and permanently fix statistics from a batch of raw samples.

        Args:
            data: numpy array or tensor of shape (N, dim).
                  If 3-D (N, D, W), it is first flattened to (N, D*W).
        Returns:
            self  (for method chaining)
        """
        if isinstance(data, np.ndarray):
            data_t = torch.tensor(data, dtype=torch.float32, device=self.device)
        else:
            data_t = data.to(self.device).float()

        if data_t.dim() == 1:
            data_t = data_t.unsqueeze(0)
        elif data_t.dim() == 3:
            # (N, D, W) -> (N, D*W)
            data_t = data_t.reshape(data_t.size(0), -1)

        self.n = data_t.size(0)
        self.mean = data_t.mean(dim=0)

        if self.n > 1:
            std = data_t.std(dim=0, unbiased=False)
        else:
            std = torch.zeros(self.dim, device=self.device)

        # Enforce a lower bound on std to avoid division-by-zero / near-zero std
        # At least max(1e-3 * |mean|, 1e-3) per dimension
        min_std = torch.maximum(1e-3 * self.mean.abs(),
                                torch.full_like(self.mean, 1e-3))
        self.std = torch.maximum(std, min_std)

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Public interface compatible with OnlineNormalizer / EWMANormalizer
    # ------------------------------------------------------------------

    def update(self, x):
        """No-op: statistics are permanently fixed after fit()."""
        pass

    def transform(self, x):
        """
        Normalize sample(s) using the fixed statistics.

        Args:
            x: numpy array or tensor, shape (dim,), (batch, dim), or (batch, dim, seq)
        Returns:
            Normalized data in the same type (numpy or tensor) as input.
        """
        is_numpy = isinstance(x, np.ndarray)
        if is_numpy:
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = x.to(self.device)

        if not self._fitted or self.n < self.min_samples:
            if is_numpy:
                try:
                    return x.cpu().detach().numpy()
                except RuntimeError:
                    return x.cpu().detach()
            return x

        std_safe = self.std + 1e-8

        if x.dim() == 1:
            x_norm = (x - self.mean) / std_safe
        elif x.dim() == 2:
            x_norm = (x - self.mean.unsqueeze(0)) / std_safe.unsqueeze(0)
        elif x.dim() == 3:
            mean_exp = self.mean.unsqueeze(0).unsqueeze(2)
            std_exp = std_safe.unsqueeze(0).unsqueeze(2)
            x_norm = (x - mean_exp) / std_exp
        else:
            raise ValueError(f"Unsupported input ndim: {x.dim()}")

        if is_numpy:
            try:
                return x_norm.cpu().detach().numpy()
            except RuntimeError:
                return x_norm.cpu().detach()
        return x_norm

    def fit_transform(self, x, is_normal=True):
        """Transform only (fit must be called separately). is_normal flag is ignored."""
        return self.transform(x)

    def inverse_transform(self, x_norm):
        """Reverse normalization."""
        is_numpy = isinstance(x_norm, np.ndarray)
        if is_numpy:
            x_norm = torch.tensor(x_norm, dtype=torch.float32, device=self.device)
        else:
            x_norm = x_norm.to(self.device)

        if not self._fitted:
            if is_numpy:
                try:
                    return x_norm.cpu().detach().numpy()
                except RuntimeError:
                    return x_norm.cpu().detach()
            return x_norm

        std_safe = self.std + 1e-8

        if x_norm.dim() == 1:
            x = x_norm * std_safe + self.mean
        elif x_norm.dim() == 2:
            x = x_norm * std_safe.unsqueeze(0) + self.mean.unsqueeze(0)
        elif x_norm.dim() == 3:
            x = x_norm * std_safe.unsqueeze(0).unsqueeze(2) + self.mean.unsqueeze(0).unsqueeze(2)
        else:
            raise ValueError(f"Unsupported input ndim: {x_norm.dim()}")

        if is_numpy:
            try:
                return x.cpu().detach().numpy()
            except RuntimeError:
                return x.cpu().detach()
        return x

    def get_stats(self):
        """Return current statistics as dict."""
        try:
            return {
                'mean': self.mean.cpu().detach().numpy(),
                'std': self.std.cpu().detach().numpy(),
                'n': self.n
            }
        except RuntimeError:
            return {
                'mean': self.mean.cpu().detach(),
                'std': self.std.cpu().detach(),
                'n': self.n
            }

    def reset(self):
        """Reset to un-fitted state."""
        self.n = 0
        self.mean = torch.zeros(self.dim, device=self.device)
        self.std = torch.ones(self.dim, device=self.device)
        self._fitted = False

    def __repr__(self):
        return (f"FixedStatsNormalizer(dim={self.dim}, fitted={self._fitted}, "
                f"n={self.n}, device={self.device})")
