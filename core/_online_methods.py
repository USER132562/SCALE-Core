"""
Online MoE Detector - Online Methods Integration

This file adds online streaming methods to OnlineMoEDetector class.
Import and bind these methods in online_moe_detector.py __init__.
"""

import numpy as np
import torch

# Import all online adaptation functions
try:
    from ..core._online_adaptation import (
        online_detect_and_adapt_phase,
        _update_single_expert,
        _compute_loss_single_expert,
        _create_new_expert_from_drift,
        _print_online_status,
        _print_online_summary
    )
except ImportError:
    from core._online_adaptation import (
        online_detect_and_adapt_phase,
        _update_single_expert,
        _compute_loss_single_expert,
        _create_new_expert_from_drift,
        _print_online_status,
        _print_online_summary
    )


def initialize_online_components(self, warmup_data):
    """
    Initialize online components for streaming mode
    
    Args:
        warmup_data: Warm-up data array (warmup_samples, D) or (warmup_samples, D, W)
    """
    print(f"\n🔧 Initializing Online Components...")
    
    # Determine feature dimension
    if warmup_data.ndim == 2:
        feature_dim = warmup_data.shape[1]
    elif warmup_data.ndim == 3:
        feature_dim = warmup_data.shape[1]
    else:
        raise ValueError(f"Invalid warmup_data shape: {warmup_data.shape}")
    
    # 1. Initialize online normalizer (FixedStats from warmup batch)
    # Expert 0 uses warmup-batch mean/std, permanently fixed.
    from utils.online_normalizer import FixedStatsNormalizer
    self.online_normalizer = FixedStatsNormalizer(
        dim=feature_dim,
        device=self.device,
        min_samples=getattr(self.args, 'normalizer_min_samples', 1)
    )
    # Fit immediately on the full warmup data so statistics are ready before training
    warmup_flat = warmup_data if warmup_data.ndim == 2 else warmup_data.reshape(warmup_data.shape[0], -1)
    self.online_normalizer.fit(warmup_flat)
    _stats = self.online_normalizer.get_stats()
    _std_arr = _stats['std']
    print(f"  ✓ Online Normalizer (FixedStats from {len(warmup_data)} warmup samples, "
          f"std range [{_std_arr.min():.4f}, {_std_arr.max():.4f}])")
    
    # 2. Initialize buffer system (only Drift Buffer)
    from utils.buffer_system import BufferSystem
    self.buffer_system = BufferSystem(
        drift_max_size=self.args.buffer_size,
        drift_temporal_threshold=self.args.buffer_span_threshold
    )
    print(f"  ✓ Buffer System (Drift={self.args.buffer_size}, threshold={self.args.buffer_span_threshold})")
    
    # 3. Initialize history buffer
    from utils.stream_history_buffer import StreamHistoryBuffer
    self.history_buffer = StreamHistoryBuffer(
        history_length=self.args.history_length,
        feature_dim=feature_dim,
        device=self.device
    )
    print(f"  ✓ Stream History Buffer (length={self.args.history_length})")
    
    # 4. Initialize global threshold (adaptive or fixed)
    use_adaptive_threshold = getattr(self.args, 'use_adaptive_threshold', True)
    
    if use_adaptive_threshold:
        # Use adaptive threshold that updates during online phase
        from utils.global_adaptive_threshold import GlobalAdaptiveThreshold
        self.global_threshold = GlobalAdaptiveThreshold(
            percentile=getattr(self.args, 'adaptive_percentile', 95),
            window_size=getattr(self.args, 'adaptive_window_size', 200),
            min_samples=getattr(self.args, 'adaptive_min_samples', 20)
        )
        print(f"  ✓ Global Adaptive Threshold (percentile={getattr(self.args, 'adaptive_percentile', 95)}, window={getattr(self.args, 'adaptive_window_size', 200)})")
    else:
        # Use fixed quantile threshold based on warmup scores
        from utils.fixed_quantile_threshold import FixedQuantileThreshold
        self.global_threshold = FixedQuantileThreshold(
            quantile=getattr(self.args, 'fixed_threshold_quantile', 0.95),
            default_threshold=getattr(self.args, 'default_threshold', 10.0)
        )
        print(f"  ✓ Fixed Quantile Threshold (quantile={getattr(self.args, 'fixed_threshold_quantile', 0.95):.2%})")
    
    print(f"✅ Online Components Initialized\n")


def warmup_phase_streaming(self, warmup_data):
    """
    Streaming warm-up phase: Initialize first expert and online components
    
    Args:
        warmup_data: Warm-up data array (warmup_samples, D) or (warmup_samples, D, W)
    """
    print("\n" + "="*80)
    print("WARM-UP PHASE (STREAMING MODE)")
    print("="*80)
    print(f"Warm-up samples: {len(warmup_data)}")
    print("="*80 + "\n")
    
    # Initialize online components first
    self.initialize_online_components(warmup_data)
    
    # Normalize warm-up data using the fixed warmup statistics
    # (FixedStatsNormalizer.fit_transform simply calls transform; stats are already fixed)
    warmup_data_norm = []
    for i, x in enumerate(warmup_data):
        x_norm = self.online_normalizer.transform(x)
        warmup_data_norm.append(x_norm)
    warmup_data_norm = np.array(warmup_data_norm)

    _stats = self.online_normalizer.get_stats()
    print(f"📊 Normalization stats (Expert 0 fixed): "
          f"mean={_stats['mean'][:5]}, std range [{_stats['std'].min():.4f}, {_stats['std'].max():.4f}], "
          f"samples={self.online_normalizer.n}")
    
    # Create DataLoader for warm-up training
    from utils.data_utils import create_data_loader
    warmup_loader = create_data_loader(
        warmup_data_norm,
        batch_size=self.args.batch_size,
        shuffle=True,
        window_size=getattr(self.args, 'window_size', 10),
        input_dim=self.args.input_dim
    )
    
    # Use existing warmup_phase with the normalized data
    from core._training import warmup_phase
    self.warmup_phase = lambda loader: warmup_phase(self, loader)
    self.warmup_phase(warmup_loader)
    
    # Initialize expert statistics for first expert
    expert = self.experts[0]
    from utils.expert_statistics import ExpertStatistics
    expert.stats = ExpertStatistics(
        latent_dim_s=self.args.latent_dim_s,
        device=self.device,
        slr_quantile=self.args.slr_quantile
    )
    expert.stats.set_created_at(0)
    
    # Collect warm-up statistics
    print(f"\n📊 Collecting warm-up statistics...")
    slr_values = []
    z_s_values = []
    
    # Get window_size and input_dim for reshaping
    window_size = getattr(self.args, 'window_size', 10)
    input_dim = self.args.input_dim
    
    for i, x in enumerate(warmup_data_norm[:100]):  # Sample subset for efficiency
        # x is 1D: (p*window_size,)
        # Need to reshape to 3D: (1, p, window_size)
        if isinstance(x, np.ndarray):
            if x.ndim == 1:
                # Reshape: (p*W,) -> (W, p) -> (p, W) -> (1, p, W)
                x_reshaped = x.reshape(window_size, input_dim)
                x_reshaped = x_reshaped.T  # (W, p) -> (p, W)
                x_tensor = torch.tensor(x_reshaped, dtype=torch.float32, device=self.device).unsqueeze(0)
            else:
                raise ValueError(f"Unexpected x shape: {x.shape}")
        else:
            x_tensor = x
            if x_tensor.dim() == 1:
                x_reshaped = x_tensor.view(window_size, input_dim).T.unsqueeze(0)
                x_tensor = x_reshaped
        
        # compute_slr needs gradients for MAP optimization, don't use no_grad here
        slr, z_s_opt = self.compute_slr(x_tensor, expert_idx=0, map_epochs=5)
        slr_values.append(slr)
        
        # Detach z_s_opt to avoid keeping gradients
        z_s_values.append(z_s_opt.detach().squeeze())
    
    # Initialize expert stats
    expert.stats.initialize_from_batch(
        z_s_batch=z_s_values,
        slr_batch=slr_values
    )
    
    print(f"  ✓ SLR threshold ({self.args.slr_quantile*100:.0f}th percentile): {expert.stats.slr_threshold:.6f}")
    print(f"  ✓ z_s statistics: mean range [{expert.stats.z_s_mean.min():.4f}, {expert.stats.z_s_mean.max():.4f}]")
    
    # Initialize history buffer (use last few samples)
    print(f"\n📦 Initializing history buffer...")
    history_start = max(0, len(warmup_data) - self.args.history_length)
    for x in warmup_data[history_start:]:
        self.history_buffer.add(x)
    
    print(f"  ✓ History buffer: {self.history_buffer.get_size()}/{self.args.history_length}")
    
    print("\n" + "="*80)
    print("✅ WARM-UP PHASE COMPLETED")
    print("="*80)
    
    return expert


# Bind methods to OnlineMoEDetector class
def add_online_methods_to_detector(OnlineMoEDetector):
    """Add online methods to OnlineMoEDetector class"""
    OnlineMoEDetector.initialize_online_components = initialize_online_components
    OnlineMoEDetector.warmup_phase_streaming = warmup_phase_streaming
    OnlineMoEDetector.online_detect_and_adapt_phase = online_detect_and_adapt_phase
    OnlineMoEDetector._update_single_expert = _update_single_expert
    OnlineMoEDetector._compute_loss_single_expert = _compute_loss_single_expert
    OnlineMoEDetector._create_new_expert_from_drift = _create_new_expert_from_drift
    OnlineMoEDetector._print_online_status = _print_online_status
    OnlineMoEDetector._print_online_summary = _print_online_summary
