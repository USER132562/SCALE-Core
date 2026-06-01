"""
Masked Style Expert Module

Defines the MaskedStyleExpert class which encapsulates:
- Masked style encoder (TCN-based)
- Attention aggregator for multi-mask features
- Optional individual decoder (if not using shared decoder)
- Normal buffer for storing high-confidence normal samples
"""

import torch
import torch.nn as nn
from collections import deque


class MaskedStyleExpert(nn.Module):
    """
    Masked Style Expert: Captures domain-specific style features
    
    Each expert is responsible for one domain and contains:
    - masked_style_encoder: Extracts style features with M random masks
    - style_attention: Aggregates M masked views into robust features
    - decoder: Reconstructs input (None if using shared decoder)
    - Statistics: z_s_mean, z_s_std, slr_threshold for domain prior
    
    Args:
        masked_style_encoder: MaskedTCNEncoder for style features
        style_attention: AttentionOverMasks aggregator
        decoder: Decoder module (can be None if using shared decoder)
        use_shared_decoder: If True, decoder is shared across experts
    """
    
    def __init__(self, masked_style_encoder, style_attention, decoder=None, use_shared_decoder=False, normal_buffer_size=500):
        super(MaskedStyleExpert, self).__init__()
        self.masked_style_encoder = masked_style_encoder
        self.style_attention = style_attention
        self.decoder = decoder
        self.use_shared_decoder = use_shared_decoder
        
        # Expert statistics for domain prior (collected during training)
        self.z_s_mean = None  # (latent_dim_s,)
        self.z_s_std = None   # (latent_dim_s,)
        self.slr_threshold = None  # Scalar threshold for domain drift detection
        
        # Normal buffer for storing high-confidence normal samples
        # Used for expert similarity evaluation and merge decision later
        self.normal_buffer = deque(maxlen=normal_buffer_size)
        self.normal_buffer_size = normal_buffer_size
        
    def freeze(self):
        """Freeze expert parameters (stop training old experts)"""
        for param in self.masked_style_encoder.parameters():
            param.requires_grad = False
        for param in self.style_attention.parameters():
            param.requires_grad = False
        
        # Only freeze decoder if not using shared decoder
        if not self.use_shared_decoder and self.decoder is not None:
            for param in self.decoder.parameters():
                param.requires_grad = False
    
    def unfreeze(self):
        """Unfreeze expert parameters (enable training for new expert)"""
        for param in self.masked_style_encoder.parameters():
            param.requires_grad = True
        for param in self.style_attention.parameters():
            param.requires_grad = True
        
        # Only unfreeze decoder if not using shared decoder
        if not self.use_shared_decoder and self.decoder is not None:
            for param in self.decoder.parameters():
                param.requires_grad = True
    
    def add_to_normal_buffer(self, sample, score, timestep, metadata=None, z_c_pred=None):
        """
        Add a high-confidence normal sample to the buffer.
        
        Args:
            sample: Sample tensor (1, input_dim, window_size) or pre-processed format
            score: Anomaly score (CPR)
            timestep: Timestep index
            metadata: Extra metadata (e.g., SLR, expert_id, etc.)
            z_c_pred: Predicted causal features (1, latent_dim_c), kept for evaluation consistency
        """
        # Keep sample on CPU to save GPU memory
        if isinstance(sample, torch.Tensor):
            sample = sample.detach().cpu()
        
        # Also keep predicted causal features on CPU
        if z_c_pred is not None and isinstance(z_c_pred, torch.Tensor):
            z_c_pred = z_c_pred.detach().cpu()
        
        item = {
            'sample': sample,
            'score': score,
            'timestep': timestep,
            'metadata': metadata or {},
            'z_c_pred': z_c_pred  # store predicted causal features
        }
        
        self.normal_buffer.append(item)
    
    def get_normal_buffer_samples(self, num_samples=None, recent_only=True, score_threshold=None):
        """
        Retrieve samples from the normal buffer.
        
        Args:
            num_samples: Number of samples to retrieve (None returns all)
            recent_only: If True, return most recent samples first
            score_threshold: Only return samples with score <= threshold
        
        Returns:
            list: List of sample items
        """
        if len(self.normal_buffer) == 0:
            return []
        
        # Filter candidates
        candidates = list(self.normal_buffer)
        
        # Filter by score threshold
        if score_threshold is not None:
            candidates = [item for item in candidates if item['score'] <= score_threshold]
        
        # Sort
        if recent_only:
            # Sort by timestep descending (most recent first)
            candidates.sort(key=lambda x: x['timestep'], reverse=True)
        else:
            # Sort by score ascending (most normal first)
            candidates.sort(key=lambda x: x['score'])
        
        # Take first num_samples
        if num_samples is not None:
            candidates = candidates[:num_samples]
        
        return candidates
    
    def clear_normal_buffer(self):
        """Clear the normal buffer."""
        self.normal_buffer.clear()
    
    def get_normal_buffer_stats(self):
        """Get statistics of the normal buffer."""
        if len(self.normal_buffer) == 0:
            return {
                'size': 0,
                'max_size': self.normal_buffer_size,
                'score_mean': None,
                'score_std': None,
                'timestep_range': None
            }
        
        scores = [item['score'] for item in self.normal_buffer]
        timesteps = [item['timestep'] for item in self.normal_buffer]
        
        import numpy as np
        return {
            'size': len(self.normal_buffer),
            'max_size': self.normal_buffer_size,
            'score_mean': np.mean(scores),
            'score_std': np.std(scores),
            'score_min': np.min(scores),
            'score_max': np.max(scores),
            'timestep_range': (min(timesteps), max(timesteps))
        }