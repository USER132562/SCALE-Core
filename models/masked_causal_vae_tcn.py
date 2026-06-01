"""
Masked Causal VAE with TCN - Enhanced with Mask Mechanism and Attention Aggregation

This module implements a masked version of the CausalVAE_TCN model where:
1. Multiple random masks are applied during feature extraction
2. Features from different mask views are aggregated using attention
3. Two-view consistency loss ensures robustness across different mask samples
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MaskedTCNBlock(nn.Module):
    """
    Masked TCN Block: TCN with partial/masked convolution support
    
    This block performs convolution only on non-masked positions,
    ensuring that mask information is properly propagated through the network.
    """
    def __init__(self, input_channels, output_channels, kernel_size, dilation, dropout=0.0):
        super(MaskedTCNBlock, self).__init__()
        
        # Padding to maintain temporal causality
        self.padding = (kernel_size - 1) * dilation
        
        # Two convolutional layers with weight normalization
        self.conv1 = nn.Conv1d(
            input_channels, output_channels, kernel_size,
            padding=self.padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            output_channels, output_channels, kernel_size,
            padding=self.padding, dilation=dilation
        )
        
        # Apply weight normalization
        self.conv1 = nn.utils.weight_norm(self.conv1)
        self.conv2 = nn.utils.weight_norm(self.conv2)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        # Residual connection
        self.downsample = nn.Conv1d(input_channels, output_channels, 1) if input_channels != output_channels else None
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, channels, time)
            mask: (batch, channels, time) - binary mask (1=keep, 0=mask)
        
        Returns:
            out: (batch, channels, time)
            mask_out: (batch, channels, time) - updated mask
        """
        # Apply mask to input if provided
        if mask is not None:
            x = x * mask
        
        # First convolution
        out = self.conv1(x)
        out = out[:, :, :x.size(2)]  # Trim to original size (causal)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Apply mask after first conv
        if mask is not None:
            out = out * mask
        
        # Second convolution
        out = self.conv2(out)
        out = out[:, :, :x.size(2)]  # Trim to original size (causal)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Apply mask after second conv
        if mask is not None:
            out = out * mask
        
        # Residual connection
        res = x if self.downsample is None else self.downsample(x)
        
        return out + res, mask


class MaskedTCNEncoder(nn.Module):
    """
    Masked TCN Encoder: Generates multiple mask views and extracts features for each
    
    Key Features:
    1. Generates M random Bernoulli masks per forward pass
    2. Each mask creates a different "view" of the input
    3. Applies partial/masked convolution for each view
    4. Returns M feature vectors for attention aggregation
    """
    def __init__(self, input_dim, latent_dim, num_blocks, hidden_dim, kernel_size, dropout=0.0):
        super(MaskedTCNEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_blocks = num_blocks
        
        # Initial projection
        self.input_proj = nn.Conv1d(input_dim, hidden_dim, 1)
        
        # TCN blocks with increasing dilation
        self.tcn_blocks = nn.ModuleList()
        for i in range(num_blocks):
            dilation = 2 ** i
            in_channels = hidden_dim if i == 0 else hidden_dim
            self.tcn_blocks.append(
                MaskedTCNBlock(in_channels, hidden_dim, kernel_size, dilation, dropout)
            )
        
        # Project to latent space (mu and logvar)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def generate_masks(self, batch_size, input_dim, window_size, num_masks, mask_dropout=0.5, device='cuda'):
        """
        Generate M random Bernoulli masks
        
        Mask strategy:
        - Only mask history [t-p, t-1], keep target t unchanged
        - Each mask randomly drops ~50% of time steps
        - Ensure at least 1 position is kept in history
        
        Args:
            batch_size: Batch size
            input_dim: Number of features
            window_size: Length of time window
            num_masks: Number of masks to generate (M)
            mask_dropout: Probability of masking each time step
            device: Device to create masks on
            
        Returns:
            masks: List of (batch, input_dim, window_size) tensors, length M
        """
        masks = []
        
        for _ in range(num_masks):
            mask = torch.ones(batch_size, input_dim, window_size, device=device)
            
            if window_size > 1:
                # Generate random Bernoulli mask for history [0, T-2]
                prefix_mask = torch.bernoulli(torch.ones(window_size - 1) * (1 - mask_dropout))
                
                # Ensure at least 1 position is kept
                if prefix_mask.sum() == 0:
                    keep_idx = np.random.randint(0, window_size - 1)
                    prefix_mask[keep_idx] = 1
                
                # Apply mask to all features at these time positions
                for t in range(window_size - 1):
                    if prefix_mask[t] == 0:
                        mask[:, :, t] = 0
            
            # Always keep the last time step (target)
            mask[:, :, -1] = 1
            
            masks.append(mask)
        
        return masks
    
    def forward(self, x, num_masks=5, mask_dropout=0.5, masks=None):
        """
        Forward pass with multiple mask views
        
        Args:
            x: (batch, input_dim, window_size)
            num_masks: Number of masks to generate (M)
            mask_dropout: Dropout rate for Bernoulli masks
            masks: Optional pre-generated masks (for two-view consistency)
            
        Returns:
            masked_features: List of dicts, each containing:
                - 'mu': (batch, latent_dim)
                - 'logvar': (batch, latent_dim)
                - 'mask': (batch, input_dim, window_size)
            Length of list: M
        """
        # Handle input shape - support both (B, D) and (B, D, W)
        if x.dim() == 2:
            # Input is (batch_size, input_dim), add window dimension
            batch_size, input_dim = x.shape
            window_size = 1
            x = x.unsqueeze(-1)  # (batch_size, input_dim, 1)
        elif x.dim() == 3:
            batch_size, input_dim, window_size = x.shape
        else:
            raise ValueError(f"Expected input with 2 or 3 dimensions, got {x.dim()}")
        
        device = x.device
        
        # Generate or use provided masks
        if masks is None:
            masks = self.generate_masks(batch_size, input_dim, window_size, num_masks, mask_dropout, device)
        
        masked_features = []
        
        # Process each mask view
        for mask in masks:
            # Apply mask to input
            x_masked = x * mask
            
            # Initial projection
            h = self.input_proj(x_masked)
            
            # Create a mask that matches hidden_dim instead of input_dim
            # We use max pooling across input_dim to get a binary temporal mask
            # Shape: (batch, 1, window_size) -> broadcast to (batch, hidden_dim, window_size)
            temporal_mask = (mask.sum(dim=1, keepdim=True) > 0).float()  # (batch, 1, window_size)
            
            # Pass through TCN blocks with temporal mask
            for block in self.tcn_blocks:
                h, _ = block(h, mask=temporal_mask)
            
            # Global average pooling over time (only on non-masked positions)
            # Weight by temporal mask to avoid averaging over masked positions
            mask_sum = temporal_mask.sum(dim=2, keepdim=True) + 1e-8  # (batch, 1, 1)
            h_pooled = (h * temporal_mask).sum(dim=2) / mask_sum.squeeze(2)  # (batch, hidden_dim)
            
            # Project to latent space
            mu = self.fc_mu(h_pooled)
            logvar = self.fc_logvar(h_pooled)
            
            masked_features.append({
                'mu': mu,
                'logvar': logvar,
                'mask': mask
            })
        
        return masked_features


class AttentionOverMasks(nn.Module):
    """
    Attention-over-Masks Aggregator
    
    Aggregates M feature vectors from different mask views into a single robust feature.
    Uses the mask itself as a "token" representation to learn which masks are more reliable.
    
    Architecture:
    - Input: M features {h^(m)} and their corresponding masks
    - Process masks to create token representations
    - Apply multi-head attention to aggregate features
    - Output: Single aggregated feature z_tilde
    """
    def __init__(self, latent_dim, num_heads=4, hidden_dim=128, dropout=0.0):
        super(AttentionOverMasks, self).__init__()
        
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        
        # Multi-head Self-Attention (simplified - no mask encoding needed)
        # Simply aggregate features from M mask views
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, latent_dim)
        )
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, masked_features):
        """
        Args:
            masked_features: Either:
                - List of dicts, each containing 'mu', 'logvar', 'mask' (Length: M)
                - Tensor of shape (batch, M, latent_dim) - pre-stacked features
            
        Returns:
            z_tilde: (batch, latent_dim) - aggregated feature
            attention_weights: (batch, M, M) - attention weights for analysis
        """
        # Handle both list of dicts and pre-stacked tensor inputs
        if isinstance(masked_features, list):
            # Extract features from M mask views
            features = torch.stack([f['mu'] for f in masked_features], dim=1)  # (batch, M, latent_dim)
        else:
            # Already a tensor (batch, M, latent_dim)
            features = masked_features
        
        batch_size, num_masks, latent_dim = features.shape
        
        # Multi-head Self-Attention
        # Q, K, V all come from features (self-attention)
        attn_output, attn_weights = self.multihead_attn(
            query=features,
            key=features,
            value=features,
            need_weights=True
        )  # attn_output: (batch, M, latent_dim), attn_weights: (batch, M, M)
        
        # Residual Connection + Normalization
        features = self.norm1(features + self.dropout(attn_output))
        
        # Feed-Forward Network
        ffn_output = self.ffn(features)
        features = self.norm2(features + self.dropout(ffn_output))
        
        # Aggregate: Mean pooling over M mask views
        z_tilde = torch.mean(features, dim=1)  # (batch, latent_dim)
        
        return z_tilde, attn_weights


class MaskedCausalVAE_TCN(nn.Module):
    """
    Masked Causal VAE with TCN
    
    Enhanced version of CausalVAE_TCN with:
    1. Masked TCN encoders for causal and style features
    2. Attention aggregators to fuse multi-mask views
    3. Two-view consistency loss for robust representation learning
    """
    def __init__(self, input_dim, window_size, latent_dim_c, latent_dim_s,
                 num_tcn_blocks=2, tcn_hidden_dim=32, kernel_size=3, dropout=0.0,
                 num_masks=5, mask_dropout=0.5,
                 attention_num_heads=4, attention_hidden_dim=128,
                 use_predictor=False, predictor_config=None):
        super(MaskedCausalVAE_TCN, self).__init__()
        
        self.input_dim = input_dim
        self.window_size = window_size
        self.latent_dim_c = latent_dim_c
        self.latent_dim_s = latent_dim_s
        self.num_masks = num_masks
        self.mask_dropout = mask_dropout
        
        # Masked Causal Encoder
        self.masked_causal_encoder = MaskedTCNEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim_c,
            num_blocks=num_tcn_blocks,
            hidden_dim=tcn_hidden_dim,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        # Causal Attention Aggregator
        self.causal_attention = AttentionOverMasks(
            latent_dim=latent_dim_c,
            num_heads=attention_num_heads,
            hidden_dim=attention_hidden_dim,
            dropout=dropout
        )
        
        # Masked Style Encoder
        self.masked_style_encoder = MaskedTCNEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim_s,
            num_blocks=num_tcn_blocks,
            hidden_dim=tcn_hidden_dim,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        # Style Attention Aggregator
        self.style_attention = AttentionOverMasks(
            latent_dim=latent_dim_s,
            num_heads=attention_num_heads,
            hidden_dim=attention_hidden_dim,
            dropout=dropout
        )
        
        # Decoder
        self.decoder = self._build_decoder(latent_dim_c + latent_dim_s, tcn_hidden_dim, num_tcn_blocks, input_dim)
        
        # Optional Causal Dynamics Predictor
        self.use_predictor = use_predictor
        self.causal_predictor = None
        self.predictor_type = None
        
        if use_predictor and predictor_config is not None:
            predictor_type = predictor_config.get('type', 'koopman')  # default to koopman (tcn is unavailable)
            
            if predictor_type == 'tcn':
                # TCN predictor is unavailable - causal_dynamics_predictor.py does not exist
                raise NotImplementedError(
                    f"TCN predictor is not available. "
                    f"File 'models/causal_dynamics_predictor.py' does not exist. "
                    f"Please use predictor_type='koopman' instead in your config."
                )
                
            elif predictor_type == 'koopman':
                # Try multiple import paths
                try:
                    # Try local import first
                    from .koopman_predictor import KoopmanPredictor
                except ImportError:
                    try:
                        # Try from models directory
                        from koopman_predictor import KoopmanPredictor
                    except ImportError:
                        try:
                            # Try from parent directory
                            import sys
                            import os
                            parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                            if parent_dir not in sys.path:
                                sys.path.insert(0, parent_dir)
                            from models.koopman_operator import KoopmanPredictor
                        except ImportError:
                            # Final fallback: try koopman_operator from parent
                            from models.koopman_predictor import KoopmanPredictor
                
                # KoopmanPredictor only accepts latent_dim_c, reg_type, and init_type
                self.causal_predictor = KoopmanPredictor(
                    latent_dim_c=latent_dim_c,
                    reg_type=predictor_config.get('reg_type', 'frobenius'),
                    init_type=predictor_config.get('init_type', 'identity')
                )
                self.predictor_type = 'koopman'
                
            else:
                raise ValueError(f"Unknown predictor_type: {predictor_type}. Must be 'tcn' or 'koopman'")
    
    def _build_decoder(self, latent_dim_total, hidden_dim, num_blocks, output_dim):
        """
        Build decoder network that accepts z_c and z_s separately
        
        Returns a JointDecoder to maintain compatibility with the training code
        """
        # Try to import from parent directory first, then from local models
        try:
            import sys
            import os
            parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if parent_dir not in sys.path:
                sys.path.insert(0, parent_dir)
            from models.causal_vae_tcn import JointDecoder
        except ImportError:
            # If that fails, define a simple JointDecoder inline
            class JointDecoder(nn.Module):
                """Joint Decoder - Reconstruct from [z^c, z^s]"""
                def __init__(self, input_dim, window_size, latent_dim_c, latent_dim_s,
                             num_blocks=3, hidden_dim=64, kernel_size=3, dropout=0.2):
                    super(JointDecoder, self).__init__()
                    self.input_dim = input_dim
                    self.window_size = window_size
                    self.latent_dim_total = latent_dim_c + latent_dim_s
                    
                    # Projection from latent to initial features
                    self.fc = nn.Linear(self.latent_dim_total, input_dim * window_size)
                    self.use_layer_norm1 = (input_dim > 1)
                    if self.use_layer_norm1:
                        self.layer_norm1 = nn.LayerNorm(input_dim)
                    
                    # Simple decoder without TCN blocks for fallback
                    self.tcn_stack = None
                    self.output_proj = None
                
                def forward(self, z_c, z_s):
                    """
                    Args:
                        z_c: (batch, latent_dim_c) - Causal features
                        z_s: (batch, latent_dim_s) - Style features
                    Returns:
                        x_recon: (batch, input_dim, window_size)
                    """
                    z = torch.cat([z_c, z_s], dim=1)
                    h = self.fc(z)
                    h = h.reshape(h.size(0), self.input_dim, self.window_size)
                    
                    if self.use_layer_norm1:
                        h = h.permute(0, 2, 1)
                        h = self.layer_norm1(h)
                        h = h.permute(0, 2, 1)
                    
                    return h
        
        # Create a JointDecoder that accepts (z_c, z_s) as separate arguments
        decoder = JointDecoder(
            input_dim=output_dim,
            window_size=self.window_size,
            latent_dim_c=self.latent_dim_c,
            latent_dim_s=self.latent_dim_s,
            num_blocks=num_blocks,
            hidden_dim=hidden_dim,
            kernel_size=3,
            dropout=0.0
        )
        
        return decoder
    
    def encode(self, x, num_masks=None, return_all_views=False):
        """
        Encode input with multiple mask views and aggregate
        
        Args:
            x: (batch, input_dim, window_size)
            num_masks: Number of masks (default: self.num_masks)
            return_all_views: If True, return all mask views (for consistency loss)
            
        Returns:
            If return_all_views=False:
                z_c_tilde: (batch, latent_dim_c) - aggregated causal feature
                z_s_tilde: (batch, latent_dim_s) - aggregated style feature
                logvar_c: (batch, latent_dim_c) - causal logvar (averaged)
                logvar_s: (batch, latent_dim_s) - style logvar (averaged)
            
            If return_all_views=True:
                causal_features: List of mask views
                style_features: List of mask views
                z_c_tilde, z_s_tilde, logvar_c, logvar_s: as above
        """
        if num_masks is None:
            num_masks = self.num_masks
        
        # Extract causal features with M masks
        causal_features = self.masked_causal_encoder(x, num_masks=num_masks, mask_dropout=self.mask_dropout)
        
        # Extract style features with M masks (independent masks)
        style_features = self.masked_style_encoder(x, num_masks=num_masks, mask_dropout=self.mask_dropout)
        
        # Aggregate causal features
        z_c_tilde, _ = self.causal_attention(causal_features)
        
        # Aggregate style features
        z_s_tilde, _ = self.style_attention(style_features)
        
        # Average logvar across masks
        logvar_c = torch.stack([f['logvar'] for f in causal_features], dim=0).mean(dim=0)
        logvar_s = torch.stack([f['logvar'] for f in style_features], dim=0).mean(dim=0)
        
        if return_all_views:
            return causal_features, style_features, z_c_tilde, z_s_tilde, logvar_c, logvar_s
        else:
            return z_c_tilde, z_s_tilde, logvar_c, logvar_s
    
    def decode(self, z_c, z_s):
        """
        Decode latent features to reconstruct input
        
        Args:
            z_c: (batch, latent_dim_c)
            z_s: (batch, latent_dim_s)
            
        Returns:
            x_recon: (batch, input_dim, window_size)
        """
        # Use JointDecoder which accepts z_c and z_s separately
        return self.decoder(z_c, z_s)
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, return_all_views=False):
        """
        Forward pass
        
        Args:
            x: (batch, input_dim, window_size)
            return_all_views: If True, return all mask views for consistency loss
            
        Returns:
            x_recon: (batch, input_dim, window_size)
            mu_c, logvar_c: Causal latent distribution
            mu_s, logvar_s: Style latent distribution
            z_c, z_s: Sampled latent features
            
            If return_all_views=True, also returns:
                causal_features, style_features: List of mask views
        """
        # Encode
        if return_all_views:
            causal_features, style_features, mu_c, mu_s, logvar_c, logvar_s = self.encode(x, return_all_views=True)
        else:
            mu_c, mu_s, logvar_c, logvar_s = self.encode(x, return_all_views=False)
        
        # Reparameterize
        z_c = self.reparameterize(mu_c, logvar_c)
        z_s = self.reparameterize(mu_s, logvar_s)
        
        # Decode
        x_recon = self.decode(z_c, z_s)
        
        if return_all_views:
            return x_recon, mu_c, logvar_c, mu_s, logvar_s, z_c, z_s, causal_features, style_features
        else:
            return x_recon, mu_c, logvar_c, mu_s, logvar_s, z_c, z_s

