"""
Training Module (Online Streaming Path)

Contains training-related methods used by the streaming online detection path:
- train_step_warmup: Training during warm-up phase (called by warmup_phase)
- collect_expert_statistics: Collect SLR threshold & z_s stats for an expert
- warmup_phase: Complete warm-up phase execution (called by warmup_phase_streaming)
"""

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

try:
    # Try relative import first (when used as package)
    from ..models.masked_causal_vae_tcn import MaskedCausalVAE_TCN
    from ..utils.data_utils import create_data_loader
    from ..utils.sequential_data_loader import create_sequential_loader
except ImportError:
    # Fallback to absolute import (when running main.py directly)
    from models.masked_causal_vae_tcn import MaskedCausalVAE_TCN
    from utils.data_utils import create_data_loader
    from utils.sequential_data_loader import create_sequential_loader


def train_step_warmup(self, x, expert_idx, history=None):
    """
    Training step during warm-up phase with Masked TCN and Consistency Loss
    
    During warm-up:
    - All components are trainable (causal encoder, predictor, first expert)
    - Uses dual-view consistency loss to prevent model collapse
    - Trains on initial normal data to establish baseline
    
    Args:
        x: Input batch (batch_size, input_dim, window_size)
        expert_idx: Index of expert to train
        history: Historical causal features for prediction
        
    Returns:
        loss_dict: Dictionary of losses
    """
    expert = self.experts[expert_idx]
    
    # ========== View A: First set of M masks for reconstruction ==========
    causal_features_a = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
    causal_mu_stack = torch.stack([f['mu'] for f in causal_features_a], dim=1)
    mu_c_a, _ = self.causal_attention(causal_mu_stack)
    logvar_c_a = torch.stack([f['logvar'] for f in causal_features_a], dim=1).mean(dim=1)
    z_c_a = mu_c_a + torch.exp(0.5 * logvar_c_a) * torch.randn_like(logvar_c_a)
    
    style_features_a = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
    style_mu_stack = torch.stack([f['mu'] for f in style_features_a], dim=1)
    mu_s_a, _ = expert.style_attention(style_mu_stack)
    logvar_s_a = torch.stack([f['logvar'] for f in style_features_a], dim=1).mean(dim=1)
    z_s_a = mu_s_a + torch.exp(0.5 * logvar_s_a) * torch.randn_like(logvar_s_a)
    
    # Decode
    decoder = self.get_decoder(expert_idx)
    x_recon_a = decoder(z_c_a, z_s_a)
    
    # Reconstruction loss
    loss_mode = getattr(self.args, 'loss_mode', 'last_step')
    if loss_mode == 'last_step':
        recon_loss = F.mse_loss(x_recon_a[:, :, -1], x[:, :, -1])
    else:
        recon_loss = F.mse_loss(x_recon_a, x)
    
    # KL divergence losses
    kld_c = -0.5 * torch.mean(1 + logvar_c_a - mu_c_a.pow(2) - logvar_c_a.exp())
    kld_s = -0.5 * torch.mean(1 + logvar_s_a - mu_s_a.pow(2) - logvar_s_a.exp())
    
    # HSIC independence loss
    hsic_loss = self.compute_hsic(z_c_a, z_s_a)
    
    # No diversity loss during warm-up (only one expert)
    diversity_loss = torch.tensor(0.0, device=self.device)
    
    # ========== View B: Second set of M masks for consistency loss ==========
    causal_features_b = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
    causal_mu_stack_b = torch.stack([f['mu'] for f in causal_features_b], dim=1)
    mu_c_b, _ = self.causal_attention(causal_mu_stack_b)
    
    style_features_b = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
    style_mu_stack_b = torch.stack([f['mu'] for f in style_features_b], dim=1)
    mu_s_b, _ = expert.style_attention(style_mu_stack_b)
    
    # Consistency loss with stop-gradient (prevents model collapse)
    L_c_cons = F.mse_loss(mu_c_a, mu_c_b.detach())
    L_s_cons = F.mse_loss(mu_s_a, mu_s_b.detach())
    
    # Predictor loss (if applicable)
    # Multi-step one-step Koopman loss: for each consecutive pair (z_c^i, z_c^{i+1})
    # in [history..., current], compute MSE(K*z_c^i, z_c^{i+1}) and average.
    # This avoids degenerate behavior caused by varying batch sizes, and makes
    # full use of the history window instead of only the last step.
    pred_loss = torch.tensor(0.0, device=self.device)
    if self.causal_predictor is not None and history is not None and len(history) >= 1:
        h = min(len(history), self.args.history_length)
        recent_history = history[-h:]  # list of h tensors, each (batch, latent_dim_c)

        if all(hh.size(0) == mu_c_a.size(0) for hh in recent_history):
            # Build full sequence: [z_c^{t-h}, ..., z_c^{t-1}, z_c^t]
            # shape: (batch, h+1, latent_dim_c)
            all_steps = torch.stack(recent_history + [mu_c_a], dim=1)

            # Z:      source steps (batch, h, d) — z_c^{t-h} ... z_c^{t-1}
            # Z_plus: target steps (batch, h, d) — z_c^{t-h+1} ... z_c^t
            Z      = all_steps[:, :-1, :]
            Z_plus = all_steps[:, 1:,  :]

            # Average MSE over all h consecutive one-step prediction pairs
            pred_loss = self.causal_predictor.compute_koopman_loss(Z, Z_plus)

    # Total loss
    total_loss = recon_loss + \
                 self.beta * (kld_c + kld_s) + \
                 self.lambda_hsic * hsic_loss + \
                 self.lambda_c_cons * L_c_cons + \
                 self.lambda_s_cons * L_s_cons + \
                 self.lambda_pred * pred_loss
    
    # Backward pass
    self.optimizer.zero_grad()
    total_loss.backward()
    
    # Gradient clipping (prevents gradient explosion)
    if hasattr(self.args, 'grad_clip') and self.args.grad_clip > 0:
        # Collect all parameters managed by the optimizer
        params_to_clip = []
        for param_group in self.optimizer.param_groups:
            params_to_clip.extend(param_group['params'])
        torch.nn.utils.clip_grad_norm_(params_to_clip, self.args.grad_clip)
    
    self.optimizer.step()
    
    loss_dict = {
        'total': total_loss.item(),
        'recon': recon_loss.item(),
        'kld_c': kld_c.item(),
        'kld_s': kld_s.item(),
        'hsic': hsic_loss.item(),
        'diversity': diversity_loss.item(),
        'c_cons': L_c_cons.item(),
        's_cons': L_s_cons.item(),
        'pred': pred_loss.item(),
        'trained': True
    }
    
    return loss_dict


def _train_step_online_UNUSED(self, x, expert_idx, history=None, train_mode=True):
    """
    [OFFLINE PATH ONLY - NOT used by test_energy_storage.py]
    Online single-step training used only by online_training_phase (main.py).
    The streaming online path uses _compute_loss_single_expert in _online_adaptation.py.
    """
    expert = self.experts[expert_idx]
    
    # Check if expert is trainable
    expert_trainable = any(p.requires_grad for p in expert.masked_style_encoder.parameters())
    
    if not train_mode or not expert_trainable:
        # If expert is frozen or in eval mode, just do forward pass
        with torch.no_grad():
            causal_features = self.masked_causal_encoder(x, num_masks=1, mask_dropout=0.0)
            causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
            mu_c, _ = self.causal_attention(causal_mu_stack)
            z_c = mu_c
            
            style_features = expert.masked_style_encoder(x, num_masks=1, mask_dropout=0.0)
            style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
            mu_s, _ = expert.style_attention(style_mu_stack)
            z_s = mu_s
            
            decoder = self.get_decoder(expert_idx)
            x_recon = decoder(z_c, z_s)
            
            loss_mode = getattr(self.args, 'loss_mode', 'last_step')
            if loss_mode == 'last_step':
                recon_loss = F.mse_loss(x_recon[:, :, -1], x[:, :, -1])
            else:
                recon_loss = F.mse_loss(x_recon, x)
            
            return {
                'total': recon_loss.item(),
                'recon': recon_loss.item(),
                'kld_c': 0.0,
                'kld_s': 0.0,
                'hsic': 0.0,
                'diversity': 0.0,
                'c_cons': 0.0,
                's_cons': 0.0,
                'pred': 0.0,
                'trained': False
            }
    
    # Check if causal encoder is frozen
    causal_encoder_frozen = not any(p.requires_grad for p in self.masked_causal_encoder.parameters())
    
    # ========== View A: First set of M masks for reconstruction ==========
    if causal_encoder_frozen:
        with torch.no_grad():
            causal_features_a = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
            causal_mu_stack_a = torch.stack([f['mu'] for f in causal_features_a], dim=1)
            mu_c_a, _ = self.causal_attention(causal_mu_stack_a)
            logvar_c_a = torch.stack([f['logvar'] for f in causal_features_a], dim=1).mean(dim=1)
        z_c_a = mu_c_a + torch.exp(0.5 * logvar_c_a) * torch.randn_like(logvar_c_a)
        z_c_a = z_c_a.detach()
    else:
        causal_features_a = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        causal_mu_stack_a = torch.stack([f['mu'] for f in causal_features_a], dim=1)
        mu_c_a, _ = self.causal_attention(causal_mu_stack_a)
        logvar_c_a = torch.stack([f['logvar'] for f in causal_features_a], dim=1).mean(dim=1)
        z_c_a = mu_c_a + torch.exp(0.5 * logvar_c_a) * torch.randn_like(logvar_c_a)
    
    # Style encoding
    style_features_a = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
    style_mu_stack_a = torch.stack([f['mu'] for f in style_features_a], dim=1)
    mu_s_a, _ = expert.style_attention(style_mu_stack_a)
    logvar_s_a = torch.stack([f['logvar'] for f in style_features_a], dim=1).mean(dim=1)
    z_s_a = mu_s_a + torch.exp(0.5 * logvar_s_a) * torch.randn_like(logvar_s_a)
    
    # Decoding
    decoder = self.get_decoder(expert_idx)
    x_recon_a = decoder(z_c_a, z_s_a)
    
    # Reconstruction loss
    loss_mode = getattr(self.args, 'loss_mode', 'last_step')
    if loss_mode == 'last_step':
        recon_loss = F.mse_loss(x_recon_a[:, :, -1], x[:, :, -1])
    else:
        recon_loss = F.mse_loss(x_recon_a, x)
    
    # KL divergence losses
    kld_c = -0.5 * torch.mean(1 + logvar_c_a - mu_c_a.pow(2) - logvar_c_a.exp())
    kld_s = -0.5 * torch.mean(1 + logvar_s_a - mu_s_a.pow(2) - logvar_s_a.exp())
    
    # HSIC independence loss
    if causal_encoder_frozen:
        hsic_loss = self.compute_hsic(z_c_a.detach(), z_s_a)
    else:
        hsic_loss = self.compute_hsic(z_c_a, z_s_a)
    
    # Diversity contrastive loss
    diversity_loss = self.compute_diversity_loss(z_s_a, expert_idx)
    
    # ========== View B: Second set of M masks for consistency loss ==========
    if causal_encoder_frozen:
        L_c_cons = torch.tensor(0.0, device=self.device)
        
        style_features_b = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        style_mu_stack_b = torch.stack([f['mu'] for f in style_features_b], dim=1)
        mu_s_b, _ = expert.style_attention(style_mu_stack_b)
        L_s_cons = F.mse_loss(mu_s_a, mu_s_b.detach())
    else:
        causal_features_b = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        causal_mu_stack_b = torch.stack([f['mu'] for f in causal_features_b], dim=1)
        mu_c_b, _ = self.causal_attention(causal_mu_stack_b)
        
        style_features_b = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        style_mu_stack_b = torch.stack([f['mu'] for f in style_features_b], dim=1)
        mu_s_b, _ = expert.style_attention(style_mu_stack_b)
        
        L_c_cons = F.mse_loss(mu_c_a, mu_c_b.detach())
        L_s_cons = F.mse_loss(mu_s_a, mu_s_b.detach())
    
    # Predictor loss
    # Multi-step one-step Koopman loss: for each consecutive pair (z_c^i, z_c^{i+1})
    # in [history..., current], compute MSE(K*z_c^i, z_c^{i+1}) and average.
    pred_loss = torch.tensor(0.0, device=self.device)
    predictor_frozen = self.causal_predictor is None or \
                      not any(p.requires_grad for p in self.causal_predictor.parameters())

    if not predictor_frozen and history is not None and len(history) >= 1:
        h = min(len(history), self.args.history_length)
        recent_history = history[-h:]  # list of h tensors, each (batch, latent_dim_c)

        if all(hh.size(0) == mu_c_a.size(0) for hh in recent_history):
            # Build full sequence: [z_c^{t-h}, ..., z_c^{t-1}, z_c^t]
            # shape: (batch, h+1, latent_dim_c)
            all_steps = torch.stack(recent_history + [mu_c_a], dim=1)

            # Z:      source steps (batch, h, d) — z_c^{t-h} ... z_c^{t-1}
            # Z_plus: target steps (batch, h, d) — z_c^{t-h+1} ... z_c^t
            Z      = all_steps[:, :-1, :]
            Z_plus = all_steps[:, 1:,  :]

            # Average MSE over all h consecutive one-step prediction pairs
            pred_loss = self.causal_predictor.compute_koopman_loss(Z, Z_plus)

    # Total loss
    if causal_encoder_frozen:
        total_loss = recon_loss + \
                     self.beta * kld_s + \
                     self.lambda_hsic * hsic_loss + \
                     self.lambda_diversity * diversity_loss + \
                     self.lambda_s_cons * L_s_cons
    else:
        total_loss = recon_loss + \
                     self.beta * (kld_c + kld_s) + \
                     self.lambda_hsic * hsic_loss + \
                     self.lambda_diversity * diversity_loss + \
                     self.lambda_c_cons * L_c_cons + \
                     self.lambda_s_cons * L_s_cons + \
                     self.lambda_pred * pred_loss
    
    # Backward pass
    self.optimizer.zero_grad()
    total_loss.backward()
    
    # Verify no gradient flows to frozen components
    if causal_encoder_frozen:
        for param in self.masked_causal_encoder.parameters():
            if param.grad is not None:
                param.grad = None
        for param in self.causal_attention.parameters():
            if param.grad is not None:
                param.grad = None
    
    if predictor_frozen and self.causal_predictor is not None:
        for param in self.causal_predictor.parameters():
            if param.grad is not None:
                param.grad = None
    
    # Check frozen experts and clear any gradients
    for i, exp in enumerate(self.experts):
        if i != expert_idx:
            expert_frozen = not any(p.requires_grad for p in exp.masked_style_encoder.parameters())
            if expert_frozen:
                # Clear gradients in frozen expert's style encoder
                for param in exp.masked_style_encoder.parameters():
                    if param.grad is not None:
                        param.grad = None
                # Clear gradients in frozen expert's attention
                for param in exp.style_attention.parameters():
                    if param.grad is not None:
                        param.grad = None
                # Clear gradients in frozen expert's decoder (if not shared)
                if not self.use_shared_decoder and exp.decoder is not None:
                    for param in exp.decoder.parameters():
                        if param.grad is not None:
                            param.grad = None
    
    # Gradient clipping (prevents gradient explosion)
    if hasattr(self.args, 'grad_clip') and self.args.grad_clip > 0:
        # Collect all parameters managed by the optimizer
        params_to_clip = []
        for param_group in self.optimizer.param_groups:
            params_to_clip.extend(param_group['params'])
        torch.nn.utils.clip_grad_norm_(params_to_clip, self.args.grad_clip)
    
    self.optimizer.step()
    
    loss_dict = {
        'total': total_loss.item(),
        'recon': recon_loss.item(),
        'kld_c': kld_c.item() if not causal_encoder_frozen else 0.0,
        'kld_s': kld_s.item(),
        'hsic': hsic_loss.item(),
        'diversity': diversity_loss.item(),
        'c_cons': L_c_cons.item(),
        's_cons': L_s_cons.item(),
        'pred': pred_loss.item(),
        'trained': True
    }
    
    return loss_dict


def collect_expert_statistics(self, data_loader, expert_idx, slr_quantile=0.95):
    """
    Collect statistics for an expert: mean, std of z_s, and SLR threshold
    Uses multiple random masks to get robust statistics and prevent anomaly contamination.
    
    Args:
        data_loader: DataLoader for the data
        expert_idx: Index of expert
        slr_quantile: Quantile for SLR threshold
    """
    import torch
    import numpy as np
    
    expert = self.experts[expert_idx]
    expert.eval()
    self.masked_causal_encoder.eval()
    self.causal_attention.eval()
    
    all_z_s = []
    all_slr = []
    
    # Collect z_s with no_grad
    with torch.no_grad():
        for batch_data in data_loader:
            if isinstance(batch_data, (list, tuple)):
                batch_data = batch_data[0]
            batch_data = batch_data.to(self.device)
            
            # Encode with multiple random masks
            causal_features = self.masked_causal_encoder(batch_data, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
            causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
            mu_c, _ = self.causal_attention(causal_mu_stack)
            
            style_features = expert.masked_style_encoder(batch_data, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
            style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
            mu_s, _ = expert.style_attention(style_mu_stack)
            
            all_z_s.append(mu_s.detach().cpu())
    
    # Compute SLR WITHOUT no_grad
    for batch_data in data_loader:
        if isinstance(batch_data, (list, tuple)):
            batch_data = batch_data[0]
        batch_data = batch_data.to(self.device)
        
        # Compute SLR for each sample
        for i in range(batch_data.size(0)):
            x_i = batch_data[i:i+1]
            slr, _ = self.compute_slr(x_i, expert_idx, map_epochs=self.args.map_epochs_stat)
            all_slr.append(slr)
    
    # Compute statistics
    all_z_s = torch.cat(all_z_s, dim=0)
    
    expert.z_s_mean = torch.mean(all_z_s, dim=0).to(self.device)
    expert.z_s_std = torch.std(all_z_s, dim=0).to(self.device) + 1e-6
    
    # Set expert threshold using configured quantile
    # High SLR values indicate poor match -> drift detection
    expert.slr_threshold = np.quantile(all_slr, self.args.slr_quantile)
    
    print(f"\n✓ Collected statistics for Expert {expert_idx}:")
    print(f"  z_s mean range: [{expert.z_s_mean.min().item():.4f}, {expert.z_s_mean.max().item():.4f}]")
    print(f"  z_s std range: [{expert.z_s_std.min().item():.4f}, {expert.z_s_std.max().item():.4f}]")
    print(f"  SLR threshold ({self.args.slr_quantile*100:.0f}th percentile): {expert.slr_threshold:.6f}")
    print(f"  SLR range: [{np.min(all_slr):.6f}, {np.max(all_slr):.6f}]")
    
    self.training_history['expert_slr_thresholds'].append(expert.slr_threshold)
    
    # Restore training mode
    expert.train()
    self.masked_causal_encoder.train()
    self.causal_attention.train()
    if self.causal_predictor is not None:
        self.causal_predictor.train()
    if self.use_shared_decoder and self.shared_decoder is not None:
        self.shared_decoder.train()


def warmup_phase(self, train_loader):
    """
    Warm-up phase: Train first expert + causal encoder/predictor
    
    Args:
        train_loader: DataLoader for warm-up data
    """
    print("\n" + "="*80)
    print("WARM-UP PHASE: Training First Expert + Causal Components")
    print("="*80)
    
    try:
        from ..models.masked_causal_vae_tcn import MaskedCausalVAE_TCN
    except ImportError:
        from models.masked_causal_vae_tcn import MaskedCausalVAE_TCN
    
    # Create first expert
    base_model = MaskedCausalVAE_TCN(
        input_dim=self.args.input_dim,
        window_size=getattr(self.args, 'window_size', 10),
        latent_dim_c=self.args.latent_dim_c,
        latent_dim_s=self.args.latent_dim_s,
        num_tcn_blocks=self.args.num_tcn_blocks,
        tcn_hidden_dim=self.args.tcn_hidden_dim,
        kernel_size=self.args.kernel_size,
        dropout=self.args.dropout,
        use_predictor=getattr(self.args, 'use_causal_predictor', False),
        predictor_config=getattr(self.args, 'predictor_config', None),
        num_masks=self.num_masks,
        attention_num_heads=getattr(self.args, 'attention_num_heads', 4),
        attention_hidden_dim=getattr(self.args, 'attention_hidden_dim', 128)
    ).to(self.device)
    
    # Copy components
    self.masked_causal_encoder = base_model.masked_causal_encoder
    self.causal_attention = base_model.causal_attention
    self.causal_predictor = base_model.causal_predictor if hasattr(base_model, 'causal_predictor') else None
    
    if self.use_shared_decoder:
        self.shared_decoder = base_model.decoder
    
    # Create first expert
    self.create_first_expert(base_model)
    
    # Setup optimizer
    params = list(self.masked_causal_encoder.parameters()) + \
             list(self.causal_attention.parameters()) + \
             list(self.experts[0].masked_style_encoder.parameters()) + \
             list(self.experts[0].style_attention.parameters())
    
    if self.use_shared_decoder:
        params += list(self.shared_decoder.parameters())
    else:
        params += list(self.experts[0].decoder.parameters())
    
    if self.causal_predictor is not None:
        params += list(self.causal_predictor.parameters())
    
    self.optimizer = torch.optim.Adam(params, lr=self.args.lr)
    
    # Initialize tracking lists
    self.warmup_domain_labels = []
    self.warmup_causal_features = []
    self.warmup_style_features = []
    self.warmup_slr_values = []
    
    history_buffer = []
    warmup_sample_count = 0
    all_warmup_data = []
    
    # Training loop
    for epoch in range(self.args.warmup_epochs):
        epoch_losses = []
        
        for batch_data in train_loader:
            if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                batch_data, _ = batch_data
            elif isinstance(batch_data, (list, tuple)):
                batch_data = batch_data[0]
            
            batch_data = batch_data.to(self.device)
            
            loss_dict = self.train_step_warmup(batch_data, expert_idx=0, history=history_buffer)
            epoch_losses.append(loss_dict)
            
            # Update history buffer
            if self.causal_predictor is not None:
                with torch.no_grad():
                    causal_features = self.masked_causal_encoder(batch_data, num_masks=1, mask_dropout=0.0)
                    causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
                    mu_c, _ = self.causal_attention(causal_mu_stack)
                    current_batch_size = mu_c.size(0)
                    
                    if len(history_buffer) > 0 and history_buffer[-1].size(0) != current_batch_size:
                        history_buffer.clear()
                    
                    history_buffer.append(mu_c)
                    if len(history_buffer) > self.args.history_length:
                        history_buffer.pop(0)
            
            if epoch == 0:
                warmup_sample_count += batch_data.size(0)
                all_warmup_data.append(batch_data.cpu())
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            avg_loss = np.mean([l['total'] for l in epoch_losses])
            avg_recon = np.mean([l['recon'] for l in epoch_losses])
            avg_kld_c = np.mean([l['kld_c'] for l in epoch_losses])
            avg_kld_s = np.mean([l['kld_s'] for l in epoch_losses])
            avg_hsic = np.mean([l['hsic'] for l in epoch_losses])
            avg_c_cons = np.mean([l['c_cons'] for l in epoch_losses])
            avg_s_cons = np.mean([l['s_cons'] for l in epoch_losses])
            avg_pred = np.mean([l['pred'] for l in epoch_losses])
            
            print(f"Epoch {epoch+1}/{self.args.warmup_epochs} | "
                  f"Loss: {avg_loss:.4f} | Recon: {avg_recon:.4f} | "
                  f"KLD_c: {avg_kld_c:.4f} | KLD_s: {avg_kld_s:.4f} | "
                  f"HSIC: {avg_hsic:.4f} | "
                  f"C_Cons: {avg_c_cons:.4f} | S_Cons: {avg_s_cons:.4f} | "
                  f"Pred: {avg_pred:.4f}")
    
    self.samples_processed = warmup_sample_count
    
    # Collect statistics
    self.collect_expert_statistics(train_loader, expert_idx=0, slr_quantile=self.args.slr_quantile)
    
    # Extract features
    print("\nExtracting features from warm-up samples...")
    self.masked_causal_encoder.eval()
    self.causal_attention.eval()
    self.experts[0].eval()
    
    with torch.no_grad():
        for batch_data in all_warmup_data:
            batch_data = batch_data.to(self.device)
            
            for i in range(batch_data.size(0)):
                x_i = batch_data[i:i+1]
                
                causal_features = self.masked_causal_encoder(x_i, num_masks=1, mask_dropout=0.0)
                causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
                mu_c, _ = self.causal_attention(causal_mu_stack)
                
                style_features = self.experts[0].masked_style_encoder(x_i, num_masks=1, mask_dropout=0.0)
                style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
                mu_s, _ = self.experts[0].style_attention(style_mu_stack)
                
                self.warmup_causal_features.append(mu_c.detach().cpu().numpy())
                self.warmup_style_features.append(mu_s.detach().cpu().numpy())
                self.warmup_domain_labels.append(0)
    
    # Compute SLR for subset of samples
    slr_sample_indices = list(range(0, warmup_sample_count, max(1, warmup_sample_count // 100)))
    for idx in slr_sample_indices:
        batch_idx = 0
        sample_idx = idx
        for batch_data in all_warmup_data:
            if sample_idx < batch_data.size(0):
                break
            sample_idx -= batch_data.size(0)
            batch_idx += 1
        
        if batch_idx < len(all_warmup_data):
            x_i = all_warmup_data[batch_idx][sample_idx:sample_idx+1].to(self.device)
            slr, _ = self.compute_slr(x_i, expert_idx=0, map_epochs=self.args.map_epochs_routing)
            self.warmup_slr_values.append([slr])
    
    # Pad SLR values
    for idx in range(warmup_sample_count):
        if idx not in slr_sample_indices:
            self.warmup_slr_values.insert(idx, [np.nan])
    
    # Convert to numpy arrays
    self.warmup_causal_features = np.concatenate(self.warmup_causal_features, axis=0)
    self.warmup_style_features = np.concatenate(self.warmup_style_features, axis=0)
    self.warmup_domain_labels = np.array(self.warmup_domain_labels)
    self.warmup_slr_values = np.array(self.warmup_slr_values)
    
    print(f"✓ Warm-up features extracted: causal={self.warmup_causal_features.shape}, style={self.warmup_style_features.shape}")
    print(f"✓ Warm-up domain labels: {self.warmup_domain_labels.shape}")
    
    self.is_warmup = False
    self.training_history['expert_created_at'].append(self.samples_processed)
    
    print("\n✓ Warm-up phase completed!")
    print(f"  Expert 0 ready for online training")


def _online_training_phase_UNUSED(self, train_loader):
    """
    [OFFLINE PATH ONLY - NOT used by test_energy_storage.py]
    Three-phase offline training used only by main.py.
    The streaming online path uses online_detect_and_adapt_phase in _online_adaptation.py.
    """
    print("\n" + "="*80)
    print("ONLINE TRAINING PHASE: Domain Drift Detection & Expert Creation")
    print("="*80)
    
    current_expert_idx = 0
    history_buffer = []
    
    # Initialize tracking lists
    self.train_domain_labels = []
    self.train_causal_features = []
    self.train_style_features = []
    self.train_slr_values = []
    
    # Setup optimizer
    causal_encoder_frozen = not any(p.requires_grad for p in self.masked_causal_encoder.parameters())
    
    if causal_encoder_frozen:
        if self.use_shared_decoder:
            self.optimizer = torch.optim.Adam(
                list(self.experts[current_expert_idx].masked_style_encoder.parameters()) + \
                list(self.experts[current_expert_idx].style_attention.parameters()),
                lr=self.args.lr
            )
        else:
            self.optimizer = torch.optim.Adam(
                list(self.experts[current_expert_idx].masked_style_encoder.parameters()) + \
                list(self.experts[current_expert_idx].style_attention.parameters()) + \
                list(self.experts[current_expert_idx].decoder.parameters()),
                lr=self.args.lr
            )
    else:
        params = list(self.experts[current_expert_idx].masked_style_encoder.parameters()) + \
                 list(self.experts[current_expert_idx].style_attention.parameters()) + \
                 list(self.masked_causal_encoder.parameters()) + \
                 list(self.causal_attention.parameters())
        
        if self.use_shared_decoder:
            params += list(self.shared_decoder.parameters())
        else:
            params += list(self.experts[current_expert_idx].decoder.parameters())
        
        if self.causal_predictor is not None:
            params += list(self.causal_predictor.parameters())
        
        self.optimizer = torch.optim.Adam(params, lr=self.args.lr)
    
    online_sample_idx = 0
    
    for batch_data in tqdm(train_loader, desc="Online Training"):
        if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
            batch_data, _ = batch_data
        elif isinstance(batch_data, (list, tuple)):
            batch_data = batch_data[0]
        
        batch_data = batch_data.to(self.device)
        
        for i in range(batch_data.size(0)):
            x_i = batch_data[i:i+1]
            online_sample_idx += 1
            
            # Extract features
            with torch.no_grad():
                causal_features = self.masked_causal_encoder(x_i, num_masks=1, mask_dropout=0.0)
                causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
                mu_c, _ = self.causal_attention(causal_mu_stack)
                
                style_features = self.experts[current_expert_idx].masked_style_encoder(x_i, num_masks=1, mask_dropout=0.0)
                style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
                mu_s, _ = self.experts[current_expert_idx].style_attention(style_mu_stack)
                
                self.train_causal_features.append(mu_c.detach().cpu().numpy())
                self.train_style_features.append(mu_s.detach().cpu().numpy())
            
            # Compute SLR
            if len(self.experts) > 1:
                routed_expert_idx, slr_values_all = self.route_to_expert(x_i)
                self.train_slr_values.append(slr_values_all)
                
                if routed_expert_idx != current_expert_idx:
                    new_expert_trainable = any(p.requires_grad for p in self.experts[routed_expert_idx].masked_style_encoder.parameters())
                    if new_expert_trainable:
                        current_expert_idx = routed_expert_idx
                        # Update optimizer
                        # (optimizer update logic here - simplified for length)
                
                slr = slr_values_all[current_expert_idx]
            else:
                slr, _ = self.compute_slr(x_i, current_expert_idx, map_epochs=self.args.map_epochs_routing)
                self.train_slr_values.append([slr])
            
            self.train_domain_labels.append(current_expert_idx)
            
            # Check for drift: High SLR = poor match = potential drift
            # slr_threshold is typically 90th-95th percentile (high value)
            # If SLR > threshold, the sample doesn't fit the expert well
            if slr > self.experts[current_expert_idx].slr_threshold:
                self.buffer.append(x_i.cpu())
                self.buffer_slr_values.append(slr)
                self.buffer_time_indices.append(online_sample_idx)
                
                if len(self.buffer) >= self.args.buffer_size:
                    buffer_time_array = np.array(self.buffer_time_indices)
                    recent_k = min(int(self.args.buffer_size * self.args.buffer_span_threshold), len(buffer_time_array))
                    recent_k = max(recent_k, 10)
                    
                    recent_time_indices = buffer_time_array[-recent_k:]
                    time_span = recent_time_indices[-1] - recent_time_indices[0]
                    expected_span = recent_k
                    continuity_ratio = time_span / expected_span if expected_span > 0 else float('inf')
                    should_create_expert = continuity_ratio <= (1.0 / self.args.buffer_span_threshold)
                    
                    if should_create_expert:
                        print(f"\n🔔 Domain drift detected at sample {online_sample_idx}!")
                        
                        # Freeze old experts
                        for old_expert in self.experts:
                            old_expert.freeze()
                        
                        for param in self.masked_causal_encoder.parameters():
                            param.requires_grad = False
                        for param in self.causal_attention.parameters():
                            param.requires_grad = False
                        if self.causal_predictor is not None:
                            for param in self.causal_predictor.parameters():
                                param.requires_grad = False
                        if self.use_shared_decoder:
                            for param in self.shared_decoder.parameters():
                                param.requires_grad = False
                        
                        # Create new expert
                        new_expert = self.create_new_expert(from_expert_idx=current_expert_idx)
                        new_expert_idx = len(self.experts) - 1
                        
                        # Fine-tune
                        recent_buffer_list = list(self.buffer)
                        recent_buffer_data = recent_buffer_list[-recent_k:]
                        buffer_data = torch.cat(recent_buffer_data, dim=0)
                        
                        try:
                            from ..utils.data_utils import create_data_loader as cre_loader
                        except ImportError:
                            from utils.data_utils import create_data_loader as cre_loader
                        
                        buffer_loader = cre_loader(buffer_data, batch_size=self.args.batch_size, shuffle=True)
                        
                        if self.use_shared_decoder:
                            self.optimizer = torch.optim.Adam(
                                list(new_expert.masked_style_encoder.parameters()) + \
                                list(new_expert.style_attention.parameters()),
                                lr=self.args.lr
                            )
                        else:
                            self.optimizer = torch.optim.Adam(
                                list(new_expert.masked_style_encoder.parameters()) + \
                                list(new_expert.style_attention.parameters()) + \
                                list(new_expert.decoder.parameters()),
                                lr=self.args.lr
                            )
                        
                        print(f"   Fine-tuning new expert on {len(buffer_data)} samples...")
                        for ft_epoch in range(self.args.finetune_epochs):
                            for ft_batch in buffer_loader:
                                if isinstance(ft_batch, (list, tuple)):
                                    ft_batch = ft_batch[0]
                                ft_batch = ft_batch.to(self.device)
                                loss_dict = self.train_step(ft_batch, new_expert_idx, history=history_buffer, train_mode=True)
                        
                        # Collect statistics
                        self.collect_expert_statistics(buffer_loader, new_expert_idx, slr_quantile=self.args.slr_quantile)
                        
                        current_expert_idx = new_expert_idx
                        self.training_history['expert_created_at'].append(online_sample_idx)
                        
                        # Clear buffer
                        self.buffer.clear()
                        self.buffer_slr_values.clear()
                        self.buffer_time_indices.clear()
                    else:
                        self.buffer.clear()
                        self.buffer_slr_values.clear()
                        self.buffer_time_indices.clear()
            else:
                # Normal training
                for epoch in range(self.args.online_epochs):
                    loss_dict = self.train_step(x_i, current_expert_idx, history=history_buffer, train_mode=True)
                
                if len(self.buffer) > 0:
                    self.buffer.clear()
                    self.buffer_slr_values.clear()
                    self.buffer_time_indices.clear()
            
            # Update history
            if self.causal_predictor is not None:
                with torch.no_grad():
                    causal_features = self.masked_causal_encoder(x_i, num_masks=1, mask_dropout=0.0)
                    causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
                    mu_c, _ = self.causal_attention(causal_mu_stack)
                    history_buffer.append(mu_c)
                    if len(history_buffer) > self.args.history_length:
                        history_buffer.pop(0)
            
            self.training_history['routed_to_expert'].append(current_expert_idx)
    
    self.samples_processed += online_sample_idx
    
    # Convert to numpy
    self.train_causal_features = np.concatenate(self.train_causal_features, axis=0)
    self.train_style_features = np.concatenate(self.train_style_features, axis=0)
    self.train_domain_labels = np.array(self.train_domain_labels)
    
    # Pad SLR values
    max_experts = max(len(slr_vals) for slr_vals in self.train_slr_values)
    padded_slr_values = []
    for slr_vals in self.train_slr_values:
        padded = list(slr_vals) + [np.nan] * (max_experts - len(slr_vals))
        padded_slr_values.append(padded)
    self.train_slr_values = np.array(padded_slr_values)
    
    print("\n✓ Online training phase completed!")
    print(f"  Total samples processed: {self.samples_processed}")
    print(f"  Total experts created: {len(self.experts)}")
