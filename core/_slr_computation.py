"""
SLR (Likelihood Regret) Computation Module

Functions for computing SLR and routing samples to appropriate experts.
SLR measures how well a sample fits a specific expert's domain.
"""

import torch
import torch.nn.functional as F
import numpy as np
import copy


def compute_slr(self, x, expert_idx, map_epochs=10):
    """
    Compute SLR for a sample with respect to a specific expert
    
    SLR = NLL_baseline - NLL_optimized
    - Low SLR: Sample already fits well (good match, little room for improvement)
    - High SLR: Sample doesn't fit (bad match, large gap even after optimization)
    
    Args:
        x: Input sample (1, input_dim, window_size)
        expert_idx: Index of expert to use
        map_epochs: Number of MAP optimization epochs
        
    Returns:
        slr: SLR value
        mu_s_opt: Optimized style features
    """
    expert = self.experts[expert_idx]
    
    # Step 1: Compute NLL_0 (baseline) with multiple random masks
    with torch.no_grad():
        causal_features = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
        mu_c, _ = self.causal_attention(causal_mu_stack)
        z_c = mu_c
        
        style_features = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
        mu_s, _ = expert.style_attention(style_mu_stack)
        z_s_0 = mu_s
        
        decoder = self.get_decoder(expert_idx)
        x_recon_0 = decoder(z_c, z_s_0)
        
        loss_mode = getattr(self.args, 'loss_mode', 'last_step')
        if loss_mode == 'last_step':
            nll_0 = F.mse_loss(x_recon_0[:, :, -1], x[:, :, -1], reduction='mean').item()
        else:
            nll_0 = F.mse_loss(x_recon_0, x, reduction='mean').item()
    
    # Step 2: MAP optimization
    temp_style_encoder = copy.deepcopy(expert.masked_style_encoder)
    temp_style_attention = copy.deepcopy(expert.style_attention)
    temp_style_encoder.train()
    temp_style_attention.train()
    
    decoder = self.get_decoder(expert_idx)
    decoder_frozen = not any(p.requires_grad for p in decoder.parameters())
    
    if decoder_frozen:
        temp_decoder = copy.deepcopy(decoder)
        temp_decoder.train()
        for param in temp_decoder.parameters():
            param.requires_grad = True
    else:
        temp_decoder = decoder
    
    style_params = list(temp_style_encoder.parameters()) + list(temp_style_attention.parameters())
    if decoder_frozen:
        style_params += list(temp_decoder.parameters())
    style_optimizer = torch.optim.Adam(style_params, lr=self.args.lr)
    
    # MAP optimization loop
    for map_iter in range(map_epochs):
        style_optimizer.zero_grad()
        
        with torch.no_grad():
            causal_features = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
            causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
            mu_c, _ = self.causal_attention(causal_mu_stack)
            z_c = mu_c
        
        style_features = temp_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
        mu_s, _ = temp_style_attention(style_mu_stack)
        z_s = mu_s
        
        x_recon = temp_decoder(z_c, z_s)
        
        loss_mode = getattr(self.args, 'loss_mode', 'last_step')
        if loss_mode == 'last_step':
            recon_loss = F.mse_loss(x_recon[:, :, -1], x[:, :, -1])
        else:
            recon_loss = F.mse_loss(x_recon, x)
        
        # Prior loss using expert's statistics
        if expert.z_s_mean is not None and expert.z_s_std is not None:
            z_s_normalized = (z_s - expert.z_s_mean) / (expert.z_s_std + 1e-8)
            prior_loss = 0.5 * torch.mean(z_s_normalized ** 2) + torch.mean(torch.log(expert.z_s_std + 1e-8))
        else:
            prior_loss = 0.5 * torch.mean(z_s ** 2)
        
        loss = recon_loss + self.args.lambda_prior * prior_loss
        
        loss.backward()
        
        # Gradient clipping (prevents gradient explosion)
        if hasattr(self.args, 'grad_clip') and self.args.grad_clip > 0:
            # Collect parameters from the style_optimizer
            params_to_clip = []
            for param_group in style_optimizer.param_groups:
                params_to_clip.extend(param_group['params'])
            torch.nn.utils.clip_grad_norm_(params_to_clip, self.args.grad_clip)
        
        style_optimizer.step()
    
    # Step 3: Compute NLL_opt
    temp_style_encoder.eval()
    temp_style_attention.eval()
    if decoder_frozen:
        temp_decoder.eval()
    
    with torch.no_grad():
        causal_features = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
        mu_c, _ = self.causal_attention(causal_mu_stack)
        z_c = mu_c
        
        style_features = temp_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
        mu_s_opt, _ = temp_style_attention(style_mu_stack)
        z_s_opt = mu_s_opt
        
        x_recon_opt = temp_decoder(z_c, z_s_opt)
        
        loss_mode = getattr(self.args, 'loss_mode', 'last_step')
        if loss_mode == 'last_step':
            nll_opt = F.mse_loss(x_recon_opt[:, :, -1], x[:, :, -1], reduction='mean').item()
        else:
            nll_opt = F.mse_loss(x_recon_opt, x, reduction='mean').item()
    
    slr = nll_0 - nll_opt
    
    # Clean up
    del temp_style_encoder, temp_style_attention, style_optimizer
    torch.cuda.empty_cache()
    
    return slr, mu_s_opt.detach()


def route_to_expert(self, x):
    """
    Route sample to expert with MINIMUM SLR (best match)
    
    SLR = NLL_baseline - NLL_optimized
    - Low SLR: Sample already fits well (good match, little improvement needed)
    - High SLR: Sample doesn't fit (bad match, large improvement needed but still poor)
    
    Args:
        x: Input sample (1, input_dim, window_size)
        
    Returns:
        expert_idx: Index of selected expert
        slr_values: List of SLR values for all experts
    """
    slr_values = []
    
    for expert_idx in range(len(self.experts)):
        slr, _ = self.compute_slr(x, expert_idx, map_epochs=self.args.map_epochs_routing)
        slr_values.append(slr)
    
    # Use argmin: Low SLR = good match
    expert_idx = np.argmin(slr_values)
    return expert_idx, slr_values
