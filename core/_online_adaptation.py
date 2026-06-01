"""
Online Detection and Adaptation Module

Implements the unified online detect-and-adapt loop with strict prequential evaluation.
This is the core module that replaces the offline training/testing separation.
"""

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import copy


def online_detect_and_adapt_phase(self, stream_data, stream_labels=None):
    """
    Online detection and adaptation phase with strict prequential evaluation
    
    Prequential flow (test-then-train):
    1. Route: Select expert using SLR
    2. Score: Compute anomaly score
    3. Record: Log prediction (CANNOT be changed)
    4. Decide: Categorize sample (normal/drift/anomaly/quarantine)
    5. Update: Conditionally update based on category
    
    Args:
        stream_data: Stream data array (T, D) or (T, D, W)
        stream_labels: Optional labels (T,) for post-hoc evaluation only
    
    Returns:
        online_results: List of dictionaries with detailed per-timestep results
    """
    print("\n" + "="*80)
    print("ONLINE DETECTION & ADAPTATION PHASE")
    print("="*80)
    print(f"Stream length: {len(stream_data) - self.warmup_samples}")
    print(f"Starting from timestep: {self.warmup_samples}")
    print(f"Prequential evaluation: Route → Score → Record → Decide → Update")
    print("="*80 + "\n")
    
    # Initialize components if not already done
    if not hasattr(self, 'online_normalizer'):
        raise RuntimeError("Must run warm-up phase first to initialize normalizer")
    
    if not hasattr(self, 'buffer_system'):
        raise RuntimeError("Must run warm-up phase first to initialize buffer system")
    
    online_results = []
    start_idx = self.warmup_samples
    
    # ========== Add warmup samples to results ==========
    print("\n" + "="*80)
    print("COMPUTING SCORES FOR WARMUP SAMPLES")
    print("="*80)
    print(f"Processing warmup samples: 0 to {start_idx - 1}")
    
    # Get window_size and input_dim for reshaping
    window_size = getattr(self.args, 'window_size', 10)
    input_dim = self.args.input_dim
    
    # Process warmup samples
    warmup_scores = []  # Collect scores for fixed threshold computation
    
    for t in range(start_idx):
        x_t_raw = stream_data[t]
        y_t = stream_labels[t] if stream_labels is not None else None
        
        try:
            # Normalize
            if not isinstance(x_t_raw, torch.Tensor):
                x_t_norm_1d = self.online_normalizer.transform(x_t_raw)
            else:
                x_t_norm_1d = self.online_normalizer.transform(x_t_raw.cpu().numpy())
            
            # Reshape to 3D
            if isinstance(x_t_norm_1d, np.ndarray):
                if x_t_norm_1d.ndim == 1:
                    x_t_reshaped = x_t_norm_1d.reshape(window_size, input_dim)
                    x_t_reshaped = x_t_reshaped.T
                    x_t_norm = torch.tensor(x_t_reshaped, dtype=torch.float32, device=self.device).unsqueeze(0)
                else:
                    x_t_norm = torch.tensor(x_t_norm_1d, dtype=torch.float32, device=self.device)
            else:
                x_t_norm = x_t_norm_1d
                if x_t_norm.dim() == 1:
                    x_t_norm = x_t_norm.view(window_size, input_dim).T.unsqueeze(0).to(self.device)
                elif x_t_norm.dim() == 2 and x_t_norm.size(0) != 1:
                    x_t_norm = x_t_norm.unsqueeze(0).to(self.device)
            
            # Route to expert (use expert 0 for warmup samples)
            expert_idx = 0
            expert = self.experts[expert_idx]
            
            # Compute anomaly score (only reconstruction, no prediction during warmup)
            with torch.no_grad():
                # Get causal features
                causal_features = self.masked_causal_encoder(x_t_norm, num_masks=1, mask_dropout=0.0)
                causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
                mu_c, _ = self.causal_attention(causal_mu_stack)
                logvar_c = torch.stack([f['logvar'] for f in causal_features], dim=1).mean(dim=1)
                z_c = mu_c + torch.exp(0.5 * logvar_c) * torch.randn_like(logvar_c)
                
                # Get style features
                style_features = expert.masked_style_encoder(x_t_norm, num_masks=1, mask_dropout=0.0)
                style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
                mu_s, _ = expert.style_attention(style_mu_stack)
                logvar_s = torch.stack([f['logvar'] for f in style_features], dim=1).mean(dim=1)
                z_s = mu_s + torch.exp(0.5 * logvar_s) * torch.randn_like(logvar_s)
                
                # Reconstruct
                decoder = self.get_decoder(expert_idx)
                x_recon = decoder(z_c, z_s)
                
                # Compute reconstruction error
                loss_mode = getattr(self.args, 'loss_mode', 'last_step')
                if loss_mode == 'last_step':
                    re_score = F.mse_loss(x_recon[:, :, -1], x_t_norm[:, :, -1], reduction='mean').item()
                else:
                    re_score = F.mse_loss(x_recon, x_t_norm, reduction='mean').item()
            
            # Collect score for threshold computation
            warmup_scores.append(re_score)
            
            # Compute SLR (for consistency with online phase)
            slr, _ = self.compute_slr(x_t_norm, expert_idx, map_epochs=self.args.map_epochs_routing)
            
            # Record warmup sample result
            warmup_result = {
                'timestep': t,
                'expert_id': expert_idx,
                'expert_slr': slr,
                'all_slr': [slr],
                're_score': re_score,
                'pre_score': None,  # No prediction during warmup
                'final_score': re_score,  # Only reconstruction score
                'true_label': y_t,
                'sample_type': 'warmup',
                'is_updated': False,
                'is_drift': False,
                'new_expert_created': False,
                'threshold': self.global_threshold.get_threshold(),
                'routing_confidence': None
            }
            online_results.append(warmup_result)
            
        except Exception as e:
            print(f"  [WARN] Failed to process warmup sample {t}: {e}")
            continue
    
    print(f"✓ Processed {len(online_results)} warmup samples")
    
    # ========== Set Fixed Threshold (if using fixed threshold mode) ==========
    from utils.fixed_quantile_threshold import FixedQuantileThreshold
    if isinstance(self.global_threshold, FixedQuantileThreshold):
        # Compute and set fixed threshold from warmup scores
        self.global_threshold.set_threshold_from_scores(warmup_scores)
        
        # Update threshold in warmup results
        fixed_threshold = self.global_threshold.get_threshold()
        for result in online_results:
            result['threshold'] = fixed_threshold
    
    print("="*80 + "\n")
    
    # Progress bar
    pbar = tqdm(total=len(stream_data) - start_idx, desc="Online Phase")
    
    for t in range(start_idx, len(stream_data)):
        x_t_raw = stream_data[t]  # Original 1D: (p*window_size,)
        y_t = stream_labels[t] if stream_labels is not None else None
        
        # ========== Step 1: Normalize (using PAST statistics only) ==========
        # Normalize BEFORE reshaping (on 1D data)
        if not isinstance(x_t_raw, torch.Tensor):
            x_t_norm_1d = self.online_normalizer.transform(x_t_raw)  # (p*W,)
        else:
            x_t_norm_1d = self.online_normalizer.transform(x_t_raw.cpu().numpy())
        
        # Convert normalized 1D data to tensor and reshape to 3D
        if isinstance(x_t_norm_1d, np.ndarray):
            if x_t_norm_1d.ndim == 1:
                # Reshape: (p*W,) -> (W, p) -> (p, W) -> (1, p, W)
                x_t_reshaped = x_t_norm_1d.reshape(window_size, input_dim)
                x_t_reshaped = x_t_reshaped.T  # (W, p) -> (p, W)
                x_t_norm = torch.tensor(x_t_reshaped, dtype=torch.float32, device=self.device).unsqueeze(0)
            else:
                x_t_norm = torch.tensor(x_t_norm_1d, dtype=torch.float32, device=self.device)
        else:
            # Already a tensor
            x_t_norm = x_t_norm_1d
            if x_t_norm.dim() == 1:
                x_t_norm = x_t_norm.view(window_size, input_dim).T.unsqueeze(0).to(self.device)
            elif x_t_norm.dim() == 2 and x_t_norm.size(0) != 1:
                x_t_norm = x_t_norm.unsqueeze(0).to(self.device)
        
        # ========== Step 2: Route to Expert ==========
        expert_idx, slr_values = self.route_to_expert(x_t_norm)
        expert_slr = slr_values[expert_idx]
        expert = self.experts[expert_idx]
        
        # ========== Step 3: Score (compute anomaly score) ==========
        # 3a. Get history for PRE (if using causal predictor)
        history_ready = self.history_buffer.is_ready()
        
        if history_ready and self.causal_predictor is not None:
            history = self.history_buffer.get_history(as_tensor=True, device=self.device)
            # Normalize history
            history_list = []
            for i in range(history.size(0)):
                h_i = history[i].unsqueeze(0)
                h_i_norm = self.online_normalizer.transform(h_i)
                history_list.append(h_i_norm.squeeze(0))
            history_norm = torch.stack(history_list, dim=0).unsqueeze(0)  # (1, H, D, W)
        else:
            history_norm = None
        
        # 3b. Compute scores
        scores = self.compute_anomaly_scores(
            x_t_norm, 
            expert_idx, 
            history=history_norm
        )
        
        re_score = scores['re']
        pre_score = scores.get('pre', None)
        final_score = scores['final']
        
        # ========== Step 4: Record Prediction (IMMUTABLE) ==========
        # This is the prequential evaluation: prediction is locked before any update
        result = {
            'timestep': t,
            'expert_id': expert_idx,
            'expert_slr': expert_slr,
            'all_slr': slr_values,
            're_score': re_score,
            'pre_score': pre_score,
            'final_score': final_score,
            'true_label': y_t,
            # These fields will be filled after decision
            'sample_type': None,
            'is_updated': False,
            'is_drift': False,
            'new_expert_created': False,
            'threshold': None,
            'routing_confidence': None
        }
        
        # ========== Step 5: Decide (categorize sample) ==========
        # Get global anomaly threshold
        global_threshold = self.global_threshold.get_threshold()
        result['threshold'] = global_threshold
        
        # Get expert's SLR threshold for drift detection
        expert_slr_threshold = expert.stats.slr_threshold if expert.stats.slr_threshold else float('inf')
        slr_margin = getattr(self.args, 'slr_margin', 0.9)
        
        # Simple categorization based on SLR and score
        if expert_slr > expert_slr_threshold * (2.0 - slr_margin):
            # High SLR = poor fit = drift
            sample_type = 'drift'
        elif final_score > global_threshold:
            # High score = anomaly
            sample_type = 'anomaly'
        else:
            # Otherwise normal (but won't update frozen experts)
            sample_type = 'normal'
        
        result['sample_type'] = sample_type
        
        # ========== Step 6: Update (conditional, based on sample type) ==========
        if sample_type == 'normal':
            # 6a. Normal sample: Update statistics and possibly update the current expert
            
            # Update online normalizer (only on normal samples)
            if isinstance(x_t_raw, np.ndarray):
                self.online_normalizer.update(x_t_raw)
            else:
                self.online_normalizer.update(x_t_raw.cpu().numpy() if isinstance(x_t_raw, torch.Tensor) else x_t_raw)
            
            # Update global threshold with this normal score
            self.global_threshold.update(final_score)
            
            # Update expert statistics (for SLR threshold adaptation)
            with torch.no_grad():
                # Get z_s for statistics
                style_features = expert.masked_style_encoder(x_t_norm, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
                style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
                mu_s, _ = expert.style_attention(style_mu_stack)
                expert.stats.update_z_s(mu_s.squeeze())
            
            expert.stats.update_slr(expert_slr)
            expert.stats.update_score(final_score)
            
            # Add to expert's normal buffer (for expert similarity evaluation later)
            # Store all normal samples; high-confidence samples can be filtered by score at evaluation time
            # Retrieve predicted causal features if the causal predictor was used
            z_c_pred_to_save = None
            if self.causal_predictor is not None and history_ready:
                # Get predicted causal features (computed inside compute_anomaly_scores)
                with torch.no_grad():
                    try:
                        history = self.history_buffer.get_history(as_tensor=True, device=self.device)
                        history_list = []
                        for i in range(history.size(0)):
                            h_i = history[i].unsqueeze(0)
                            h_i_norm = self.online_normalizer.transform(h_i)
                            history_list.append(h_i_norm.squeeze(0))
                        history_norm = torch.stack(history_list, dim=0).unsqueeze(0)
                        
                        # Extract causal features from history
                        history_causal_list = []
                        for h_idx in range(history_norm.size(1)):
                            h_sample = history_norm[:, h_idx, :, :]
                            h_causal_features = self.masked_causal_encoder(
                                h_sample, 
                                num_masks=self.num_masks, 
                                mask_dropout=self.mask_dropout
                            )
                            h_causal_mu_stack = torch.stack([f['mu'] for f in h_causal_features], dim=1)
                            h_mu_c, _ = self.causal_attention(h_causal_mu_stack)
                            history_causal_list.append(h_mu_c)
                        
                        history_causal = torch.stack(history_causal_list, dim=1)
                        z_c_pred_to_save = self.causal_predictor(history_causal)
                    except:
                        z_c_pred_to_save = None
            
            expert.add_to_normal_buffer(
                sample=x_t_norm.cpu() if isinstance(x_t_norm, torch.Tensor) else x_t_norm,
                score=final_score,
                timestep=t,
                metadata={'expert_slr': expert_slr},
                z_c_pred=z_c_pred_to_save  # save predicted causal features
            )
            
            # Update the current expert if it's the latest (not frozen)
            # The latest expert is the one just created, older experts are frozen
            is_latest_expert = (expert_idx == len(self.experts) - 1)
            
            if is_latest_expert:
                # Only update the latest expert (unfrozen)
                try:
                    # Create a mini-batch with just this sample
                    # Ensure correct shape: (1, p, W)
                    if x_t_norm.dim() == 2:
                        batch_tensor = x_t_norm.unsqueeze(0)  # (p, W) -> (1, p, W)
                    else:
                        batch_tensor = x_t_norm  # Already (1, p, W)
                    
                    self._update_single_expert(expert_idx, batch_tensor)
                    expert.stats.increment_update()
                    result['is_updated'] = True
                except Exception as e:
                    print(f"  ⚠️  Update failed at t={t}: {e}")
        
        elif sample_type == 'drift':
            # 6b. Drift sample: Add to drift buffer
            # Also store the original raw sample so we can compute per-expert
            # fixed normalizer statistics when a new expert is created.
            raw_to_store = x_t_raw if isinstance(x_t_raw, np.ndarray) else (
                x_t_raw.cpu().numpy() if isinstance(x_t_raw, torch.Tensor) else x_t_raw
            )
            self.buffer_system.add_drift(
                sample=x_t_norm.cpu(),
                timestep=t,
                slr_value=expert_slr,
                metadata={'expert_id': expert_idx, 'score': final_score,
                          'raw_sample': raw_to_store}
            )
            result['is_drift'] = True
            
            # Check if ready to create new expert
            ready, continuity_ratio = self.buffer_system.drift_buffer.is_ready_for_expert_creation()
            
            if ready:
                print(f"\n🔔 Domain drift detected at t={t}!")
                print(f"   Drift buffer: {self.buffer_system.drift_buffer.get_size()} samples")
                print(f"   Continuity ratio: {continuity_ratio:.2f}")
                
                # Create new expert from drift buffer
                new_expert_id = self._create_new_expert_from_drift(t)
                result['new_expert_created'] = True
                result['new_expert_id'] = new_expert_id
                
                print(f"   ✅ Created Expert {new_expert_id}")
        
        elif sample_type == 'anomaly':
            # 6c. Anomaly sample: Do NOT update, just record
            pass
        
        # ========== Step 7: Update History Buffer ==========
        # Add raw sample to history (will be normalized when retrieved for prediction)
        if isinstance(x_t_raw, torch.Tensor):
            self.history_buffer.add(x_t_raw.cpu())
        else:
            self.history_buffer.add(x_t_raw)  # numpy array
        
        # ========== Step 8: Update Expert Usage Statistics ==========
        expert.stats.increment_usage()
        
        # ========== Step 9: Save Result ==========
        online_results.append(result)
        
        # Update progress bar
        pbar.update(1)
        
        # Periodic logging
        status_interval = getattr(self.args, 'status_print_interval', 100)
        if (t - start_idx + 1) % status_interval == 0:
            self._print_online_status(t, result, online_results)
    
    pbar.close()
    
    print("\n" + "="*80)
    print("ONLINE PHASE COMPLETED")
    print("="*80)
    self._print_online_summary(online_results)
    
    return online_results


def _update_single_expert(self, expert_idx, batch):
    """
    Update single expert with mini-batch
    
    Args:
        expert_idx: Expert index
        batch: Batch tensor (batch_size, D, W)
    """
    expert = self.experts[expert_idx]
    
    # Set training mode
    expert.train()
    self.masked_causal_encoder.eval()  # Causal encoder frozen after warm-up
    self.causal_attention.eval()
    if self.causal_predictor is not None:
        self.causal_predictor.eval()
    
    # Get optimizer (expert-specific)
    if not hasattr(expert, 'optimizer'):
        params = list(expert.masked_style_encoder.parameters()) + \
                 list(expert.style_attention.parameters())
        if not self.use_shared_decoder and expert.decoder is not None:
            params += list(expert.decoder.parameters())
        expert.optimizer = torch.optim.Adam(params, lr=self.args.lr)
    
    # Training step
    expert.optimizer.zero_grad()
    
    # Forward pass (same as training, but frozen causal components)
    loss_dict = self._compute_loss_single_expert(expert_idx, batch)
    total_loss = loss_dict['total']
    
    # Backward
    total_loss.backward()
    
    # Gradient clipping (prevents gradient explosion)
    if hasattr(self.args, 'grad_clip') and self.args.grad_clip > 0:
        # Collect parameters from the expert's optimizer
        params_to_clip = []
        for param_group in expert.optimizer.param_groups:
            params_to_clip.extend(param_group['params'])
        torch.nn.utils.clip_grad_norm_(params_to_clip, self.args.grad_clip)
    
    expert.optimizer.step()
    
    # Back to eval mode
    expert.eval()


def _compute_loss_single_expert(self, expert_idx, x):
    """
    Compute loss for single expert (for online update)
    
    Args:
        expert_idx: Expert index
        x: Input batch (batch_size, D, W)
    
    Returns:
        Dictionary of losses
    """
    expert = self.experts[expert_idx]
    
    # Encode with frozen causal encoder
    with torch.no_grad():
        causal_features = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
        causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
        mu_c, attn_c = self.causal_attention(causal_mu_stack)
        z_c = mu_c
    
    # Encode with trainable style encoder
    style_features = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
    style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
    mu_s, attn_s = expert.style_attention(style_mu_stack)
    z_s = mu_s
    
    # Decode
    decoder = self.get_decoder(expert_idx)
    x_recon = decoder(z_c, z_s)
    
    # Reconstruction loss
    loss_mode = getattr(self.args, 'loss_mode', 'last_step')
    if loss_mode == 'last_step':
        recon_loss = F.mse_loss(x_recon[:, :, -1], x[:, :, -1])
    else:
        recon_loss = F.mse_loss(x_recon, x)
    
    # Prior loss (using expert statistics)
    if expert.stats.z_s_mean is not None and expert.stats.z_s_std is not None:
        z_s_normalized = (z_s - expert.stats.z_s_mean.unsqueeze(0)) / (expert.stats.z_s_std.unsqueeze(0) + 1e-8)
        prior_loss = 0.5 * torch.mean(z_s_normalized ** 2)
    else:
        prior_loss = 0.5 * torch.mean(z_s ** 2)
    
    # Total loss (simplified for online update)
    total_loss = recon_loss + self.args.lambda_prior * prior_loss
    
    return {
        'recon': recon_loss.item(),
        'prior': prior_loss.item(),
        'total': total_loss
    }


def _create_new_expert_from_drift(self, timestep):
    """
    Create new expert from accumulated drift samples
    
    Args:
        timestep: Current timestep
    
    Returns:
        new_expert_id: ID of created expert
    """
    # Freeze all old experts and shared components
    for old_expert in self.experts:
        old_expert.freeze()
    
    for param in self.masked_causal_encoder.parameters():
        param.requires_grad = False
    for param in self.causal_attention.parameters():
        param.requires_grad = False
    if self.causal_predictor is not None:
        for param in self.causal_predictor.parameters():
            param.requires_grad = False
    if self.use_shared_decoder and self.shared_decoder is not None:
        for param in self.shared_decoder.parameters():
            param.requires_grad = False
    
    # Create new expert (copy from last expert)
    new_expert = self.create_new_expert(from_expert_idx=len(self.experts) - 1)
    new_expert_id = len(self.experts) - 1
    
    # Initialize expert statistics object
    from utils.expert_statistics import ExpertStatistics
    new_expert.stats = ExpertStatistics(
        latent_dim_s=self.args.latent_dim_s,
        device=self.device,
        slr_quantile=self.args.slr_quantile
    )
    
    # Get drift samples
    drift_samples = self.buffer_system.drift_buffer.get_samples()
    
    if len(drift_samples) < 10:
        print(f"  ⚠️  Warning: Only {len(drift_samples)} drift samples, using minimal initialization")
        return new_expert_id
    
    # Fine-tune new expert on drift samples
    drift_tensor = torch.cat([s.to(self.device) if isinstance(s, torch.Tensor) else torch.tensor(s, device=self.device) for s in drift_samples], dim=0)
    
    # Multiple epochs for new expert initialization
    for epoch in range(self.args.finetune_epochs):
        for i in range(0, len(drift_tensor), 16):
            batch = drift_tensor[i:i+16]
            if len(batch) < 4:
                continue
            self._update_single_expert(new_expert_id, batch)
    
    # Initialize new expert statistics
    # Note: compute_slr requires gradient, so we don't use torch.no_grad() here
    slr_values = []
    z_s_values = []
    
    for sample in drift_samples[:50]:  # Use subset for efficiency
        # Convert to tensor and move to device
        if isinstance(sample, torch.Tensor):
            sample = sample.detach().clone().to(self.device)  # Clone to avoid modifying original
        else:
            sample = torch.tensor(sample, dtype=torch.float32, device=self.device)
        
        # Ensure correct shape: (1, p, W)
        if sample.dim() == 2:
            sample = sample.unsqueeze(0)
        elif sample.dim() == 1:
            # If 1D, need to infer shape
            sample = sample.view(1, -1, self.args.window_size)
        
        # Ensure sample requires grad for SLR computation
        sample = sample.requires_grad_(True)
        
        slr, z_s_opt = self.compute_slr(sample, new_expert_id, map_epochs=5)
        slr_values.append(slr)
        # Detach z_s_opt before storing to avoid keeping computation graph
        z_s_values.append(z_s_opt.detach().squeeze())
    
    # Initialize expert statistics
    new_expert.stats.initialize_from_batch(
        z_s_batch=z_s_values,
        slr_batch=slr_values
    )
    new_expert.stats.set_created_at(timestep)
    
    # ── Build a new FIXED normalizer for this expert's domain ─────────────────
    # Use the most recent buffer_size * buffer_span_threshold raw samples from
    # the drift buffer.  The raw samples were stored in each item's metadata
    # when the drift sample was added.
    n_recent = max(1, int(self.args.buffer_size * self.args.buffer_span_threshold))
    buffer_items = list(self.buffer_system.drift_buffer.buffer)  # all buffered items
    recent_items = buffer_items[-n_recent:]                       # keep the latest N

    raw_list = []
    for item in recent_items:
        raw_s = item.get('metadata', {}).get('raw_sample', None)
        if raw_s is not None:
            if isinstance(raw_s, np.ndarray):
                raw_list.append(raw_s)
            elif isinstance(raw_s, torch.Tensor):
                raw_list.append(raw_s.cpu().numpy())

    if len(raw_list) > 0:
        try:
            from utils.online_normalizer import FixedStatsNormalizer
        except ImportError:
            from ..utils.online_normalizer import FixedStatsNormalizer

        raw_arr = np.stack(raw_list)          # (N, dim)
        new_normalizer = FixedStatsNormalizer(
            dim=raw_arr.shape[1],
            device=self.device,
            min_samples=getattr(self.args, 'normalizer_min_samples', 1)
        )
        new_normalizer.fit(raw_arr)
        self.online_normalizer = new_normalizer

        new_stats = new_normalizer.get_stats()
        print(f"   ✓ Expert {new_expert_id} normalizer fitted from {len(raw_list)} drift-buffer raw samples "
              f"(std range [{new_stats['std'].min():.4f}, {new_stats['std'].max():.4f}])")
    else:
        print(f"   ⚠️  No raw samples found in drift buffer metadata; "
              f"keeping current normalizer for Expert {new_expert_id}")
    # ──────────────────────────────────────────────────────────────────────────

    # Clear drift buffer
    self.buffer_system.drift_buffer.clear()
    
    # Log creation
    self.training_history['expert_created_at'].append(timestep)
    self.training_history['expert_slr_thresholds'].append(new_expert.stats.slr_threshold)
    
    print(f"   Expert {new_expert_id} SLR threshold ({self.args.slr_quantile*100:.0f}th percentile): {new_expert.stats.slr_threshold:.6f}")
    
    return new_expert_id


def _print_online_status(self, t, result, history):
    """Print online status"""
    status_interval = getattr(self.args, 'status_print_interval', 100)
    recent = history[-status_interval:] if len(history) >= status_interval else history
    
    # Count sample types
    type_counts = {}
    for r in recent:
        t = r['sample_type']
        type_counts[t] = type_counts.get(t, 0) + 1
    
    # Count updates
    update_count = sum(1 for r in recent if r['is_updated'])
    
    print(f"\n📊 Status at t={t}:")
    print(f"   Experts: {len(self.experts)}")
    print(f"   Recent {status_interval}: {type_counts}")
    print(f"   Update rate: {update_count}/{status_interval}")
    print(f"   Current: {result['sample_type']}, score={result['final_score']:.4f}, expert={result['expert_id']}")


def _print_online_summary(self, online_results):
    """Print online phase summary"""
    total = len(online_results)
    
    # Count by type
    type_counts = {}
    for r in online_results:
        t = r['sample_type']
        type_counts[t] = type_counts.get(t, 0) + 1
    
    # Count updates and drifts
    updates = sum(1 for r in online_results if r['is_updated'])
    drifts = sum(1 for r in online_results if r['is_drift'])
    new_experts = sum(1 for r in online_results if r['new_expert_created'])
    
    print(f"Total samples: {total}")
    print(f"Sample types: {type_counts}")
    print(f"Updates: {updates} ({updates/total*100:.1f}%)")
    print(f"Drift detections: {drifts} ({drifts/total*100:.1f}%)")
    print(f"New experts created: {new_experts}")
    print(f"Final expert count: {len(self.experts)}")
