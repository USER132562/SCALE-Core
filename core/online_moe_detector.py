"""
Online MoE Detector Module

Main detector class that orchestrates the online multi-expert anomaly detection framework.
Handles warm-up phase, online training with domain drift detection, and evaluation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from collections import deque
from tqdm import tqdm

from .masked_style_expert import MaskedStyleExpert
try:
    # Try relative import first (when used as package)
    from ..models.masked_causal_vae_tcn import MaskedTCNEncoder, AttentionOverMasks
    from ..utils.data_utils import create_data_loader
    # Import online components
    from ..utils.online_normalizer import OnlineNormalizer
    from ..utils.buffer_system import BufferSystem
    from ..utils.stream_history_buffer import StreamHistoryBuffer
    from ..utils.update_gate import UpdateGate, AdaptiveThreshold
    from ..utils.expert_statistics import ExpertStatistics
except ImportError:
    # Fallback to absolute import (when running main.py directly)
    from models.masked_causal_vae_tcn import MaskedTCNEncoder, AttentionOverMasks
    from utils.data_utils import create_data_loader
    # Import online components
    from utils.online_normalizer import OnlineNormalizer
    from utils.buffer_system import BufferSystem
    from utils.stream_history_buffer import StreamHistoryBuffer
    from utils.update_gate import UpdateGate, AdaptiveThreshold
    from utils.expert_statistics import ExpertStatistics


class OnlineMoEDetector:
    """
    Online Multi-Expert Anomaly Detector with Masked TCN
    
    This detector:
    1. Warm-up Phase: Trains first expert on initial normal data
    2. Online Phase: Detects domain drift and creates new experts adaptively
    3. Evaluation: Routes test samples to appropriate experts and computes anomaly scores
    
    Key Features:
    - Multi-mask anti-contamination mechanism
    - SLR-based domain drift detection
    - Hierarchical component freezing
    - Diversity contrastive loss between experts
    """
    
    def __init__(self, base_model, args):
        """
        Initialize Online MoE Detector
        
        Args:
            base_model: MaskedCausalVAE_TCN model (provides masked encoders and attention)
            args: Configuration arguments containing hyperparameters
        """
        self.args = args
        self.device = args.device
        
        # Save base_model reference (needed for decoder creation in load_model)
        self.base_model = base_model
        
        # Save model architecture parameters (needed for load_model)
        self.input_dim = args.input_dim
        self.window_size = getattr(args, 'window_size', 10)
        self.latent_dim_c = args.latent_dim_c
        self.latent_dim_s = args.latent_dim_s
        self.num_tcn_blocks = args.num_tcn_blocks
        self.tcn_hidden_dim = args.tcn_hidden_dim
        self.kernel_size = args.kernel_size
        self.dropout = args.dropout
        
        # Shared components (frozen after creating new expert)
        self.masked_causal_encoder = base_model.masked_causal_encoder
        self.causal_attention = base_model.causal_attention
        self.causal_predictor = base_model.causal_predictor if hasattr(base_model, 'causal_predictor') else None
        
        # Shared decoder (if use_shared_decoder is True)
        self.use_shared_decoder = getattr(args, 'use_shared_decoder', False)
        if self.use_shared_decoder:
            self.shared_decoder = base_model.decoder
            print(f"✓ Using shared decoder across all experts")
        else:
            self.shared_decoder = None
            print(f"✓ Using independent decoder for each expert")
        
        # Expert pool
        self.experts = []
        
        # Training state
        self.is_warmup = True
        self.samples_processed = 0
        self.warmup_samples = args.warmup_samples
        
        # Buffer for domain drift detection
        self.buffer = deque(maxlen=args.buffer_size)
        self.buffer_slr_values = deque(maxlen=args.buffer_size)
        self.buffer_time_indices = deque(maxlen=args.buffer_size)
        
        # Training history
        self.training_history = {
            'expert_created_at': [],
            'expert_slr_thresholds': [],
            'routed_to_expert': []
        }
        
        # Loss weights
        self.beta = args.beta
        self.lambda_hsic = args.lambda_hsic
        self.lambda_diversity = args.lambda_diversity
        self.lambda_pred = getattr(args, 'lambda_pred', 1.0)
        self.lambda_c_cons = getattr(args, 'lambda_c_cons', 1.0)
        self.lambda_s_cons = getattr(args, 'lambda_s_cons', 1.0)
        self.lambda_koopman = args.lambda_koopman if hasattr(args, 'lambda_koopman') else 1.0
        self.lambda_koopman_reg = args.lambda_koopman_reg if hasattr(args, 'lambda_koopman_reg') else 0.1
        
        # Mask parameters
        self.num_masks = getattr(args, 'num_masks', 5)
        self.mask_dropout = getattr(args, 'mask_dropout', 0.5)
        
        # Optimizer
        self.optimizer = None
        
        # ========== Online Components (initialized in warmup_phase_streaming) ==========
        self.online_normalizer = None
        self.buffer_system = None
        self.history_buffer = None
        self.update_gate = None
        self.adaptive_threshold = None
        
    def create_first_expert(self, base_model):
        """Create the first expert from base model"""
        masked_style_encoder = MaskedTCNEncoder(
            input_dim=self.args.input_dim,
            latent_dim=self.args.latent_dim_s,
            num_blocks=self.args.num_tcn_blocks,
            hidden_dim=self.args.tcn_hidden_dim,
            kernel_size=self.args.kernel_size,
            dropout=self.args.dropout
        ).to(self.device)
        
        style_attention = AttentionOverMasks(
            latent_dim=self.args.latent_dim_s,
            num_heads=getattr(self.args, 'attention_num_heads', 4),
            hidden_dim=getattr(self.args, 'attention_hidden_dim', 128),
            dropout=self.args.dropout
        ).to(self.device)
        
        # Copy weights from base model
        masked_style_encoder.load_state_dict(base_model.masked_style_encoder.state_dict())
        style_attention.load_state_dict(base_model.style_attention.state_dict())
        
        if self.use_shared_decoder:
            expert = MaskedStyleExpert(
                masked_style_encoder=masked_style_encoder,
                style_attention=style_attention,
                decoder=None,
                use_shared_decoder=True
            )
            print(f"\n✓ Created Expert 0 (First Expert) with masked TCN and shared decoder")
        else:
            decoder = copy.deepcopy(base_model.decoder)
            expert = MaskedStyleExpert(
                masked_style_encoder=masked_style_encoder,
                style_attention=style_attention,
                decoder=decoder,
                use_shared_decoder=False
            )
            print(f"\n✓ Created Expert 0 (First Expert) with masked TCN and individual decoder")
        
        self.experts.append(expert)
        return expert
    
    def get_decoder(self, expert_idx=None):
        """Get the decoder for a given expert"""
        if self.use_shared_decoder:
            return self.shared_decoder
        else:
            if expert_idx is None:
                raise ValueError("expert_idx must be specified when not using shared decoder")
            return self.experts[expert_idx].decoder
    
    def compute_anomaly_scores(self, x, expert_idx, history=None):
        """
        Compute anomaly scores using PRE (Predictor Reconstruction Error) as primary metric
        
        Args:
            x: Input tensor (1, p, W) or (batch, p, W)
            expert_idx: Index of the expert to use
            history: Optional history tensor for PRE computation (1, H, D) or None
            
        Returns:
            dict with keys: 're', 'pre' (optional), 'final'
            - 'final' uses PRE if available, otherwise falls back to RE
        """
        expert = self.experts[expert_idx]
        
        with torch.no_grad():
            # Get causal features
            causal_features = self.masked_causal_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
            causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
            mu_c, _ = self.causal_attention(causal_mu_stack)
            
            # Get style features
            style_features = expert.masked_style_encoder(x, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
            style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
            mu_s, _ = expert.style_attention(style_mu_stack)
            
            decoder = self.get_decoder(expert_idx)
            loss_mode = getattr(self.args, 'loss_mode', 'last_step')
            
            # Compute predictor reconstruction error (PRE) - PRIMARY METRIC
            pre_score = None
            if self.causal_predictor is not None and history is not None:
                # history can be:
                #   (1, H, p, W)  - 4D reshaped raw input
                #   (1, H, p*W)   - 3D flattened raw input (from history buffer)
                #   (1, H, D)     - 3D causal features (already extracted)
                history_features = []
                if history.dim() == 4:
                    # (1, H, p, W): extract causal features from each frame
                    H = history.size(1)
                    for h_idx in range(H):
                        h_t = history[:, h_idx, :, :]  # (1, p, W)
                        h_causal = self.masked_causal_encoder(h_t, num_masks=1, mask_dropout=0.0)
                        h_mu_stack = torch.stack([f['mu'] for f in h_causal], dim=1)
                        h_mu_c, _ = self.causal_attention(h_mu_stack)
                        history_features.append(h_mu_c.squeeze(0))  # (latent_dim_c,)
                elif history.dim() == 3:
                    # Check if this is flattened raw input (p*W) or causal features (latent_dim_c)
                    flat_dim = history.size(2)
                    p = x.size(1)   # num_features
                    W = x.size(2)   # window_size
                    H = history.size(1)
                    if flat_dim == p * W:
                        # (1, H, p*W): reshape each frame to (1, p, W) then extract causal features
                        history_4d = history.view(history.size(0), H, W, p).transpose(-2, -1)  # (1, H, p, W)
                        for h_idx in range(H):
                            h_t = history_4d[:, h_idx, :, :]  # (1, p, W)
                            h_causal = self.masked_causal_encoder(h_t, num_masks=1, mask_dropout=0.0)
                            h_mu_stack = torch.stack([f['mu'] for f in h_causal], dim=1)
                            h_mu_c, _ = self.causal_attention(h_mu_stack)
                            history_features.append(h_mu_c.squeeze(0))  # (latent_dim_c,)
                    else:
                        # (1, H, latent_dim_c): already causal features
                        for h_idx in range(H):
                            history_features.append(history[0, h_idx, :])  # (latent_dim_c,)

                if history_features:
                    # history_tensor: (1, H, latent_dim_c)
                    history_tensor = torch.stack(history_features, dim=0).unsqueeze(0)
                    # KoopmanPredictor.forward handles (batch, H, D) -> takes last step
                    z_c_pred = self.causal_predictor(history_tensor)
                    
                    # Reconstruct using predicted causal feature
                    x_recon_pred = decoder(z_c_pred, mu_s)
                    
                    if loss_mode == 'last_step':
                        pre_score = F.mse_loss(x_recon_pred[:, :, -1], x[:, :, -1], reduction='mean').item()
                    else:
                        pre_score = F.mse_loss(x_recon_pred, x, reduction='mean').item()
            
            # Compute RE (only as fallback when PRE is not available)
            re_score = None
            if pre_score is None:
                # Only compute RE if PRE is not available
                x_recon = decoder(mu_c, mu_s)
                if loss_mode == 'last_step':
                    re_score = F.mse_loss(x_recon[:, :, -1], x[:, :, -1], reduction='mean').item()
                else:
                    re_score = F.mse_loss(x_recon, x, reduction='mean').item()
            
            # Use PRE as primary score, RE as fallback
            if pre_score is not None:
                final_score = pre_score  # PRE is the primary anomaly score
            else:
                final_score = re_score  # Fallback to RE if PRE unavailable
            
            return {
                're': re_score,
                'pre': pre_score,
                'final': final_score
            }
    
    def create_new_expert(self, from_expert_idx=-1):
        """Create a new expert by copying from an existing expert"""
        source_expert = self.experts[from_expert_idx]
        
        # Deep copy the source expert's components
        new_masked_style_encoder = copy.deepcopy(source_expert.masked_style_encoder)
        new_style_attention = copy.deepcopy(source_expert.style_attention)
        
        if self.use_shared_decoder:
            new_expert = MaskedStyleExpert(
                masked_style_encoder=new_masked_style_encoder,
                style_attention=new_style_attention,
                decoder=None,
                use_shared_decoder=True
            )
            print(f"\n✓ Created Expert {len(self.experts)} (copied from Expert {from_expert_idx}) with masked TCN and shared decoder")
        else:
            new_decoder = copy.deepcopy(source_expert.decoder)
            new_expert = MaskedStyleExpert(
                masked_style_encoder=new_masked_style_encoder,
                style_attention=new_style_attention,
                decoder=new_decoder,
                use_shared_decoder=False
            )
            print(f"\n✓ Created Expert {len(self.experts)} (copied from Expert {from_expert_idx}) with masked TCN and individual decoder")
        
        new_expert.unfreeze()  # New expert should be trainable
        
        self.experts.append(new_expert)
        expert_id = len(self.experts) - 1
        
        print(f"  Total experts: {len(self.experts)}")
        
        return new_expert
    
    # Import other methods from separate files
    from ._slr_computation import compute_slr, route_to_expert
    from ._loss_computation import compute_diversity_loss, compute_hsic
    from ._training import train_step_warmup, warmup_phase, collect_expert_statistics
    
    def evaluate(self, test_loader, anomaly_labels):
        """
        Evaluate on test data using PRE and reconstruction error with Masked TCN
        """
        print("\n" + "="*80)
        print("EVALUATION PHASE (with Multi-Mask Anti-Contamination)")
        print("="*80)
        
        self.masked_causal_encoder.eval()
        self.causal_attention.eval()
        for expert in self.experts:
            expert.eval()
        
        pre_scores = []
        recon_scores = []
        routed_experts = []
        all_slr_values = []
        all_mu_c = []
        all_mu_s = []
        history_buffer = []
        
        for batch_data in tqdm(test_loader, desc="Evaluating"):
            if isinstance(batch_data, (list, tuple)):
                batch_data = batch_data[0]
            batch_data = batch_data.to(self.device)
            
            for i in range(batch_data.size(0)):
                x_i = batch_data[i:i+1]
                
                # Route to expert
                expert_idx, slr_values = self.route_to_expert(x_i)
                routed_experts.append(expert_idx)
                all_slr_values.append(slr_values)
                
                expert = self.experts[expert_idx]
                
                # Compute reconstruction error
                with torch.no_grad():
                    causal_features = self.masked_causal_encoder(x_i, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
                    causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
                    mu_c, _ = self.causal_attention(causal_mu_stack)
                    
                    style_features = expert.masked_style_encoder(x_i, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
                    style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
                    mu_s, _ = expert.style_attention(style_mu_stack)
                    
                    decoder = self.get_decoder(expert_idx)
                    x_recon = decoder(mu_c, mu_s)
                    
                    all_mu_c.append(mu_c.detach().cpu().numpy())
                    all_mu_s.append(mu_s.detach().cpu().numpy())
                    
                    loss_mode = getattr(self.args, 'loss_mode', 'last_step')
                    if loss_mode == 'last_step':
                        recon_error = F.mse_loss(x_recon[:, :, -1], x_i[:, :, -1], reduction='mean').item()
                    else:
                        recon_error = F.mse_loss(x_recon, x_i, reduction='mean').item()
                    
                    recon_scores.append(recon_error)
                
                # Compute PRE if predictor available
                if self.causal_predictor is not None and len(history_buffer) >= self.args.history_length:
                    with torch.no_grad():
                        history_tensor = torch.stack(history_buffer[-self.args.history_length:], dim=1)
                        z_c_pred = self.causal_predictor(history_tensor)
                        
                        decoder = self.get_decoder(expert_idx)
                        x_recon_pred = decoder(z_c_pred, mu_s)
                        
                        loss_mode = getattr(self.args, 'loss_mode', 'last_step')
                        if loss_mode == 'last_step':
                            pre = F.mse_loss(x_recon_pred[:, :, -1], x_i[:, :, -1], reduction='mean').item()
                        else:
                            pre = F.mse_loss(x_recon_pred, x_i, reduction='mean').item()
                        
                        pre_scores.append(pre)
                else:
                    pre_scores.append(np.nan)
                
                # Update history
                if self.causal_predictor is not None:
                    with torch.no_grad():
                        causal_features_current = self.masked_causal_encoder(x_i, num_masks=self.num_masks, mask_dropout=self.mask_dropout)
                        causal_mu_stack_current = torch.stack([f['mu'] for f in causal_features_current], dim=1)
                        mu_c_current, _ = self.causal_attention(causal_mu_stack_current)
                        history_buffer.append(mu_c_current)
                        if len(history_buffer) > self.args.history_length:
                            history_buffer.pop(0)
        
        # Convert to arrays
        all_mu_c = np.concatenate(all_mu_c, axis=0)
        all_mu_s = np.concatenate(all_mu_s, axis=0)
        all_slr_values = np.array(all_slr_values)
        recon_scores_array = np.array(recon_scores)
        pre_scores_array = np.array(pre_scores)
        
        # Compute metrics
        try:
            from utils.metrics import compute_all_metrics
        except ImportError:
            from ..utils.metrics import compute_all_metrics
        
        print("\n  Computing Reconstruction Error metrics...")
        recon_metrics = compute_all_metrics(
            anomaly_labels, 
            recon_scores_array,
            window_size=self.args.window_size,
            verbose=True
        )
        
        # Compute PRE metrics
        valid_pre_mask = ~np.isnan(pre_scores_array)
        if np.sum(valid_pre_mask) > 0:
            print("\n  Computing PRE metrics...")
            pre_labels = anomaly_labels[valid_pre_mask]
            pre_scores_valid = pre_scores_array[valid_pre_mask]
            pre_metrics = compute_all_metrics(
                pre_labels,
                pre_scores_valid,
                window_size=self.args.window_size,
                verbose=True
            )
        else:
            pre_metrics = {k: np.nan for k in recon_metrics.keys()}
        
        results = {
            'recon_scores': recon_scores_array,
            'pre_scores': pre_scores_array,
            'routed_experts': np.array(routed_experts),
            'slr_values': all_slr_values,
            'causal_features': all_mu_c,
            'style_features': all_mu_s,
            'anomaly_labels': anomaly_labels,
            'recon_metrics': recon_metrics,
            'pre_metrics': pre_metrics
        }
        
        return results
    
    def save_model(self, save_path):
        """Save model and training history"""
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        save_dict = {
            'masked_causal_encoder': self.masked_causal_encoder.state_dict(),
            'causal_attention': self.causal_attention.state_dict(),
            'causal_predictor': self.causal_predictor.state_dict() if self.causal_predictor is not None else None,
            'shared_decoder': self.shared_decoder.state_dict() if self.use_shared_decoder else None,
            'use_shared_decoder': self.use_shared_decoder,
            'num_experts': len(self.experts),
            'experts': [],
            'training_history': self.training_history,
            'args': vars(self.args)
        }
        
        for expert in self.experts:
            # Convert normal_buffer to a serializable format
            normal_buffer_list = []
            if hasattr(expert, 'normal_buffer'):
                for item in expert.normal_buffer:
                    buffer_item = {
                        'sample': item['sample'].cpu() if isinstance(item['sample'], torch.Tensor) else item['sample'],
                        'score': item['score'],
                        'timestep': item['timestep'],
                        'metadata': item.get('metadata', {}),
                        'z_c_pred': item['z_c_pred'].cpu() if item.get('z_c_pred') is not None and isinstance(item['z_c_pred'], torch.Tensor) else item.get('z_c_pred')
                    }
                    normal_buffer_list.append(buffer_item)
            
            expert_dict = {
                'masked_style_encoder': expert.masked_style_encoder.state_dict(),
                'style_attention': expert.style_attention.state_dict(),
                'decoder': expert.decoder.state_dict() if not self.use_shared_decoder else None,
                'z_s_mean': expert.z_s_mean.cpu() if expert.z_s_mean is not None else None,
                'z_s_std': expert.z_s_std.cpu() if expert.z_s_std is not None else None,
                'slr_threshold': expert.slr_threshold,
                'normal_buffer': normal_buffer_list  # save normal buffer
            }
            save_dict['experts'].append(expert_dict)
        
        torch.save(save_dict, save_path)
        print(f"\n✓ Model saved to: {save_path}")
        print(f"  Number of experts: {len(self.experts)}")
        for i, expert in enumerate(self.experts):
            buffer_size = len(expert.normal_buffer) if hasattr(expert, 'normal_buffer') else 0
            print(f"  Expert {i} normal_buffer: {buffer_size} samples")
    
    def load_model(self, load_path):
        """Load model from checkpoint"""
        # PyTorch 2.6+ requires weights_only=False to load models containing numpy objects
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
        
        # 1. Load shared components
        self.masked_causal_encoder.load_state_dict(checkpoint['masked_causal_encoder'])
        self.causal_attention.load_state_dict(checkpoint['causal_attention'])
        
        if checkpoint['causal_predictor'] is not None and self.causal_predictor is not None:
            self.causal_predictor.load_state_dict(checkpoint['causal_predictor'])
        
        if checkpoint['shared_decoder'] is not None and self.use_shared_decoder:
            self.shared_decoder.load_state_dict(checkpoint['shared_decoder'])
        
        # 2. Load experts (using classes already imported at the top)
        self.experts = []
        for expert_dict in checkpoint['experts']:
            # Create masked style encoder
            masked_style_encoder = MaskedTCNEncoder(
                input_dim=self.input_dim,
                latent_dim=self.latent_dim_s,
                num_blocks=self.num_tcn_blocks,
                hidden_dim=self.tcn_hidden_dim,
                kernel_size=self.kernel_size,
                dropout=self.dropout
            ).to(self.device)
            masked_style_encoder.load_state_dict(expert_dict['masked_style_encoder'])
            
            # Create style attention
            style_attention = AttentionOverMasks(
                latent_dim=self.latent_dim_s,
                num_heads=getattr(self.args, 'attention_num_heads', 4),
                hidden_dim=getattr(self.args, 'attention_hidden_dim', 128),
                dropout=self.dropout
            ).to(self.device)
            style_attention.load_state_dict(expert_dict['style_attention'])
            
            # Create decoder (if needed)
            decoder = None
            if not self.use_shared_decoder and expert_dict['decoder'] is not None:
                # Use base_model._build_decoder to ensure the correct decoder type
                decoder = self.base_model._build_decoder(
                    latent_dim_total=self.latent_dim_c + self.latent_dim_s,
                    hidden_dim=self.tcn_hidden_dim,
                    num_blocks=self.num_tcn_blocks,
                    output_dim=self.input_dim
                ).to(self.device)
                decoder.load_state_dict(expert_dict['decoder'])
            
            # Create expert
            expert = MaskedStyleExpert(
                masked_style_encoder=masked_style_encoder,
                style_attention=style_attention,
                decoder=decoder,
                use_shared_decoder=self.use_shared_decoder,
                normal_buffer_size=getattr(self.args, 'normal_buffer_size', 500)
            ).to(self.device)
            
            # Load expert statistics
            if expert_dict['z_s_mean'] is not None:
                expert.z_s_mean = expert_dict['z_s_mean'].to(self.device)
            if expert_dict['z_s_std'] is not None:
                expert.z_s_std = expert_dict['z_s_std'].to(self.device)
            expert.slr_threshold = expert_dict['slr_threshold']
            
            # Restore normal_buffer (if present)
            if 'normal_buffer' in expert_dict and expert_dict['normal_buffer'] is not None:
                for buffer_item in expert_dict['normal_buffer']:
                    # Keep tensor on CPU to save GPU memory
                    sample = buffer_item['sample']
                    if isinstance(sample, torch.Tensor):
                        sample = sample.cpu()
                    
                    z_c_pred = buffer_item.get('z_c_pred')
                    if z_c_pred is not None and isinstance(z_c_pred, torch.Tensor):
                        z_c_pred = z_c_pred.cpu()
                    
                    item = {
                        'sample': sample,
                        'score': buffer_item['score'],
                        'timestep': buffer_item['timestep'],
                        'metadata': buffer_item.get('metadata', {}),
                        'z_c_pred': z_c_pred
                    }
                    expert.normal_buffer.append(item)
            
            self.experts.append(expert)
        
        # 3. Load training history
        if 'training_history' in checkpoint:
            self.training_history = checkpoint['training_history']
        
        print(f"✓ Model loaded successfully: {load_path}")
        print(f"  Number of experts loaded: {len(self.experts)}")
        for i, expert in enumerate(self.experts):
            buffer_size = len(expert.normal_buffer) if hasattr(expert, 'normal_buffer') else 0
            print(f"  Expert {i} normal_buffer: {buffer_size} samples")
        
        return checkpoint
    
    def save_training_features(self, save_path):
        """Save training features and domain labels for visualization"""
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        save_dict = {
            'training_history': self.training_history
        }
        
        # Save warmup and training features if available
        if hasattr(self, 'warmup_domain_labels'):
            save_dict['warmup_domain_labels'] = self.warmup_domain_labels
        if hasattr(self, 'warmup_causal_features'):
            save_dict['warmup_causal_features'] = self.warmup_causal_features
        if hasattr(self, 'warmup_style_features'):
            save_dict['warmup_style_features'] = self.warmup_style_features
        if hasattr(self, 'warmup_slr_values'):
            save_dict['warmup_slr_values'] = self.warmup_slr_values
        if hasattr(self, 'train_domain_labels'):
            save_dict['train_domain_labels'] = self.train_domain_labels
        if hasattr(self, 'train_causal_features'):
            save_dict['train_causal_features'] = self.train_causal_features
        if hasattr(self, 'train_style_features'):
            save_dict['train_style_features'] = self.train_style_features
        if hasattr(self, 'train_slr_values'):
            save_dict['train_slr_values'] = self.train_slr_values
        
        np.savez(save_path, **save_dict)
        print(f"\n✓ Training features saved to: {save_path}")
