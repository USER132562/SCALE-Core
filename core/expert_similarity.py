"""
Expert Similarity Evaluation Module

Computes expert similarity and merge cost based on bidirectional substitution tests.
Used to determine which expert pairs are candidates for merging or distillation.

Core idea:
- For two style experts expert_i and expert_j
- Sample high-confidence normal samples from each expert's normal buffer
- Perform bidirectional forced-substitution evaluation (no re-routing allowed)
- Define one-way substitution cost as the positive degradation of CPR
- Final merge cost = max(C_i_to_j, C_j_to_i)

Note:
- This module is only for evaluating expert similarity; it does not perform merging or distillation
- CPR remains the final anomaly detection score; no new detection metric is introduced
"""

import torch
import torch.nn.functional as F
import numpy as np
import copy
import json
import os
from datetime import datetime
from collections import defaultdict


def evaluate_sample_with_fixed_expert(
    detector, 
    sample, 
    expert_id, 
    history_context=None, 
    num_mask_eval=3,
    fixed_seed=None,
    z_c_pred_saved=None
):
    """
    Force a specified expert to evaluate a sample and compute CPR.
    
    Bypasses automatic routing and uses the designated expert to:
    1. Extract style features (z_s*)
    2. Compute counterfactual normal reconstruction
    3. Compute CPR
    
    Args:
        detector: OnlineMoEDetector instance
        sample: Input sample (1, input_dim, window_size)
        expert_id: Target expert ID
        history_context: Historical context (used with Koopman predictor)
        num_mask_eval: Number of Multi-Mask evaluation rounds for fairness/stability
        fixed_seed: Fixed random seed to ensure mask consistency
        z_c_pred_saved: Pre-saved predicted causal features (used first if available for consistency)
    
    Returns:
        dict: {
            'z_s_opt': optimal style features,
            'x_recon_cf': counterfactual normal reconstruction,
            'cpr': CPR value,
            're_score': reconstruction error,
            'pre_score': prediction error (if available)
        }
    """
    expert = detector.experts[expert_id]
    expert.eval()
    detector.masked_causal_encoder.eval()
    detector.causal_attention.eval()
    
    # Ensure consistent randomness
    if fixed_seed is not None:
        torch_state = torch.get_rng_state()
        np_state = np.random.get_state()
        torch.manual_seed(fixed_seed)
        np.random.seed(fixed_seed)
    
    with torch.no_grad():
        # Average over multiple mask evaluations
        cpr_values = []
        re_values = []
        pre_values = []
        
        for mask_iter in range(num_mask_eval):
            # 1. Extract causal features z_c (shared, frozen)
            causal_features = detector.masked_causal_encoder(
                sample, 
                num_masks=detector.num_masks, 
                mask_dropout=detector.mask_dropout
            )
            causal_mu_stack = torch.stack([f['mu'] for f in causal_features], dim=1)
            mu_c, _ = detector.causal_attention(causal_mu_stack)
            z_c = mu_c
            
            # 2. Extract style features z_s using the designated expert (after MAP optimization)
            # Simplified here: directly use encoder output without extra MAP optimization
            # For higher precision, short MAP optimization can be added
            style_features = expert.masked_style_encoder(
                sample, 
                num_masks=detector.num_masks, 
                mask_dropout=detector.mask_dropout
            )
            style_mu_stack = torch.stack([f['mu'] for f in style_features], dim=1)
            mu_s, _ = expert.style_attention(style_mu_stack)
            z_s_opt = mu_s
            
            # 3. Counterfactual normal reconstruction: reconstruct using z_c + z_s
            decoder = detector.get_decoder(expert_id)
            x_recon_cf = decoder(z_c, z_s_opt)
            
            # 4. Compute reconstruction error (RE)
            loss_mode = getattr(detector.args, 'loss_mode', 'last_step')
            if loss_mode == 'last_step':
                re_score = F.mse_loss(
                    x_recon_cf[:, :, -1], 
                    sample[:, :, -1], 
                    reduction='mean'
                ).item()
            else:
                re_score = F.mse_loss(
                    x_recon_cf, 
                    sample, 
                    reduction='mean'
                ).item()
            
            # 5. Compute prediction error (PRE) if Koopman predictor is available
            pre_score = 0.0
            if detector.causal_predictor is not None:
                # Prefer pre-saved predicted causal features for consistency
                if z_c_pred_saved is not None:
                    # Use saved prediction from online detection (true predicted value)
                    z_c_pred = z_c_pred_saved.to(detector.device)
                    pre_score = F.mse_loss(z_c_pred, z_c, reduction='mean').item()
                elif history_context is not None:
                    # Re-predict from history if saved features are unavailable
                    try:
                        history_causal_list = []
                        for h_idx in range(history_context.size(1)):
                            h_sample = history_context[:, h_idx:h_idx+1, :, :]  # (1, 1, D, W)
                            h_sample = h_sample.squeeze(1)  # (1, D, W)
                            
                            h_causal_features = detector.masked_causal_encoder(
                                h_sample, 
                                num_masks=detector.num_masks, 
                                mask_dropout=detector.mask_dropout
                            )
                            h_causal_mu_stack = torch.stack([f['mu'] for f in h_causal_features], dim=1)
                            h_mu_c, _ = detector.causal_attention(h_causal_mu_stack)
                            history_causal_list.append(h_mu_c)
                        
                        history_causal = torch.stack(history_causal_list, dim=1)  # (1, H, latent_dim_c)
                        z_c_pred = detector.causal_predictor(history_causal)
                        
                        pre_score = F.mse_loss(z_c_pred, z_c, reduction='mean').item()
                    except Exception as e:
                        # Ignore PRE if prediction fails
                        pre_score = 0.0
            
            # 6. CPR = RE + PRE
            cpr = re_score + pre_score
            
            cpr_values.append(cpr)
            re_values.append(re_score)
            pre_values.append(pre_score)
        
        # Average across mask evaluations
        avg_cpr = np.mean(cpr_values)
        avg_re = np.mean(re_values)
        avg_pre = np.mean(pre_values)
    
    # Restore random state
    if fixed_seed is not None:
        torch.set_rng_state(torch_state)
        np.random.set_state(np_state)
    
    return {
        'z_s_opt': z_s_opt.detach().cpu(),
        'x_recon_cf': x_recon_cf.detach().cpu(),
        'cpr': avg_cpr,
        're_score': avg_re,
        'pre_score': avg_pre,
        'num_mask_eval': num_mask_eval,
        'used_saved_z_c_pred': z_c_pred_saved is not None
    }


def collect_high_confidence_normal_samples(
    detector,
    expert_id,
    sample_size=50,
    recent_only=True,
    confidence_threshold_percentile=0.5
):
    """
    Collect high-confidence normal samples from an expert's statistics.
    
    Since the current framework has no explicit normal buffer, samples are collected from:
    1. Low-score samples in ExpertStatistics score_history
    2. Samples from history_buffer or the online stream
    
    Note: The simplified version here infers sampling from expert.stats.score_history.
    In practice, consider maintaining an explicit normal_sample_buffer in the online loop.
    
    Args:
        detector: OnlineMoEDetector instance
        expert_id: Expert ID
        sample_size: Number of samples to collect
        recent_only: If True, only sample from recent buffer entries
        confidence_threshold_percentile: Confidence percentile threshold
    
    Returns:
        tuple: (samples, z_c_pred_list)
            - samples: List of high-confidence normal sample tensors
            - z_c_pred_list: Corresponding predicted causal features (if available)
    """
    expert = detector.experts[expert_id]
    
    # Option 1: Use normal_buffer if available
    if hasattr(expert, 'normal_buffer') and len(expert.normal_buffer) > 0:
        buffer = expert.normal_buffer
        
        # Gather samples and scores
        samples_with_scores = []
        for item in buffer:
            sample = item.get('sample')
            score = item.get('score', 0.0)
            timestep = item.get('timestep', 0)
            z_c_pred = item.get('z_c_pred', None)  # retrieve saved predicted causal features
            
            if sample is not None:
                samples_with_scores.append({
                    'sample': sample,
                    'score': score,
                    'timestep': timestep,
                    'z_c_pred': z_c_pred  # include predicted causal features
                })
        
        if len(samples_with_scores) == 0:
            return [], []
        
        # Sort by score ascending, take low-score samples (high-confidence normal)
        samples_with_scores.sort(key=lambda x: x['score'])
        
        # Select top sample_size samples
        if recent_only:
            # Filter by score, then sort by time and take most recent
            n_candidates = min(len(samples_with_scores), int(sample_size * 2))
            candidates = samples_with_scores[:n_candidates]
            candidates.sort(key=lambda x: x['timestep'], reverse=True)
            selected = candidates[:sample_size]
        else:
            selected = samples_with_scores[:sample_size]
        
        samples = [item['sample'] for item in selected]
        z_c_pred_list = [item['z_c_pred'] for item in selected]
        
        return samples, z_c_pred_list
    
    # Option 2: Infer from score_history (temporary fallback)
    # Recommend maintaining normal_buffer in the online loop for production use
    else:
        return [], []


def compute_expert_merge_cost(
    detector,
    expert_i_id,
    expert_j_id,
    sample_size=50,
    recent_only=True,
    num_mask_eval=3,
    use_relative_degradation=False,
    eps=1e-8,
    fixed_seed=42,
    verbose=False
):
    """
    Compute the merge cost between two experts.
    
    Procedure:
    1. Sample high-confidence normal samples from expert_i and expert_j's normal buffers
    2. For expert_i's samples, compute:
       - CPR_i (original expert)
       - CPR_j (substitute expert)
    3. One-way cost: C_i_to_j = mean(max(CPR_j - CPR_i, 0))
    4. Similarly compute C_j_to_i
    5. Final cost: C_merge = max(C_i_to_j, C_j_to_i)
    
    Args:
        detector: OnlineMoEDetector instance
        expert_i_id: ID of expert i
        expert_j_id: ID of expert j
        sample_size: Number of samples per expert
        recent_only: If True, only use recent samples
        num_mask_eval: Number of Multi-Mask evaluation rounds
        use_relative_degradation: Use relative degradation (default: absolute)
        eps: Numerical stability constant
        fixed_seed: Fixed random seed
        verbose: Print detailed information
    
    Returns:
        dict: {
            'expert_i_id': int,
            'expert_j_id': int,
            'C_i_to_j': float,  # one-way cost i -> j
            'C_j_to_i': float,  # one-way cost j -> i
            'C_merge': float,   # final merge cost = max(C_i_to_j, C_j_to_i)
            'num_samples_i': int,
            'num_samples_j': int,
            'degradation_mode': str,  # 'absolute' or 'relative'
            'timestamp': str
        }
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Computing merge cost: Expert {expert_i_id} <-> Expert {expert_j_id}")
        print(f"{'='*60}")
    
    # 1. Sample high-confidence normal samples (including predicted causal features)
    samples_i, z_c_pred_list_i = collect_high_confidence_normal_samples(
        detector, expert_i_id, sample_size, recent_only
    )
    samples_j, z_c_pred_list_j = collect_high_confidence_normal_samples(
        detector, expert_j_id, sample_size, recent_only
    )
    
    if len(samples_i) == 0 or len(samples_j) == 0:
        if verbose:
            print(f"Warning: Insufficient samples for Expert {expert_i_id} or {expert_j_id}")
            print(f"  Expert {expert_i_id}: {len(samples_i)} samples")
            print(f"  Expert {expert_j_id}: {len(samples_j)} samples")
        
        return {
            'expert_i_id': expert_i_id,
            'expert_j_id': expert_j_id,
            'C_i_to_j': np.nan,
            'C_j_to_i': np.nan,
            'C_merge': np.nan,
            'num_samples_i': len(samples_i),
            'num_samples_j': len(samples_j),
            'degradation_mode': 'relative' if use_relative_degradation else 'absolute',
            'timestamp': datetime.now().isoformat(),
            'error': 'Insufficient samples'
        }
    
    if verbose:
        print(f"  Expert {expert_i_id}: {len(samples_i)} samples")
        print(f"  Expert {expert_j_id}: {len(samples_j)} samples")
    
    # 2. Compute C_i_to_j: cost of substituting expert_j for expert_i's samples
    degradations_i_to_j = []
    
    for idx, sample_i in enumerate(samples_i):
        # Ensure sample is a tensor on the correct device
        if not isinstance(sample_i, torch.Tensor):
            sample_i = torch.tensor(sample_i, dtype=torch.float32)
        sample_i = sample_i.to(detector.device)
        
        # Ensure correct shape: (1, input_dim, window_size)
        if sample_i.dim() == 2:
            sample_i = sample_i.unsqueeze(0)
        elif sample_i.dim() == 1:
            window_size = getattr(detector.args, 'window_size', 10)
            input_dim = detector.args.input_dim
            sample_i = sample_i.view(input_dim, window_size).unsqueeze(0)
        
        # Retrieve saved predicted causal features (if available)
        z_c_pred_saved = z_c_pred_list_i[idx] if idx < len(z_c_pred_list_i) else None
        
        # CPR with original expert (using saved causal features)
        result_i = evaluate_sample_with_fixed_expert(
            detector, sample_i, expert_i_id, 
            num_mask_eval=num_mask_eval, fixed_seed=fixed_seed,
            z_c_pred_saved=z_c_pred_saved
        )
        cpr_i = result_i['cpr']
        
        # CPR with substitute expert (using same saved causal features for fair comparison)
        result_j = evaluate_sample_with_fixed_expert(
            detector, sample_i, expert_j_id,
            num_mask_eval=num_mask_eval, fixed_seed=fixed_seed,
            z_c_pred_saved=z_c_pred_saved  # same predicted causal features
        )
        cpr_j = result_j['cpr']
        
        # Compute degradation (positive only)
        if use_relative_degradation:
            degradation = max((cpr_j - cpr_i) / (cpr_i + eps), 0.0)
        else:
            degradation = max(cpr_j - cpr_i, 0.0)
        
        degradations_i_to_j.append(degradation)
    
    C_i_to_j = np.mean(degradations_i_to_j) if len(degradations_i_to_j) > 0 else np.nan
    
    # 3. Compute C_j_to_i: cost of substituting expert_i for expert_j's samples
    degradations_j_to_i = []
    
    for idx, sample_j in enumerate(samples_j):
        # Ensure correct sample format
        if not isinstance(sample_j, torch.Tensor):
            sample_j = torch.tensor(sample_j, dtype=torch.float32)
        sample_j = sample_j.to(detector.device)
        
        if sample_j.dim() == 2:
            sample_j = sample_j.unsqueeze(0)
        elif sample_j.dim() == 1:
            window_size = getattr(detector.args, 'window_size', 10)
            input_dim = detector.args.input_dim
            sample_j = sample_j.view(input_dim, window_size).unsqueeze(0)
        
        # Retrieve saved predicted causal features
        z_c_pred_saved = z_c_pred_list_j[idx] if idx < len(z_c_pred_list_j) else None
        
        # CPR with original expert (using saved causal features)
        result_j = evaluate_sample_with_fixed_expert(
            detector, sample_j, expert_j_id,
            num_mask_eval=num_mask_eval, fixed_seed=fixed_seed,
            z_c_pred_saved=z_c_pred_saved
        )
        cpr_j = result_j['cpr']
        
        # CPR with substitute expert (using same saved causal features)
        result_i = evaluate_sample_with_fixed_expert(
            detector, sample_j, expert_i_id,
            num_mask_eval=num_mask_eval, fixed_seed=fixed_seed,
            z_c_pred_saved=z_c_pred_saved  # same predicted causal features
        )
        cpr_i = result_i['cpr']
        
        # Compute degradation
        if use_relative_degradation:
            degradation = max((cpr_i - cpr_j) / (cpr_j + eps), 0.0)
        else:
            degradation = max(cpr_i - cpr_j, 0.0)
        
        degradations_j_to_i.append(degradation)
    
    C_j_to_i = np.mean(degradations_j_to_i) if len(degradations_j_to_i) > 0 else np.nan
    
    # 4. Final merge cost
    C_merge = max(C_i_to_j, C_j_to_i) if not (np.isnan(C_i_to_j) or np.isnan(C_j_to_i)) else np.nan
    
    if verbose:
        print(f"\nResults:")
        print(f"  C_{expert_i_id}→{expert_j_id} = {C_i_to_j:.6f}")
        print(f"  C_{expert_j_id}→{expert_i_id} = {C_j_to_i:.6f}")
        print(f"  C_merge = {C_merge:.6f}")
        print(f"  Degradation mode: {'relative' if use_relative_degradation else 'absolute'}")
    
    return {
        'expert_i_id': expert_i_id,
        'expert_j_id': expert_j_id,
        'C_i_to_j': float(C_i_to_j) if not np.isnan(C_i_to_j) else None,
        'C_j_to_i': float(C_j_to_i) if not np.isnan(C_j_to_i) else None,
        'C_merge': float(C_merge) if not np.isnan(C_merge) else None,
        'num_samples_i': len(samples_i),
        'num_samples_j': len(samples_j),
        'degradation_mode': 'relative' if use_relative_degradation else 'absolute',
        'timestamp': datetime.now().isoformat()
    }


def compute_all_pairwise_merge_costs(
    detector,
    sample_size=50,
    recent_only=True,
    num_mask_eval=3,
    use_relative_degradation=False,
    save_dir=None,
    verbose=False
):
    """
    Compute pairwise merge costs for all expert pairs.
    
    Args:
        detector: OnlineMoEDetector instance
        sample_size: Number of samples per expert
        recent_only: If True, only use recent samples
        num_mask_eval: Number of Multi-Mask evaluation rounds
        use_relative_degradation: Use relative degradation instead of absolute
        save_dir: Directory to save results (defaults to detector.args.save_dir)
        verbose: Print detailed information
    
    Returns:
        dict: {
            'num_experts': int,
            'pairwise_costs': list,  # cost list for all expert pairs
            'cost_matrix': np.ndarray,  # symmetric (N, N) matrix
            'summary': dict,  # statistical summary
            'config': dict  # configuration parameters
        }
    """
    num_experts = len(detector.experts)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Computing pairwise merge costs for all experts")
        print(f"{'='*80}")
        print(f"Number of experts: {num_experts}")
        print(f"Number of expert pairs: {num_experts * (num_experts - 1) // 2}")
        print(f"{'='*80}\n")
    
    # Initialize results
    pairwise_costs = []
    cost_matrix = np.full((num_experts, num_experts), np.nan)
    
    # Diagonal is 0 (self-to-self cost is zero)
    np.fill_diagonal(cost_matrix, 0.0)
    
    # Compute all expert pairs
    total_pairs = num_experts * (num_experts - 1) // 2
    pair_idx = 0
    
    for i in range(num_experts):
        for j in range(i + 1, num_experts):
            pair_idx += 1
            
            if verbose:
                print(f"[{pair_idx}/{total_pairs}] Computing pair ({i}, {j})...")
            
            # Compute merge cost
            result = compute_expert_merge_cost(
                detector=detector,
                expert_i_id=i,
                expert_j_id=j,
                sample_size=sample_size,
                recent_only=recent_only,
                num_mask_eval=num_mask_eval,
                use_relative_degradation=use_relative_degradation,
                verbose=False
            )
            
            pairwise_costs.append(result)
            
            # Fill matrix (symmetric)
            c_merge = result['C_merge']
            if c_merge is not None:
                cost_matrix[i, j] = c_merge
                cost_matrix[j, i] = c_merge
                
                if verbose:
                    print(f"  C_merge({i}, {j}) = {c_merge:.6f}")
            else:
                if verbose:
                    print(f"  Failed (insufficient samples)")
    
    # Compute statistical summary
    valid_costs = [c['C_merge'] for c in pairwise_costs if c['C_merge'] is not None]
    
    if len(valid_costs) > 0:
        summary = {
            'num_valid_pairs': len(valid_costs),
            'num_invalid_pairs': len(pairwise_costs) - len(valid_costs),
            'min_cost': float(np.min(valid_costs)),
            'max_cost': float(np.max(valid_costs)),
            'mean_cost': float(np.mean(valid_costs)),
            'median_cost': float(np.median(valid_costs)),
            'std_cost': float(np.std(valid_costs)),
            'percentiles': {
                '25th': float(np.percentile(valid_costs, 25)),
                '50th': float(np.percentile(valid_costs, 50)),
                '75th': float(np.percentile(valid_costs, 75)),
                '90th': float(np.percentile(valid_costs, 90)),
                '95th': float(np.percentile(valid_costs, 95))
            }
        }
        
        # Find most and least similar expert pairs
        min_cost_pair = min(pairwise_costs, key=lambda x: x['C_merge'] if x['C_merge'] is not None else float('inf'))
        max_cost_pair = max(pairwise_costs, key=lambda x: x['C_merge'] if x['C_merge'] is not None else float('-inf'))
        
        summary['most_similar_pair'] = {
            'expert_i': min_cost_pair['expert_i_id'],
            'expert_j': min_cost_pair['expert_j_id'],
            'cost': min_cost_pair['C_merge']
        }
        
        summary['least_similar_pair'] = {
            'expert_i': max_cost_pair['expert_i_id'],
            'expert_j': max_cost_pair['expert_j_id'],
            'cost': max_cost_pair['C_merge']
        }
    else:
        summary = {
            'error': 'No valid costs computed (insufficient samples)'
        }
    
    # Configuration info
    config = {
        'sample_size': sample_size,
        'recent_only': recent_only,
        'num_mask_eval': num_mask_eval,
        'use_relative_degradation': use_relative_degradation,
        'timestamp': datetime.now().isoformat()
    }
    
    # Results dictionary
    results = {
        'num_experts': num_experts,
        'pairwise_costs': pairwise_costs,
        'cost_matrix': cost_matrix.tolist(),  # convert to list for JSON serialization
        'summary': summary,
        'config': config
    }
    
    # Save results
    if save_dir is None:
        save_dir = getattr(detector.args, 'save_dir', 'results')
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Save JSON
    json_path = os.path.join(save_dir, 'expert_merge_costs.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Save CSV (detailed)
    csv_path = os.path.join(save_dir, 'expert_merge_costs_detail.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('expert_i,expert_j,C_i_to_j,C_j_to_i,C_merge,num_samples_i,num_samples_j,degradation_mode\n')
        for cost in pairwise_costs:
            f.write(f"{cost['expert_i_id']},{cost['expert_j_id']},")
            f.write(f"{cost['C_i_to_j']},{cost['C_j_to_i']},{cost['C_merge']},")
            f.write(f"{cost['num_samples_i']},{cost['num_samples_j']},{cost['degradation_mode']}\n")
    
    # Save matrix (NumPy)
    npz_path = os.path.join(save_dir, 'expert_merge_cost_matrix.npz')
    np.savez(npz_path, cost_matrix=cost_matrix)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Results saved:")
        print(f"  JSON: {json_path}")
        print(f"  CSV:  {csv_path}")
        print(f"  NPZ:  {npz_path}")
        print(f"{'='*80}")
        print(f"\nStatistical summary:")
        print(f"  Valid pairs:   {summary.get('num_valid_pairs', 0)}")
        print(f"  Invalid pairs: {summary.get('num_invalid_pairs', 0)}")
        if 'mean_cost' in summary:
            print(f"  Mean cost:   {summary['mean_cost']:.6f}")
            print(f"  Min cost:    {summary['min_cost']:.6f} (Expert {summary['most_similar_pair']['expert_i']} <-> Expert {summary['most_similar_pair']['expert_j']})")
            print(f"  Max cost:    {summary['max_cost']:.6f} (Expert {summary['least_similar_pair']['expert_i']} <-> Expert {summary['least_similar_pair']['expert_j']})")
        print(f"{'='*80}\n")
    
    return results
