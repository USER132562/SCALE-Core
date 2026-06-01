"""
Expert Similarity Method Binding
Binds functions from the expert_similarity module to the OnlineMoEDetector class.
"""

from .expert_similarity import (
    evaluate_sample_with_fixed_expert,
    compute_expert_merge_cost,
    compute_all_pairwise_merge_costs,
    collect_high_confidence_normal_samples
)


def bind_expert_similarity_methods(detector_class):
    """
    Bind expert similarity evaluation methods to the OnlineMoEDetector class.
    
    Args:
        detector_class: OnlineMoEDetector class
    """
    
    # Bind forced single-sample evaluation method
    def evaluate_with_fixed_expert(self, sample, expert_id, history_context=None, 
                                   num_mask_eval=3, fixed_seed=None):
        """
        Evaluate a sample using a specified expert (bypassing routing).
        
        Args:
            sample: Input sample (1, input_dim, window_size)
            expert_id: Target expert ID
            history_context: Historical context (optional)
            num_mask_eval: Number of Multi-Mask evaluation rounds
            fixed_seed: Fixed random seed for reproducibility
        
        Returns:
            dict: {'z_s_opt', 'x_recon_cf', 'cpr', 're_score', 'pre_score'}
        """
        return evaluate_sample_with_fixed_expert(
            self, sample, expert_id, history_context, num_mask_eval, fixed_seed
        )
    
    # Bind sampling method
    def collect_normal_samples(self, expert_id, sample_size=50, 
                              recent_only=True, confidence_threshold_percentile=0.5):
        """
        Collect high-confidence normal samples from an expert.
        
        Args:
            expert_id: Expert ID
            sample_size: Number of samples to collect
            recent_only: If True, only sample from recent buffer entries
            confidence_threshold_percentile: Confidence percentile threshold
        
        Returns:
            list: List of samples
        """
        return collect_high_confidence_normal_samples(
            self, expert_id, sample_size, recent_only, confidence_threshold_percentile
        )
    
    # Bind single-pair merge cost computation
    def compute_merge_cost(self, expert_i_id, expert_j_id, sample_size=50,
                          recent_only=True, num_mask_eval=3, 
                          use_relative_degradation=False, eps=1e-8,
                          fixed_seed=42, verbose=False):
        """
        Compute the merge cost between two experts.
        
        Args:
            expert_i_id: ID of expert i
            expert_j_id: ID of expert j
            sample_size: Number of samples per expert
            recent_only: If True, only use recent samples
            num_mask_eval: Number of Multi-Mask evaluation rounds
            use_relative_degradation: Use relative degradation instead of absolute
            eps: Numerical stability constant
            fixed_seed: Fixed random seed
            verbose: Print detailed information
        
        Returns:
            dict: {'expert_i_id', 'expert_j_id', 'C_i_to_j', 'C_j_to_i', 'C_merge', ...}
        """
        return compute_expert_merge_cost(
            self, expert_i_id, expert_j_id, sample_size, recent_only,
            num_mask_eval, use_relative_degradation, eps, fixed_seed, verbose
        )
    
    # Bind batch computation method
    def compute_all_merge_costs(self, sample_size=50, recent_only=True,
                               num_mask_eval=3, use_relative_degradation=False,
                               save_dir=None, verbose=False):
        """
        Compute pairwise merge costs for all expert pairs.
        
        Args:
            sample_size: Number of samples per expert
            recent_only: If True, only use recent samples
            num_mask_eval: Number of Multi-Mask evaluation rounds
            use_relative_degradation: Use relative degradation instead of absolute
            save_dir: Directory to save results
            verbose: Print detailed information
        
        Returns:
            dict: {
                'num_experts', 'pairwise_costs', 'cost_matrix', 
                'summary', 'config'
            }
        """
        return compute_all_pairwise_merge_costs(
            self, sample_size, recent_only, num_mask_eval,
            use_relative_degradation, save_dir, verbose
        )
    
    # Bind methods to the class
    detector_class.evaluate_with_fixed_expert = evaluate_with_fixed_expert
    detector_class.collect_normal_samples = collect_normal_samples
    detector_class.compute_merge_cost = compute_merge_cost
    detector_class.compute_all_merge_costs = compute_all_merge_costs
    
    return detector_class
