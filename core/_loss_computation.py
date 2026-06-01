"""
Loss Computation Module

Functions for computing various loss components:
- Diversity loss: Encourages experts to learn distinct style features
- HSIC loss: Enforces independence between causal and style features
"""

import torch


def compute_diversity_loss(self, z_s, expert_idx):
    """
    Compute diversity contrastive loss using Mahalanobis distance
    
    L_diversity = Σ max(0, margin - d_j(z_s*))
    where d_j(z_s*) = sqrt((z_s* - μ_j)^T Σ_j^{-1} (z_s* - μ_j))
    
    This loss pushes the current expert's style features away from other experts,
    ensuring each expert learns distinct domain-specific features.
    
    Args:
        z_s: Style features from current expert (batch_size, latent_dim_s)
        expert_idx: Index of current expert
        
    Returns:
        diversity_loss: Diversity contrastive loss
    """
    if len(self.experts) <= 1:
        return torch.tensor(0.0, device=self.device)
    
    current_expert = self.experts[expert_idx]
    margin = self.args.diversity_margin
    
    diversity_loss = 0.0
    num_negatives = 0
    
    for j, expert in enumerate(self.experts):
        if j == expert_idx:
            continue  # Skip current expert
        
        if expert.z_s_mean is None or expert.z_s_std is None:
            continue  # Skip experts without statistics
        
        # Compute Mahalanobis distance
        diff = z_s - expert.z_s_mean.unsqueeze(0)  # (batch_size, latent_dim_s)
        inv_var = 1.0 / (expert.z_s_std ** 2 + 1e-8)  # (latent_dim_s,)
        
        mahalanobis_sq = torch.sum(diff ** 2 * inv_var.unsqueeze(0), dim=1)  # (batch_size,)
        mahalanobis_dist = torch.sqrt(mahalanobis_sq + 1e-8)  # (batch_size,)
        
        # Contrastive loss: max(0, margin - d_j)
        loss_j = torch.relu(margin - mahalanobis_dist)
        diversity_loss += loss_j.mean()
        num_negatives += 1
    
    if num_negatives > 0:
        diversity_loss = diversity_loss / num_negatives
    
    return diversity_loss


def compute_hsic(self, z_c, z_s):
    """
    Compute HSIC (Hilbert-Schmidt Independence Criterion) loss
    
    HSIC measures the independence between causal and style features.
    Lower HSIC indicates better independence (desired property).
    
    Args:
        z_c: Causal features (batch_size, latent_dim_c)
        z_s: Style features (batch_size, latent_dim_s)
        
    Returns:
        hsic: HSIC loss
    """
    batch_size = z_c.size(0)
    
    if batch_size < 2:
        return torch.tensor(0.0, device=self.device)
    
    # Compute RBF kernel matrices
    def rbf_kernel(X, sigma=None):
        if sigma is None:
            # Median heuristic
            pairwise_dist = torch.cdist(X, X, p=2)
            sigma = torch.median(pairwise_dist[pairwise_dist > 0])
            if sigma == 0:
                sigma = 1.0
        
        pairwise_dist_sq = torch.cdist(X, X, p=2) ** 2
        K = torch.exp(-pairwise_dist_sq / (2 * sigma ** 2))
        return K
    
    K_c = rbf_kernel(z_c)
    K_s = rbf_kernel(z_s)
    
    # Center the kernel matrices
    H = torch.eye(batch_size, device=self.device) - torch.ones(batch_size, batch_size, device=self.device) / batch_size
    K_c_centered = H @ K_c @ H
    K_s_centered = H @ K_s @ H
    
    # Compute HSIC
    hsic = torch.trace(K_c_centered @ K_s_centered) / ((batch_size - 1) ** 2)
    
    return hsic
