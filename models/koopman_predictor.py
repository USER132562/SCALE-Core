"""
Koopman Operator for Causal Feature Prediction

Koopman operator theory provides a linear representation of nonlinear dynamics:
    z_c^{t+1} = K @ z_c^t

where K is the Koopman operator matrix.

Training:
    - Koopman fitting loss: ||Z^+ - K @ Z||_F^2
    - Regularization: λ_K ||K||_reg (e.g., Frobenius norm or nuclear norm)

Inference:
    - Multi-step prediction: z_c^{t+k} = K^k @ z_c^t
"""

import torch
import torch.nn as nn
import numpy as np


class KoopmanPredictor(nn.Module):
    """
    Koopman Operator for linear dynamics prediction
    
    Given causal features z_c ∈ R^d, learn a matrix K ∈ R^{d×d} such that:
        z_c^{t+1} = K @ z_c^t
    
    Training objective:
        min_K ||Z^+ - K @ Z||_F^2 + λ_K ||K||_reg
    
    where:
        Z = [z_c,1, ..., z_c,T-1]  (d × (T-1))
        Z^+ = [z_c,2, ..., z_c,T]  (d × (T-1))
    
    Args:
        latent_dim_c: dimension of causal features
        reg_type: regularization type ('frobenius', 'nuclear', 'l1', or 'none')
        init_type: initialization type ('identity', 'random', 'xavier')
    """
    
    def __init__(self, latent_dim_c, reg_type='frobenius', init_type='identity'):
        super(KoopmanPredictor, self).__init__()
        
        self.latent_dim_c = latent_dim_c
        self.reg_type = reg_type
        
        # Koopman operator matrix K ∈ R^{d×d}
        self.K = nn.Parameter(torch.zeros(latent_dim_c, latent_dim_c))
        
        # Initialize K
        self._initialize_K(init_type)
    
    def _initialize_K(self, init_type):
        """Initialize Koopman matrix K"""
        if init_type == 'identity':
            # Initialize as identity (stable initialization)
            nn.init.eye_(self.K)
        elif init_type == 'random':
            # Random initialization with small values
            nn.init.normal_(self.K, mean=0.0, std=0.01)
        elif init_type == 'xavier':
            # Xavier initialization
            nn.init.xavier_normal_(self.K)
        else:
            raise ValueError(f"Unknown init_type: {init_type}")
    
    def forward(self, z_c):
        """
        One-step prediction using Koopman operator
        
        Args:
            z_c: causal features (batch, latent_dim_c) or (batch, history_length, latent_dim_c)
        
        Returns:
            z_c_next: predicted causal features (batch, latent_dim_c)
        """
        if z_c.dim() == 3:
            # If input is (batch, history_length, latent_dim_c), use the last time step
            z_c = z_c[:, -1, :]  # (batch, latent_dim_c)
        
        # Linear prediction: z_c^{t+1} = K @ z_c^t
        z_c_next = torch.matmul(z_c, self.K.t())  # (batch, latent_dim_c)
        
        return z_c_next
    
    def multi_step_predict(self, z_c, steps):
        """
        Multi-step prediction: z_c^{t+k} = K^k @ z_c^t
        
        Args:
            z_c: initial causal features (batch, latent_dim_c)
            steps: number of prediction steps
        
        Returns:
            predictions: list of predicted features [z_c^{t+1}, ..., z_c^{t+steps}]
        """
        predictions = []
        z_current = z_c
        
        for _ in range(steps):
            z_next = self.forward(z_current)
            predictions.append(z_next)
            z_current = z_next
        
        return predictions
    
    def compute_koopman_loss(self, Z, Z_plus):
        """
        Compute Koopman fitting loss: ||Z^+ - K @ Z||_F^2
        
        Args:
            Z: causal features at time t, shape (batch, history_length-1, latent_dim_c)
            Z_plus: causal features at time t+1, shape (batch, history_length-1, latent_dim_c)
        
        Returns:
            koopman_loss: Frobenius norm of prediction error
        """
        # Reshape: (batch, history_length-1, latent_dim_c) -> (batch * (history_length-1), latent_dim_c)
        batch_size, seq_len, latent_dim = Z.shape
        Z_flat = Z.reshape(-1, latent_dim)  # (N, d) where N = batch * seq_len
        Z_plus_flat = Z_plus.reshape(-1, latent_dim)  # (N, d)
        
        # Predict: Z_pred = K @ Z^T -> (K @ Z^T)^T = Z @ K^T
        Z_pred = torch.matmul(Z_flat, self.K.t())  # (N, d)
        
        # Frobenius norm: ||Z^+ - Z_pred||_F^2 = sum_{i,j} (Z^+_{ij} - Z_pred_{ij})^2
        koopman_loss = torch.mean((Z_plus_flat - Z_pred) ** 2)
        
        return koopman_loss
    
    def compute_regularization(self):
        """
        Compute regularization term for Koopman matrix K
        
        Returns:
            reg_loss: regularization loss
        """
        if self.reg_type == 'frobenius':
            # Frobenius norm: ||K||_F^2 = sum_{i,j} K_{ij}^2
            reg_loss = torch.sum(self.K ** 2)
        elif self.reg_type == 'nuclear':
            # Nuclear norm: ||K||_* = sum of singular values
            singular_values = torch.linalg.svdvals(self.K)
            reg_loss = torch.sum(singular_values)
        elif self.reg_type == 'l1':
            # L1 norm: ||K||_1 = sum_{i,j} |K_{ij}|
            reg_loss = torch.sum(torch.abs(self.K))
        elif self.reg_type == 'none':
            reg_loss = torch.tensor(0.0, device=self.K.device)
        else:
            raise ValueError(f"Unknown reg_type: {self.reg_type}")
        
        return reg_loss
    
    def get_eigenvalues(self):
        """
        Get eigenvalues of Koopman matrix K (for stability analysis)
        
        Returns:
            eigenvalues: complex eigenvalues of K
        """
        with torch.no_grad():
            eigenvalues = torch.linalg.eigvals(self.K)
        return eigenvalues
    
    def get_spectral_radius(self):
        """
        Get spectral radius of K (max absolute eigenvalue)
        
        Spectral radius < 1 indicates stable dynamics
        
        Returns:
            spectral_radius: max |eigenvalue|
        """
        eigenvalues = self.get_eigenvalues()
        spectral_radius = torch.max(torch.abs(eigenvalues))
        return spectral_radius.item()


class KoopmanPredictorWithHistory(nn.Module):
    """
    Koopman Predictor that uses history for better prediction
    
    Instead of just using z_c^t, we can use a weighted combination of history:
        z_c^{t+1} = K @ (α_1 z_c^{t} + α_2 z_c^{t-1} + ... + α_h z_c^{t-h+1})
    
    where α_i are learnable weights.
    
    Args:
        latent_dim_c: dimension of causal features
        history_length: number of historical steps to use
        reg_type: regularization type for K
        init_type: initialization type for K
    """
    
    def __init__(self, latent_dim_c, history_length=5, reg_type='frobenius', init_type='identity'):
        super(KoopmanPredictorWithHistory, self).__init__()
        
        self.latent_dim_c = latent_dim_c
        self.history_length = history_length
        
        # Koopman operator
        self.K = nn.Parameter(torch.zeros(latent_dim_c, latent_dim_c))
        self._initialize_K(init_type)
        
        # History weights (learnable)
        self.history_weights = nn.Parameter(torch.ones(history_length) / history_length)
        
        self.reg_type = reg_type
    
    def _initialize_K(self, init_type):
        """Initialize Koopman matrix K"""
        if init_type == 'identity':
            nn.init.eye_(self.K)
        elif init_type == 'random':
            nn.init.normal_(self.K, mean=0.0, std=0.01)
        elif init_type == 'xavier':
            nn.init.xavier_normal_(self.K)
        else:
            raise ValueError(f"Unknown init_type: {init_type}")
    
    def forward(self, z_c_history):
        """
        Predict next causal feature using history
        
        Args:
            z_c_history: (batch, history_length, latent_dim_c)
        
        Returns:
            z_c_next: (batch, latent_dim_c)
        """
        # Normalize weights to sum to 1
        weights = torch.softmax(self.history_weights, dim=0)  # (history_length,)
        
        # Weighted combination: z_combined = sum_i α_i * z_c^{t-i}
        # weights: (history_length,) -> (1, history_length, 1)
        # z_c_history: (batch, history_length, latent_dim_c)
        weights_expanded = weights.view(1, -1, 1)  # (1, history_length, 1)
        z_combined = torch.sum(z_c_history * weights_expanded, dim=1)  # (batch, latent_dim_c)
        
        # Koopman prediction
        z_c_next = torch.matmul(z_combined, self.K.t())  # (batch, latent_dim_c)
        
        return z_c_next
    
    def compute_koopman_loss(self, Z_history, Z_plus):
        """
        Compute Koopman fitting loss with history
        
        Args:
            Z_history: (batch, seq_len, history_length, latent_dim_c)
            Z_plus: (batch, seq_len, latent_dim_c)
        
        Returns:
            koopman_loss: prediction error
        """
        batch_size, seq_len, history_len, latent_dim = Z_history.shape
        
        # Reshape for batch processing
        Z_history_flat = Z_history.reshape(-1, history_len, latent_dim)  # (batch*seq_len, history_len, latent_dim)
        Z_plus_flat = Z_plus.reshape(-1, latent_dim)  # (batch*seq_len, latent_dim)
        
        # Predict
        Z_pred = self.forward(Z_history_flat)  # (batch*seq_len, latent_dim)
        
        # Loss
        koopman_loss = torch.mean((Z_plus_flat - Z_pred) ** 2)
        
        return koopman_loss
    
    def compute_regularization(self):
        """Compute regularization for K"""
        if self.reg_type == 'frobenius':
            reg_loss = torch.sum(self.K ** 2)
        elif self.reg_type == 'nuclear':
            singular_values = torch.linalg.svdvals(self.K)
            reg_loss = torch.sum(singular_values)
        elif self.reg_type == 'l1':
            reg_loss = torch.sum(torch.abs(self.K))
        elif self.reg_type == 'none':
            reg_loss = torch.tensor(0.0, device=self.K.device)
        else:
            raise ValueError(f"Unknown reg_type: {self.reg_type}")
        
        return reg_loss
    
    def get_spectral_radius(self):
        """Get spectral radius of K"""
        with torch.no_grad():
            eigenvalues = torch.linalg.eigvals(self.K)
            spectral_radius = torch.max(torch.abs(eigenvalues))
        return spectral_radius.item()


