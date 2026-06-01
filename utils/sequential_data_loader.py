"""
Sequential Data Loader for Causal Dynamics Prediction

Constructs batches with historical context for inter-sample prediction.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class SequentialDataset(Dataset):
    """
    Dataset that provides samples with their historical context.
    
    For sample i, returns:
    - current_sample: x^{(i)}
    - history_samples: [x^{(i-k)}, ..., x^{(i-1)}]
    """
    
    def __init__(self, data, history_length=5):
        """
        Args:
            data: numpy array of shape (N, input_dim, window_size)
            history_length: number of historical samples to include
        """
        self.data = torch.FloatTensor(data)
        self.history_length = history_length
        
        # Valid indices start from history_length
        self.valid_indices = list(range(history_length, len(data)))
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        """
        Returns:
            current_sample: (input_dim, window_size)
            history_samples: (history_length, input_dim, window_size)
        """
        actual_idx = self.valid_indices[idx]
        
        # Current sample
        current_sample = self.data[actual_idx]
        
        # Historical samples
        history_samples = self.data[actual_idx - self.history_length:actual_idx]
        
        return current_sample, history_samples


def create_sequential_loader(data, history_length=5, batch_size=16, shuffle=True, num_workers=0):
    """
    Create a DataLoader with historical context.
    
    Args:
        data: numpy array of shape (N, input_dim, window_size)
        history_length: number of historical samples
        batch_size: batch size
        shuffle: whether to shuffle
        num_workers: number of worker processes
    
    Returns:
        DataLoader that yields (current_batch, history_batch)
        - current_batch: (batch_size, input_dim, window_size)
        - history_batch: (batch_size, history_length, input_dim, window_size)
    """
    dataset = SequentialDataset(data, history_length=history_length)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return loader


def extract_causal_features_from_history(model, history_batch, device='cuda'):
    """
    Extract causal features from historical samples.
    
    Args:
        model: CausalVAE_TCN model
        history_batch: (batch_size, history_length, input_dim, window_size)
        device: device
    
    Returns:
        z_c_history: (batch_size, history_length, latent_dim_c)
    """
    model.eval()
    
    batch_size, history_length, input_dim, window_size = history_batch.shape
    z_c_history = []
    
    with torch.no_grad():
        for t in range(history_length):
            history_sample = history_batch[:, t, :, :].to(device)  # (batch, input_dim, window_size)
            _, mu_c_hist, _, _, _, _, _ = model(history_sample)
            z_c_history.append(mu_c_hist)
    
    z_c_history = torch.stack(z_c_history, dim=1)  # (batch, history_length, latent_dim_c)
    
    return z_c_history


class OnlineSequentialBuffer:
    """
    Buffer for maintaining historical causal features during online inference.
    
    Used for real-time anomaly detection with causal dynamics prediction.
    """
    
    def __init__(self, history_length=5, latent_dim_c=64, device='cuda'):
        """
        Args:
            history_length: number of historical samples to maintain
            latent_dim_c: dimension of causal latent space
            device: device
        """
        self.history_length = history_length
        self.latent_dim_c = latent_dim_c
        self.device = device
        
        # Buffer to store z_c of recent samples
        self.buffer = []
    
    def add(self, z_c):
        """
        Add a new causal feature to the buffer.
        
        Args:
            z_c: (latent_dim_c,) or (1, latent_dim_c)
        """
        if z_c.dim() == 2:
            z_c = z_c.squeeze(0)
        
        self.buffer.append(z_c.cpu())
        
        # Keep only the most recent history_length samples
        if len(self.buffer) > self.history_length:
            self.buffer.pop(0)
    
    def get_history(self):
        """
        Get the current history as a tensor.
        
        Returns:
            z_c_history: (1, current_length, latent_dim_c)
                        where current_length <= history_length
            None if buffer is empty
        """
        if len(self.buffer) == 0:
            return None
        
        z_c_history = torch.stack(self.buffer, dim=0)  # (current_length, latent_dim_c)
        z_c_history = z_c_history.unsqueeze(0)  # (1, current_length, latent_dim_c)
        z_c_history = z_c_history.to(self.device)
        
        return z_c_history
    
    def is_ready(self):
        """
        Check if buffer has enough history for prediction.
        
        Returns:
            bool: True if buffer has history_length samples
        """
        return len(self.buffer) >= self.history_length
    
    def reset(self):
        """Reset the buffer."""
        self.buffer = []
    
    def __len__(self):
        return len(self.buffer)


# Example usage
if __name__ == "__main__":
    # Create dummy data
    N, input_dim, window_size = 1000, 10, 10
    data = np.random.randn(N, input_dim, window_size)
    
    # Create sequential loader
    loader = create_sequential_loader(data, history_length=5, batch_size=16)
    
    print(f"Dataset size: {len(loader.dataset)}")
    print(f"Number of batches: {len(loader)}")
    
    # Test one batch
    for current_batch, history_batch in loader:
        print(f"Current batch shape: {current_batch.shape}")  # (16, 10, 10)
        print(f"History batch shape: {history_batch.shape}")  # (16, 5, 10, 10)
        break
    
    # Test online buffer
    buffer = OnlineSequentialBuffer(history_length=5, latent_dim_c=64)
    
    for i in range(10):
        z_c = torch.randn(1, 64)
        buffer.add(z_c)
        
        print(f"Step {i+1}: Buffer size = {len(buffer)}, Ready = {buffer.is_ready()}")
        
        if buffer.is_ready():
            history = buffer.get_history()
            print(f"  History shape: {history.shape}")

