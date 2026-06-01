"""
Data Processing Utilities
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import os


def reshape_data(data, p, window_size):
    """
    Reshape a 2D array (n, p*window_size) into a 3D array (n, window_size, p).

    Args:
        data: 2D array of shape (n, p*window_size)
        p: Number of features
        window_size: Temporal window size
    Returns:
        reshaped_data: 3D array of shape (n, window_size, p)
    """
    n = data.shape[0]
    
    # Validate dimensions
    assert data.shape[1] == p * window_size, \
        f"Dimension mismatch: expected {p * window_size}, got {data.shape[1]}"
    
    # Reshape to (n, window_size, p)
    reshaped_data = data.reshape(n, window_size, p)
    
    return reshaped_data


def load_data(file_path, window_size, p=None, normalize=True, stats_path=None):
    """
    Load data from a .npy file and convert it to the expected format.

    Args:
        file_path: Path to .npy file
        window_size: Temporal window size
        p: Number of features (auto-computed from data dimensions if None)
        normalize: Whether to apply Z-score normalization
        stats_path: Path for saving/loading normalization statistics
    Returns:
        data: numpy array of shape (n, p, window_size) (PyTorch Conv1d format)
        p: Number of features
        stats: Normalization statistics dict {'mean': mean, 'std': std}, or None
    """
    # Load data
    raw_data = np.load(file_path)
    print(f"Loading data: {file_path}")
    print(f"  Raw shape: {raw_data.shape}")
    
    # Auto-compute number of features p
    if p is None:
        data_dim = raw_data.shape[1]
        if data_dim % window_size != 0:
            raise ValueError(
                f"Data dimension {data_dim} is not divisible by window_size {window_size}. "
                f"Please check the window_size setting."
            )
        p = data_dim // window_size
        print(f"  Auto-computed p = {data_dim} / {window_size} = {p}")
    
    # Data normalization
    stats = None
    if normalize:
        if stats_path and os.path.exists(stats_path):
            # Load existing statistics (for test set)
            print(f"  Loading normalization stats: {stats_path}")
            stats = load_normalization_stats(stats_path)
            
            # Check if the feature dimension in saved stats matches current data
            # stats['mean'] has shape (1, features), raw_data has shape (n, features)
            expected_features = raw_data.shape[1]
            stats_features = stats['mean'].shape[-1]  # use last dimension
            
            if stats_features != expected_features:
                print(f"  Warning: stats feature dim {stats_features} != data feature dim {expected_features}")
                print(f"  This may be caused by a change in the window_size parameter.")
                print(f"  Recomputing normalization statistics...")
                # Recompute statistics
                raw_data, mean, std = normalize_data(raw_data)
                stats = {'mean': mean, 'std': std}
                print(f"  Data normalized with Z-score")
                print(f"  Mean: {mean.mean():.4f}, Std: {std.mean():.4f}")
                
                # Save updated statistics
                save_normalization_stats(stats, stats_path)
                print(f"  Updated normalization stats saved to: {stats_path}")
            else:
                raw_data = normalize_data_with_stats(raw_data, stats['mean'], stats['std'])
                print(f"  Normalized using training-set stats (mean: {stats['mean'].mean():.4f}, std: {stats['std'].mean():.4f})")
        else:
            # Compute new statistics (for training set)
            raw_data, mean, std = normalize_data(raw_data)
            stats = {'mean': mean, 'std': std}
            print(f"  Data normalized with Z-score")
            print(f"  Mean: {mean.mean():.4f}, Std: {std.mean():.4f}")
            
            # Save statistics
            if stats_path:
                save_normalization_stats(stats, stats_path)
                print(f"  Normalization stats saved to: {stats_path}")
    else:
        print(f"  No normalization applied")
    
    # Reshape to (n, window_size, p)
    reshaped_data = reshape_data(raw_data, p, window_size)
    print(f"  Reshaped: {reshaped_data.shape}")
    
    # Transpose to (n, p, window_size) for PyTorch Conv1d format
    # Conv1d expects input (batch, channels, length)
    data = np.transpose(reshaped_data, (0, 2, 1))
    print(f"  Final shape: {data.shape}")
    
    return data, p, stats


def create_data_loader(data, batch_size, shuffle=True, window_size=None, input_dim=None):
    """
    Create a PyTorch DataLoader.

    Args:
        data: numpy array, either 2D (n, p*window_size) or 3D (n, p, window_size)
        batch_size: Batch size
        shuffle: Whether to shuffle the data
        window_size: Temporal window size (required if data is 2D)
        input_dim: Input feature dimension p (required if data is 2D)
    Returns:
        data_loader: PyTorch DataLoader
    """
    # Check data dimensions and reshape if necessary
    if data.ndim == 2:
        # 2D data: (n, p*window_size) -> reshape to (n, p, window_size)
        if window_size is None or input_dim is None:
            raise ValueError("window_size and input_dim must be provided for 2D data")
        
        n_samples = data.shape[0]
        expected_dim = input_dim * window_size
        
        if data.shape[1] != expected_dim:
            raise ValueError(
                f"Dimension mismatch: expected {expected_dim} "
                f"(input_dim={input_dim} * window_size={window_size}), got {data.shape[1]}"
            )
        
        # Reshape: (n, p*W) -> (n, W, p) -> (n, p, W)
        data = data.reshape(n_samples, window_size, input_dim)
        data = np.transpose(data, (0, 2, 1))  # (n, W, p) -> (n, p, W)
        print(f"  Data reshaped from 2D to 3D: {(n_samples, expected_dim)} -> {data.shape}")
    
    elif data.ndim == 3:
        # 3D data: already in correct format (n, p, window_size)
        print(f"  Data already in 3D format: {data.shape}")
    
    else:
        raise ValueError(f"Unsupported data dimensions: {data.ndim}. Expected 2D or 3D.")
    
    # Convert to PyTorch tensor
    tensor_data = torch.FloatTensor(data)
    
    # Create dataset
    dataset = TensorDataset(tensor_data)
    
    # Create data loader
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False
    )
    
    print(f"DataLoader created:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Number of batches: {len(data_loader)}")
    
    return data_loader


def normalize_data(data, eps=1e-8):
    """
    Z-score normalization (global normalization).

    Args:
        data: Input data of shape (n, features)
        eps: Small constant to prevent division by zero
    Returns:
        normalized_data: Normalized data
        mean: Mean vector
        std: Standard deviation vector
    """
    # Compute global mean and std
    mean = np.mean(data, axis=0, keepdims=True)
    std = np.std(data, axis=0, keepdims=True)
    
    # Avoid division by zero
    std = np.where(std < eps, 1.0, std)
    
    # Z-score normalization
    normalized_data = (data - mean) / std
    
    return normalized_data, mean, std


def normalize_data_with_stats(data, mean, std, eps=1e-8):
    """
    Normalize data using pre-computed statistics (for test set).

    Args:
        data: Input data
        mean: Mean vector
        std: Standard deviation vector
        eps: Small constant to prevent division by zero
    Returns:
        normalized_data: Normalized data
    """
    # Avoid division by zero
    std = np.where(std < eps, 1.0, std)
    
    # Z-score normalization
    normalized_data = (data - mean) / std
    
    return normalized_data


def denormalize_data(normalized_data, mean, std):
    """
    Reverse normalization (recover original scale).

    Args:
        normalized_data: Normalized data
        mean: Mean vector
        std: Standard deviation vector
    Returns:
        data: Data in original scale
    """
    return normalized_data * std + mean


def save_normalization_stats(stats, path):
    """
    Save normalization statistics.

    Args:
        stats: Dictionary containing 'mean' and 'std'
        path: Save path
    """
    np.savez(path, mean=stats['mean'], std=stats['std'])


def load_normalization_stats(path):
    """
    Load normalization statistics.

    Args:
        path: Path to statistics file
    Returns:
        stats: Dictionary containing 'mean' and 'std'
    """
    data = np.load(path)
    return {'mean': data['mean'], 'std': data['std']}
