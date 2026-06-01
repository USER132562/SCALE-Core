"""
Stream History Buffer

Maintains sliding window of historical samples for causal prediction.
Used by Koopman predictor to predict next step from history.
"""

import torch
import numpy as np
from collections import deque


class StreamHistoryBuffer:
    """
    Streaming history buffer with sliding window
    
    Maintains a fixed-length history of recent samples for:
    - Causal prediction (Koopman operator needs history)
    - Temporal context encoding
    
    Key features:
    - Fixed maximum length (sliding window)
    - Efficient O(1) append and retrieval
    - Handles insufficient history gracefully (padding)
    """
    
    def __init__(self, history_length, feature_dim=None, device='cpu'):
        """
        Initialize stream history buffer
        
        Args:
            history_length: Maximum history length
            feature_dim: Feature dimensionality (optional, for validation)
            device: torch device
        """
        self.history_length = history_length
        self.feature_dim = feature_dim
        self.device = device
        
        # Use deque for efficient FIFO
        self.buffer = deque(maxlen=history_length)
        
        # Track readiness
        self._is_ready = False
    
    def add(self, sample):
        """
        Add new sample to history
        
        Args:
            sample: Sample tensor (dim,) or (dim, seq_len) or (1, dim, seq_len)
        """
        # Standardize shape and move to CPU (save GPU memory)
        if isinstance(sample, torch.Tensor):
            sample = sample.cpu()
            
            # Remove batch dimension if present
            if sample.dim() == 3 and sample.size(0) == 1:
                sample = sample.squeeze(0)
        
        # Validate dimension if specified
        if self.feature_dim is not None:
            if sample.shape[0] != self.feature_dim:
                raise ValueError(f"Sample dim {sample.shape[0]} != expected {self.feature_dim}")
        
        self.buffer.append(sample)
        
        # Update readiness
        if len(self.buffer) >= self.history_length:
            self._is_ready = True
    
    def get_history(self, as_tensor=True, device=None):
        """
        Get history sequence
        
        Args:
            as_tensor: If True, return torch.Tensor; else list
            device: Device to move tensor to (if None, use self.device)
        
        Returns:
            If sufficient history: (history_length, dim, seq_len) or (history_length, dim)
            If insufficient: padded with first sample
        """
        device = device or self.device
        
        if len(self.buffer) == 0:
            raise ValueError("History buffer is empty")
        
        # Get all samples
        history_list = list(self.buffer)
        
        # Pad if insufficient
        if len(history_list) < self.history_length:
            pad_length = self.history_length - len(history_list)
            first_sample = history_list[0]
            padded = [first_sample] * pad_length + history_list
            history_list = padded
        
        if not as_tensor:
            return history_list
        
        # Stack into tensor
        history_tensor = torch.stack([
            torch.tensor(s) if not isinstance(s, torch.Tensor) else s 
            for s in history_list
        ], dim=0)
        
        return history_tensor.to(device)
    
    def get_latest(self, k=1, as_tensor=True, device=None):
        """
        Get k most recent samples
        
        Args:
            k: Number of recent samples
            as_tensor: Return as tensor or list
            device: Device for tensor
        
        Returns:
            Latest k samples
        """
        device = device or self.device
        
        if len(self.buffer) == 0:
            raise ValueError("History buffer is empty")
        
        k = min(k, len(self.buffer))
        latest_list = list(self.buffer)[-k:]
        
        if not as_tensor:
            return latest_list
        
        latest_tensor = torch.stack([
            torch.tensor(s) if not isinstance(s, torch.Tensor) else s 
            for s in latest_list
        ], dim=0)
        
        return latest_tensor.to(device)
    
    def is_ready(self):
        """
        Check if buffer has sufficient history
        
        Returns:
            True if buffer contains >= history_length samples
        """
        return self._is_ready
    
    def get_size(self):
        """Get current buffer size"""
        return len(self.buffer)
    
    def clear(self):
        """Clear buffer"""
        self.buffer.clear()
        self._is_ready = False
    
    def reset(self):
        """Alias for clear()"""
        self.clear()
    
    def __len__(self):
        return len(self.buffer)
    
    def __repr__(self):
        return f"StreamHistoryBuffer(size={len(self.buffer)}/{self.history_length}, ready={self._is_ready})"


class MultiChannelHistoryBuffer:
    """
    History buffer for multiple channels (e.g., raw, causal features, style features)
    
    Useful when you need to maintain history for different representations.
    """
    
    def __init__(self, history_length, channels=None, device='cpu'):
        """
        Initialize multi-channel history buffer
        
        Args:
            history_length: Maximum history length
            channels: List of channel names (e.g., ['raw', 'causal', 'style'])
            device: torch device
        """
        self.history_length = history_length
        self.device = device
        
        # Initialize buffers for each channel
        channels = channels or ['default']
        self.buffers = {
            channel: StreamHistoryBuffer(history_length, device=device)
            for channel in channels
        }
    
    def add(self, channel, sample):
        """
        Add sample to specific channel
        
        Args:
            channel: Channel name
            sample: Sample tensor
        """
        if channel not in self.buffers:
            # Dynamically create channel if not exists
            self.buffers[channel] = StreamHistoryBuffer(self.history_length, device=self.device)
        
        self.buffers[channel].add(sample)
    
    def get_history(self, channel, as_tensor=True, device=None):
        """Get history for specific channel"""
        if channel not in self.buffers:
            raise ValueError(f"Channel '{channel}' not found")
        
        return self.buffers[channel].get_history(as_tensor=as_tensor, device=device)
    
    def is_ready(self, channel=None):
        """
        Check if buffer(s) are ready
        
        Args:
            channel: If None, check all channels; else check specific channel
        
        Returns:
            True if all (or specified) channels are ready
        """
        if channel is not None:
            if channel not in self.buffers:
                return False
            return self.buffers[channel].is_ready()
        
        # Check all channels
        return all(buf.is_ready() for buf in self.buffers.values())
    
    def get_size(self, channel):
        """Get size for specific channel"""
        if channel not in self.buffers:
            return 0
        return self.buffers[channel].get_size()
    
    def clear(self, channel=None):
        """
        Clear buffer(s)
        
        Args:
            channel: If None, clear all; else clear specific channel
        """
        if channel is None:
            for buf in self.buffers.values():
                buf.clear()
        elif channel in self.buffers:
            self.buffers[channel].clear()
    
    def __repr__(self):
        status = {ch: f"{buf.get_size()}/{self.history_length}" 
                  for ch, buf in self.buffers.items()}
        return f"MultiChannelHistoryBuffer(channels={list(self.buffers.keys())}, status={status})"


class AdaptiveHistoryBuffer:
    """
    Adaptive history buffer with dynamic length
    
    Adjusts history length based on prediction performance or drift detection.
    Useful when optimal history length varies across domains.
    """
    
    def __init__(self, min_length=5, max_length=20, initial_length=10, device='cpu'):
        """
        Initialize adaptive history buffer
        
        Args:
            min_length: Minimum history length
            max_length: Maximum history length
            initial_length: Starting history length
            device: torch device
        """
        self.min_length = min_length
        self.max_length = max_length
        self.current_length = initial_length
        self.device = device
        
        # Use max_length as buffer capacity
        self.buffer = deque(maxlen=max_length)
        
        # Performance tracking for adaptation
        self.recent_errors = deque(maxlen=50)
    
    def add(self, sample):
        """Add sample to buffer"""
        if isinstance(sample, torch.Tensor):
            sample = sample.cpu()
        self.buffer.append(sample)
    
    def get_history(self, as_tensor=True, device=None):
        """
        Get history with current adaptive length
        
        Returns:
            History of length self.current_length (padded if needed)
        """
        device = device or self.device
        
        if len(self.buffer) == 0:
            raise ValueError("Buffer is empty")
        
        # Get recent samples up to current_length
        history_list = list(self.buffer)
        
        if len(history_list) < self.current_length:
            # Pad with first sample
            pad_length = self.current_length - len(history_list)
            first_sample = history_list[0]
            history_list = [first_sample] * pad_length + history_list
        else:
            # Take most recent current_length samples
            history_list = history_list[-self.current_length:]
        
        if not as_tensor:
            return history_list
        
        history_tensor = torch.stack([
            torch.tensor(s) if not isinstance(s, torch.Tensor) else s 
            for s in history_list
        ], dim=0)
        
        return history_tensor.to(device)
    
    def update_performance(self, error):
        """
        Update performance metric for adaptation
        
        Args:
            error: Prediction error (lower is better)
        """
        self.recent_errors.append(error)
        
        # Adapt length every N samples
        if len(self.recent_errors) >= 20 and len(self.recent_errors) % 10 == 0:
            self._adapt_length()
    
    def _adapt_length(self):
        """
        Adapt history length based on recent performance
        
        Strategy:
        - If errors increasing: try shorter history (less noise)
        - If errors decreasing: try longer history (more context)
        """
        if len(self.recent_errors) < 20:
            return
        
        # Compare recent vs older errors
        recent_10 = list(self.recent_errors)[-10:]
        older_10 = list(self.recent_errors)[-20:-10]
        
        recent_avg = np.mean(recent_10)
        older_avg = np.mean(older_10)
        
        # If performance degrading, reduce length
        if recent_avg > older_avg * 1.1:
            new_length = max(self.current_length - 1, self.min_length)
            if new_length != self.current_length:
                self.current_length = new_length
                print(f"  📉 Adaptive history: reduced to {self.current_length}")
        
        # If performance improving, try increasing
        elif recent_avg < older_avg * 0.9:
            new_length = min(self.current_length + 1, self.max_length)
            if new_length != self.current_length:
                self.current_length = new_length
                print(f"  📈 Adaptive history: increased to {self.current_length}")
    
    def is_ready(self):
        """Check if buffer has sufficient samples"""
        return len(self.buffer) >= self.current_length
    
    def clear(self):
        """Clear buffer and reset length"""
        self.buffer.clear()
        self.recent_errors.clear()
        self.current_length = (self.min_length + self.max_length) // 2
    
    def __repr__(self):
        return f"AdaptiveHistoryBuffer(length={self.current_length}, size={len(self.buffer)}, range=[{self.min_length},{self.max_length}])"
