"""
Models Module

Neural network architectures for the Online MoE framework:
- Masked Causal VAE-TCN: Main architecture with multi-mask mechanism
- Koopman Predictor: Koopman operator for temporal prediction
"""

# Note: These imports require copying files from parent directory
# See SETUP_INSTRUCTIONS.md for details

try:
    from .masked_causal_vae_tcn import (
        MaskedCausalVAE_TCN,
        MaskedTCNEncoder,
        AttentionOverMasks
    )
    __all__ = ['MaskedCausalVAE_TCN', 'MaskedTCNEncoder', 'AttentionOverMasks']
except ImportError:
    print("Warning: Could not import model files.")
    print("Please copy required files from parent directory.")
    print("See SETUP_INSTRUCTIONS.md for details.")
    __all__ = []
