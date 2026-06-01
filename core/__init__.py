"""
Online MoE Framework - Core Module

This module contains the core components of the Online Multi-Expert (MoE) 
Time Series Anomaly Detection Framework.
"""

from .masked_style_expert import MaskedStyleExpert
from .online_moe_detector import OnlineMoEDetector

# Add online methods to OnlineMoEDetector
from ._online_methods import add_online_methods_to_detector
add_online_methods_to_detector(OnlineMoEDetector)

# Add expert similarity evaluation methods
from ._expert_similarity_methods import bind_expert_similarity_methods
bind_expert_similarity_methods(OnlineMoEDetector)

__all__ = ['MaskedStyleExpert', 'OnlineMoEDetector']
