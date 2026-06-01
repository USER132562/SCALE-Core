"""
Online Multi-Expert (MoE) Anomaly Detection Framework

A modular framework for time series anomaly detection with:
- Multi-mask anti-contamination mechanism
- Adaptive expert creation based on domain drift detection
- Koopman operator for temporal prediction
"""

__version__ = "1.0.0"
__author__ = "Your Name"

# Make submodules easily accessible
from . import core
from . import models
from . import utils
from . import visualization

__all__ = ['core', 'models', 'utils', 'visualization']
