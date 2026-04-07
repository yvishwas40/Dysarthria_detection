"""Dysarthria Detection - Active Learning Framework

A modular implementation of entropy-guided active learning for dysarthria detection
using hybrid acoustic and deep self-supervised features.

Main modules:
- data_loader: Dataset loading and preprocessing
- feature_extractor: Feature extraction (acoustic + wav2vec2)
- models: Classifier implementations
- active_learning: Active learning loop
- uncertainty: Uncertainty sampling strategies
- evaluation: Metrics and evaluation functions
- utils: Helper utilities
"""

__version__ = "2.0.0"
__author__ = "Vishwas Yeleshwaram, Sanjay Sayam, Y C A Padmanabha Reddy, Viswanath Pulabaigari"

from . import data_loader
from . import feature_extractor
from . import models
from . import active_learning
from . import uncertainty
from . import evaluation
from . import utils

__all__ = [
    'data_loader',
    'feature_extractor',
    'models',
    'active_learning',
    'uncertainty',
    'evaluation',
    'utils'
]
