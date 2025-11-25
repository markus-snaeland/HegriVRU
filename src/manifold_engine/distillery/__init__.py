"""
Holographic Distillation Module
================================

Implements the core contribution manifold distillation engine.
"""

from .engine import HolographicDistiller, DistillationConfig
from .neural_hologram import NeuralHologram

__all__ = ['HolographicDistiller', 'DistillationConfig', 'NeuralHologram']
