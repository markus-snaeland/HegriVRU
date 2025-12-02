"""
HegriVRU Training Module

Neural hologram training using manifold distillation.
Implements SIREN-based neural hologram H_θ that learns from oracle.
"""

from .oracle_training import train_neural_hologram, NeuralHologram

__all__ = ['train_neural_hologram', 'NeuralHologram']
