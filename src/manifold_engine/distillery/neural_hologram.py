"""
Neural Hologram (SIREN-based)
=============================

Implements the Neural Hologram student model that learns to mimic the
Physics Oracle's routing behavior.

References:
- poc.py: Original SIREN implementation
- HOLOGRAPHIC DISTILLATION VIA CONTRIBUTION MANIFOLDS.md
"""

import torch
import torch.nn as nn
import numpy as np
import math
from typing import Dict, Optional, Tuple

class SirenLayer(nn.Module):
    """
    Single SIREN layer with sinusoidal activation.
    
    SIREN uses sin(ω₀ * Wx + b) activation for implicit neural representations.
    Enables learning high-frequency details without positional encoding.
    
    Reference: Sitzmann et al. "Implicit Neural Representations with
               Periodic Activation Functions" NeurIPS 2020
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega_0: float = 30.0,
        is_first: bool = False,
        is_last: bool = False
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.is_last = is_last
        
        self.linear = nn.Linear(in_features, out_features)
        
        # Initialize weights according to SIREN paper
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / in_features, 1 / in_features)
            else:
                self.linear.weight.uniform_(
                    -math.sqrt(6 / in_features) / omega_0,
                    math.sqrt(6 / in_features) / omega_0
                )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.is_last:
            return out  # No activation on final layer
        return torch.sin(self.omega_0 * out)


class NeuralHologram(nn.Module):
    """
    Neural Hologram H_θ: Learns oracle behavior via SIREN architecture.
    
    Input: (x, y, dir_x, dir_y, wavelength) - 5D
    Output: (out_dir_x, out_dir_y, delta_omega) - 3D
    
    The hologram learns the routing function:
        H_θ: (position, direction, wavelength) → (next_direction, delta_omega)
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        omega_0: float = 30.0
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Build SIREN network
        layers = []
        
        # First layer: 5D input → hidden
        layers.append(SirenLayer(
            in_features=5,
            out_features=hidden_dim,
            omega_0=omega_0,
            is_first=True
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(
                in_features=hidden_dim,
                out_features=hidden_dim,
                omega_0=omega_0
            ))
        
        # Final layer: hidden → 3D output
        layers.append(SirenLayer(
            in_features=hidden_dim,
            out_features=3,
            omega_0=omega_0,
            is_last=True
        ))
        
        self.network = nn.Sequential(*layers)
    
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query neural hologram for routing.
        
        Args:
            positions: [N, 2] - (x, y) positions
            directions: [N, 2] - (dir_x, dir_y) incident directions
            wavelengths: [N, 1] - wavelengths
            
        Returns:
            next_directions: [N, 2] - outgoing directions (normalized)
            delta_omega: [N, 1] - beam divergence
        """
        # Concatenate inputs
        x = torch.cat([positions, directions, wavelengths], dim=1)  # [N, 5]
        
        # Forward pass
        out = self.network(x)  # [N, 3]
        
        # Split outputs
        next_dir = out[:, :2]  # [N, 2]
        delta_omega = out[:, 2:3]  # [N, 1]
        
        # Normalize output direction
        next_dir = next_dir / (next_dir.norm(dim=1, keepdim=True) + 1e-8)
        
        return next_dir, delta_omega


class NeuralHologram3D(nn.Module):
    """
    3D Neural Hologram H_θ.

    Input: (x, y, z, dir_x, dir_y, dir_z, wavelength) - 7D
    Output: (out_dir_x, out_dir_y, out_dir_z, delta_omega) - 4D
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        omega_0: float = 30.0
    ):
        super().__init__()
        
        # Store architecture params for serialization
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.omega_0 = omega_0
        
        # Build SIREN network
        layers = []
        
        # First layer: 7D input → hidden
        layers.append(SirenLayer(
            in_features=7,
            out_features=hidden_dim,
            omega_0=omega_0,
            is_first=True
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(
                in_features=hidden_dim,
                out_features=hidden_dim,
                omega_0=omega_0
            ))
        
        # Final layer: hidden → 4D output
        layers.append(SirenLayer(
            in_features=hidden_dim,
            out_features=4,
            omega_0=omega_0,
            is_last=True
        ))
        
        self.network = nn.Sequential(*layers)
    
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query 3D neural hologram for routing.
        
        Args:
            positions: [N, 3]
            directions: [N, 3]
            wavelengths: [N, 1]
            
        Returns:
            next_directions: [N, 3]
            delta_omega: [N, 1]
        """
        # Concatenate inputs
        x = torch.cat([positions, directions, wavelengths], dim=1)  # [N, 7]
        
        # Forward pass
        out = self.network(x)  # [N, 4]
        
        # Split outputs
        next_dir = out[:, :3]  # [N, 3]
        delta_omega = out[:, 3:4]  # [N, 1]
        
        # Normalize output direction
        next_dir = next_dir / (next_dir.norm(dim=1, keepdim=True) + 1e-8)
        
        return next_dir, delta_omega

