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


class TemporalNeuralHologram3D(nn.Module):
    """
    Time-conditioned 3D Neural Hologram for animated scenes.
    
    Extends NeuralHologram3D with a time parameter, enabling the network
    to learn time-varying optical properties (e.g., wind-blown trees,
    juggling balls, moving objects).
    
    Input: (x, y, z, dir_x, dir_y, dir_z, time, wavelength) - 8D
    Output: (out_dir_x, out_dir_y, out_dir_z, delta_omega) - 4D
    
    Time Encoding Options:
    - 'direct': Direct concatenation of time value
    - 'fourier': Fourier features sin/cos encoding for better periodicity
    - 'learned': Learned embedding (for discrete keyframes)
    
    The network learns: H_θ(x, d, t, λ) → (d', δΩ)
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        omega_0: float = 30.0,
        time_encoding: str = 'fourier',
        num_time_frequencies: int = 4,
        cycle_period: float = 1.0
    ):
        """
        Initialize temporal neural hologram.
        
        Args:
            hidden_dim: Hidden layer dimension
            num_layers: Number of SIREN layers
            omega_0: SIREN frequency parameter
            time_encoding: 'direct', 'fourier', or 'learned'
            num_time_frequencies: Number of Fourier frequencies for time
            cycle_period: Period for cyclic time encoding (seconds)
        """
        super().__init__()
        
        # Store architecture params
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.omega_0 = omega_0
        self.time_encoding = time_encoding
        self.num_time_frequencies = num_time_frequencies
        self.cycle_period = cycle_period
        
        # Calculate input dimension based on time encoding
        # Base: position (3) + direction (3) + wavelength (1) = 7
        base_dim = 7
        
        if time_encoding == 'direct':
            # Just append time as-is
            self.time_dim = 1
        elif time_encoding == 'fourier':
            # sin/cos pairs for each frequency
            self.time_dim = num_time_frequencies * 2
        elif time_encoding == 'learned':
            # Learned embedding
            self.time_dim = hidden_dim // 4
            self.time_embedding = nn.Sequential(
                nn.Linear(1, self.time_dim),
                nn.SiLU(),
                nn.Linear(self.time_dim, self.time_dim)
            )
        else:
            raise ValueError(f"Unknown time encoding: {time_encoding}")
        
        input_dim = base_dim + self.time_dim
        
        # Build SIREN network
        layers = []
        
        # First layer
        layers.append(SirenLayer(
            in_features=input_dim,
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
        
        # Precompute Fourier frequencies
        if time_encoding == 'fourier':
            # Frequencies: 1, 2, 4, 8, ... (powers of 2)
            # Scaled to cycle_period
            freqs = 2.0 ** torch.arange(num_time_frequencies).float()
            self.register_buffer('time_frequencies', freqs * 2 * math.pi / cycle_period)
    
    def encode_time(self, time: torch.Tensor) -> torch.Tensor:
        """
        Encode time value for network input.
        
        Args:
            time: [N, 1] or [N] time values in seconds
        
        Returns:
            [N, time_dim] encoded time
        """
        if time.dim() == 1:
            time = time.unsqueeze(-1)
        
        if self.time_encoding == 'direct':
            # Normalize to [0, 1] within cycle
            return (time % self.cycle_period) / self.cycle_period
            
        elif self.time_encoding == 'fourier':
            # Fourier features: [sin(f1*t), cos(f1*t), sin(f2*t), cos(f2*t), ...]
            # time: [N, 1], frequencies: [num_freq]
            # Result: [N, num_freq * 2]
            
            # Broadcast: [N, 1] * [num_freq] -> [N, num_freq]
            angles = time * self.time_frequencies
            
            # Concatenate sin and cos
            sin_features = torch.sin(angles)
            cos_features = torch.cos(angles)
            
            return torch.cat([sin_features, cos_features], dim=-1)
            
        elif self.time_encoding == 'learned':
            return self.time_embedding(time)
        
        else:
            raise ValueError(f"Unknown time encoding: {self.time_encoding}")
    
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        time: torch.Tensor,
        wavelengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query temporal neural hologram for routing at a specific time.
        
        Args:
            positions: [N, 3] spatial positions
            directions: [N, 3] incident directions
            time: [N, 1] or [N] time values (seconds)
            wavelengths: [N, 1] wavelengths
            
        Returns:
            next_directions: [N, 3] outgoing directions (normalized)
            delta_omega: [N, 1] solid angle Jacobian
        """
        # Encode time
        time_encoded = self.encode_time(time)
        
        # Concatenate all inputs
        # Order: position, direction, time_encoded, wavelength
        x = torch.cat([positions, directions, time_encoded, wavelengths], dim=1)
        
        # Forward pass
        out = self.network(x)
        
        # Split outputs
        next_dir = out[:, :3]
        delta_omega = out[:, 3:4]
        
        # Normalize direction
        next_dir = next_dir / (next_dir.norm(dim=1, keepdim=True) + 1e-8)
        
        return next_dir, delta_omega
    
    def forward_static(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query at t=0 for static compatibility.
        
        Allows TemporalNeuralHologram3D to be used in static pipelines.
        """
        N = positions.shape[0]
        time = torch.zeros(N, 1, device=positions.device)
        return self.forward(positions, directions, time, wavelengths)
