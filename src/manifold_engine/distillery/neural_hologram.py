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


class NeuralRayTransfer3D(nn.Module):
    """
    Neural Ray Transfer Field (NRTF) with Full Wave State.
    
    Learns the mapping: Wave_in (10D) -> Wave_out (12D)
    
    Input: (x, y, z, dir_x, dir_y, dir_z, wavelength, pol_x, pol_y, pol_z) - 10D
    Output: (out_x, out_y, out_z, out_dir_x, out_dir_y, out_dir_z, delta_omega, 
             out_pol_x, out_pol_y, out_pol_z, delta_opl, amplitude_factor) - 12D
    
    Uses SIREN architecture to capture high-frequency optical manifolds.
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
        self.omega_0 = omega_0
        
        layers = []
        
        # Input: 10D
        layers.append(SirenLayer(
            in_features=10,
            out_features=hidden_dim,
            omega_0=omega_0,
            is_first=True
        ))
        
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(
                in_features=hidden_dim,
                out_features=hidden_dim,
                omega_0=omega_0
            ))
            
        # Output: 12D
        layers.append(SirenLayer(
            in_features=hidden_dim,
            out_features=12,
            omega_0=omega_0,
            is_last=True
        ))
        
        self.network = nn.Sequential(*layers)
        
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor,
        polarizations: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict exit wave state.
        
        Returns:
            pred_origins: [N, 3]
            pred_directions: [N, 3]
            pred_omega: [N, 1]
            pred_polarization: [N, 3]
            pred_opl: [N, 1]
            pred_amplitude: [N, 1]
        """
        if polarizations is None:
            polarizations = torch.zeros_like(positions) # Default to zero if not provided
            
        x = torch.cat([positions, directions, wavelengths, polarizations], dim=1)
        out = self.network(x)
        
        # Split output
        pred_origins = out[:, :3]
        pred_dirs = out[:, 3:6]
        pred_omega = out[:, 6:7]
        pred_pol = out[:, 7:10]
        pred_opl = out[:, 10:11]
        pred_amp = out[:, 11:12]
        
        # Apply physical constraints
        pred_omega = torch.nn.functional.softplus(pred_omega) # Divergence > 0
        pred_opl = torch.nn.functional.softplus(pred_opl)     # OPL > 0
        pred_amp = torch.sigmoid(pred_amp)                    # Amplitude in [0, 1]
        
        # Normalize direction
        pred_dirs = pred_dirs / (torch.norm(pred_dirs, dim=1, keepdim=True) + 1e-8)
        
        # Normalize polarization
        pred_pol = pred_pol / (torch.norm(pred_pol, dim=1, keepdim=True) + 1e-8)
        
        return pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp


class HopfieldLayer(nn.Module):
    """
    Continuous Hopfield / Associative Memory Layer.
    
    Stores key-value pairs in a latent space.
    Query is derived from input latent.
    Output is weighted sum of values based on attention/energy.
    
    Energy: E = beta * Q @ K.T
    Weights: softmax(E)
    Output: Weights @ V
    """
    def __init__(self, dim: int, num_patterns: int = 512, beta: float = 1.0):
        super().__init__()
        self.dim = dim
        self.num_patterns = num_patterns
        self.beta = beta
        
        # Learnable Keys and Values
        self.keys = nn.Parameter(torch.randn(num_patterns, dim) * 0.02)
        self.values = nn.Parameter(torch.randn(num_patterns, dim) * 0.02)
        
        # Query projection (optional, can be identity)
        self.query_proj = nn.Linear(dim, dim)
        
    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        # x: [Batch, Dim]
        
        # Generate Query
        q = self.query_proj(x) # [Batch, Dim]
        
        # Compute Energy / Attention Scores
        # [Batch, Dim] @ [Dim, NumPatterns] -> [Batch, NumPatterns]
        energy = self.beta * torch.matmul(q, self.keys.T)
        
        # Softmax
        attn = torch.softmax(energy, dim=1)
        
        # Retrieve Values
        # [Batch, NumPatterns] @ [NumPatterns, Dim] -> [Batch, Dim]
        out = torch.matmul(attn, self.values)
        
        if return_attn:
            return out, attn
        return out


class HopfieldRayTransfer3D(nn.Module):
    """
    3DNeuro + Hopfield Hybrid Architecture.
    
    1. SIREN Trunk (Encoder): Encodes 10D input wave state into latent 'quantum vibes'.
    2. Hopfield Layer: Associative memory that handles routing jumps and multi-modal paths.
       - Key: Heavily biased by spatial position (wormhole entry).
       - Value: Latent exit state.
    3. SIREN Head (Decoder): Decodes latent exit state to 12D physical output.
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers_trunk: int = 4,
        num_layers_head: int = 3,
        num_patterns: int = 1024,
        omega_0: float = 30.0
    ):
        super().__init__()
        
        # --- 1. SIREN Trunk (Encoder) ---
        trunk_layers = []
        # Input: 10D (Pos, Dir, Wave, Pol)
        trunk_layers.append(SirenLayer(10, hidden_dim, omega_0=omega_0, is_first=True))
        for _ in range(num_layers_trunk - 1):
            trunk_layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))
        self.trunk = nn.Sequential(*trunk_layers)
        
        # --- 2. Hopfield Associative Memory ---
        self.hopfield = HopfieldLayer(hidden_dim, num_patterns=num_patterns)
        
        # --- 3. SIREN Head (Decoder) ---
        head_layers = []
        for _ in range(num_layers_head - 1):
            head_layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))
        # Output: 12D
        head_layers.append(SirenLayer(hidden_dim, 12, omega_0=omega_0, is_last=True))
        self.head = nn.Sequential(*head_layers)
        
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor,
        polarizations: Optional[torch.Tensor] = None,
        return_attn: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        
        if polarizations is None:
            polarizations = torch.zeros_like(positions)
            
        # 1. Encode Input Wave State
        x_in = torch.cat([positions, directions, wavelengths, polarizations], dim=1)
        latent_in = self.trunk(x_in)
        
        # 2. Hopfield Routing (Wormhole)
        # The Hopfield layer uses the latent state (which contains position info) as the query
        # to find the matching "exit" latent state.
        # We add a residual connection to allow smooth pass-through of simple features
        if return_attn:
            latent_memory, attn = self.hopfield(latent_in, return_attn=True)
        else:
            latent_memory = self.hopfield(latent_in)
            
        latent_out = latent_in + latent_memory
        
        # 3. Decode Output Wave State
        out = self.head(latent_out)
        
        # Split output
        pred_origins = out[:, :3]
        pred_dirs = out[:, 3:6]
        pred_omega = out[:, 6:7]
        pred_pol = out[:, 7:10]
        pred_opl = out[:, 10:11]
        pred_amp = out[:, 11:12]
        
        # Apply physical constraints
        pred_omega = torch.nn.functional.softplus(pred_omega)
        pred_opl = torch.nn.functional.softplus(pred_opl)
        pred_amp = torch.sigmoid(pred_amp)
        
        # Normalize vectors
        pred_dirs = pred_dirs / (torch.norm(pred_dirs, dim=1, keepdim=True) + 1e-8)
        pred_pol = pred_pol / (torch.norm(pred_pol, dim=1, keepdim=True) + 1e-8)
        
        if return_attn:
            return pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp, attn
            
        return pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp
    
    def analyze_wormholes(self) -> Dict[str, torch.Tensor]:
        """
        Pre-compute the physical exit properties of all wormholes (Hopfield patterns).
        This allows the 'Front Sirens' to know where they are pointing.
        
        Returns:
            Dict containing 'positions', 'directions', 'amplitudes' of all 1024 patterns.
        """
        # The 'Values' in the Hopfield layer represent the latent exit states
        # We can decode them directly to see what they represent physically
        latent_values = self.hopfield.values # [NumPatterns, Dim]
        
        # Decode
        with torch.no_grad():
            out = self.head(latent_values)
            
        # Split output
        pred_origins = out[:, :3]
        pred_dirs = out[:, 3:6]
        pred_omega = out[:, 6:7]
        pred_pol = out[:, 7:10]
        pred_opl = out[:, 10:11]
        pred_amp = out[:, 11:12]
        
        # Normalize
        pred_dirs = pred_dirs / (torch.norm(pred_dirs, dim=1, keepdim=True) + 1e-8)
        pred_amp = torch.sigmoid(pred_amp)
        
        return {
            "positions": pred_origins,
            "directions": pred_dirs,
            "amplitudes": pred_amp
        }
