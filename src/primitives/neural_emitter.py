"""
Neural Emitter Primitive
========================

A Neural Hologram that acts as a light source.
Implements IHologram.illuminate() via a trained SIREN network.

Learns the Forward Emission Field:
    E(x) -> (Intensity, Color, Incident_Direction)

Where 'x' is a point in the scene, and the output describes the light
arriving at 'x' from this emitter.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any
from pathlib import Path

from src.core.contracts import IHologram, IPrimitiveAnchor
from src.manifold_engine.core.data_structures import IlluminationResult, AABB, WavePacket3D, RoutingTensor3D
from src.manifold_engine.distillery.neural_hologram import SirenLayer

class EmitterNetwork(nn.Module):
    """
    SIREN network for volumetric emission field.
    Input: (x, y, z) [N, 3]
    Output: (Intensity, R, G, B, dx, dy, dz) [N, 7]
    """
    def __init__(self, hidden_dim: int = 128, num_layers: int = 4, omega_0: float = 30.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.omega_0 = omega_0
        
        layers = []
        # Input: 3 (Pos)
        layers.append(SirenLayer(3, hidden_dim, omega_0=omega_0, is_first=True))
        
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))
            
        # Output: 7 (Intensity, RGB, Direction)
        layers.append(SirenLayer(hidden_dim, 7, omega_0=omega_0, is_last=True))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class NeuralEmitter(IHologram, IPrimitiveAnchor):
    """
    Runtime wrapper for a trained Emitter Network.
    """
    def __init__(
        self,
        network: EmitterNetwork,
        bounds: AABB,
        metadata: Dict[str, Any] = None,
        device: torch.device = None
    ):
        self.network = network
        self.bounds = bounds
        self.metadata = metadata or {}
        self.device = device or torch.device('cpu')
        self.network.to(self.device)
        self.network.eval() # Inference mode by default
        
    def illuminate(self, target_points: torch.Tensor) -> IlluminationResult:
        """
        Query the emitter for light reaching target_points.
        """
        if target_points.device != self.device:
            target_points = target_points.to(self.device)
            
        with torch.no_grad():
            out = self.network(target_points)
            
        # Unpack output [N, 7]
        # 0: Intensity (ReLU to ensure positive)
        # 1-3: RGB (Sigmoid/ReLU to ensure positive)
        # 4-6: Direction (Normalize)
        
        raw_intensity = out[:, 0:1]
        raw_color = out[:, 1:4]
        raw_dir = out[:, 4:7]
        
        # Activation functions for physical validity
        intensity = torch.nn.functional.softplus(raw_intensity) # Softplus for smooth positivity
        color = torch.sigmoid(raw_color) # [0, 1] for color
        
        # Direction normalization
        direction = raw_dir / (torch.norm(raw_dir, dim=1, keepdim=True) + 1e-8)
        
        return IlluminationResult(
            intensity=intensity,
            color=color,
            incident_direction=direction
        )

    # --- IPrimitiveAnchor Implementation (Stub for compatibility) ---
    # Emitters are primarily queried via illuminate(), but might need to exist in BVH
    
    def get_spatial_bound(self) -> AABB:
        return self.bounds
        
    def get_frequency_bound(self) -> float:
        return 100.0 # Placeholder
        
    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        # Emitters might occlude other things? 
        # Or strictly additive?
        # For now, assume they are "phantom" lights that don't block rays unless they have geometry.
        # If this primitive represents the GLASS casing, it should handle routing too.
        # But here we separate "Emitter Function" from "Geometry".
        # Let's assume NeuralEmitter is pure light source.
        # Return "pass through"
        N = local_rays.origins.shape[0]
        return RoutingTensor3D(
            next_direction=local_rays.directions,
            surface_normal=torch.zeros_like(local_rays.directions),
            geometric_depth=torch.zeros(N, 1, device=self.device),
            hit_mask=torch.zeros(N, 1, dtype=torch.bool, device=self.device),
            delta_omega=torch.ones(N, 1, device=self.device),
            material_id=torch.zeros(N, 1, dtype=torch.long, device=self.device)
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1.0

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return True

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], device=self.device)

    # --- Serialization ---
    
    def save(self, path: str):
        data = {
            'state_dict': self.network.state_dict(),
            'config': {
                'hidden_dim': self.network.hidden_dim,
                'num_layers': self.network.num_layers,
                'omega_0': self.network.omega_0
            },
            'bounds': {
                'min': self.bounds.min_corner.cpu().tolist(),
                'max': self.bounds.max_corner.cpu().tolist()
            },
            'metadata': self.metadata
        }
        torch.save(data, path)
        
    @classmethod
    def load(cls, path: str, device: torch.device = None) -> 'NeuralEmitter':
        data = torch.load(path, map_location=device)
        config = data['config']
        
        network = EmitterNetwork(**config)
        network.load_state_dict(data['state_dict'])
        
        bounds = AABB(
            torch.tensor(data['bounds']['min'], device=device),
            torch.tensor(data['bounds']['max'], device=device)
        )
        
        return cls(network, bounds, data.get('metadata'), device)

    # Placeholder for Reflector interface (Emitters don't reflect in this model, 
    # or separate ReflectiveHologram handles the glass surface)
    def transfer(self, incident_light: IlluminationResult, view_direction: torch.Tensor) -> torch.Tensor:
        return torch.zeros(incident_light.intensity.shape[0], 3, device=self.device)

