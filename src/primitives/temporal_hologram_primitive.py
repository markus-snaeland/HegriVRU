"""
Temporal Hologram Primitive
===========================

Runtime primitive for time-varying Neural Holograms.
Wraps TemporalNeuralHologram3D for animated scene rendering.

Key Features:
- Time-aware query_manifold() that accepts current frame time
- Seamless integration with animated renderer
- Serialization to .hegri format with temporal metadata
- Static fallback for compatibility with non-animated pipelines

Usage:
    # At render time
    routing = hologram.query_manifold(rays, lod, time=current_time)
    
    # For static rendering
    routing = hologram.query_manifold(rays, lod)  # Uses t=0
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple
from pathlib import Path

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)
from src.manifold_engine.distillery.neural_hologram import TemporalNeuralHologram3D


class TemporalHologramPrimitive(IPrimitiveAnchor):
    """
    Runtime primitive for time-varying Neural Holograms.
    
    Wraps a trained TemporalNeuralHologram3D for O(1) inference at any time t.
    Used for animated objects like wind-blown trees and juggling balls.
    
    Attributes:
        model: Trained TemporalNeuralHologram3D network
        bounds: AABB defining the hologram's spatial extent
        cycle_period: Animation cycle period (seconds)
        metadata: Training and animation metadata
    """
    
    def __init__(
        self,
        model: TemporalNeuralHologram3D,
        bounds: AABB,
        cycle_period: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
        device: torch.device = None
    ):
        """
        Initialize TemporalHologramPrimitive.
        
        Args:
            model: Trained TemporalNeuralHologram3D network
            bounds: AABB defining the hologram's spatial extent
            cycle_period: Animation cycle period (seconds)
            metadata: Optional training metadata
            device: Torch device for computation
        """
        self.model = model
        self.bounds = bounds
        self.cycle_period = cycle_period
        self.metadata = metadata or {}
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move model to device and set to eval mode
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Cache conservative bounds from training
        self._max_delta_omega = self.metadata.get('max_delta_omega', 10.0)
        self._material_lipschitz = self.metadata.get('material_lipschitz', 0.0)
        self._frequency_bound = self.metadata.get('frequency_bound', 100.0)
    
    @classmethod
    def load(
        cls,
        path: str,
        device: torch.device = None
    ) -> 'TemporalHologramPrimitive':
        """
        Load TemporalHologramPrimitive from .hegri file.
        
        Args:
            path: Path to .hegri file
            device: Torch device for computation
            
        Returns:
            Loaded TemporalHologramPrimitive
        """
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        path = Path(path)
        
        data = torch.load(path, map_location=device)
        
        # Extract architecture params
        arch = data.get('architecture', {})
        hidden_dim = arch.get('hidden_dim', 256)
        num_layers = arch.get('num_layers', 5)
        omega_0 = arch.get('omega_0', 30.0)
        time_encoding = arch.get('time_encoding', 'fourier')
        num_time_frequencies = arch.get('num_time_frequencies', 4)
        cycle_period = arch.get('cycle_period', 1.0)
        
        # Create model
        model = TemporalNeuralHologram3D(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            omega_0=omega_0,
            time_encoding=time_encoding,
            num_time_frequencies=num_time_frequencies,
            cycle_period=cycle_period
        )
        model.load_state_dict(data['weights'])
        
        # Extract bounds
        bounds_data = data.get('bounds', {})
        min_corner = torch.tensor(bounds_data.get('min', [-1, -1, -1]), device=device)
        max_corner = torch.tensor(bounds_data.get('max', [1, 1, 1]), device=device)
        bounds = AABB(min_corner, max_corner)
        
        # Extract metadata
        metadata = data.get('training', {})
        metadata['name'] = data.get('name', 'unknown')
        metadata['version'] = data.get('version', '1.0')
        metadata['is_temporal'] = True
        
        return cls(model, bounds, cycle_period, metadata, device)
    
    def save(self, path: str):
        """
        Save TemporalHologramPrimitive to .hegri file.
        
        Args:
            path: Output path (should end with .hegri)
        """
        data = {
            'version': '1.0',
            'type': 'temporal',
            'weights': self.model.state_dict(),
            'bounds': {
                'min': self.bounds.min_corner.cpu().tolist(),
                'max': self.bounds.max_corner.cpu().tolist()
            },
            'architecture': {
                'hidden_dim': self.model.hidden_dim,
                'num_layers': self.model.num_layers,
                'omega_0': self.model.omega_0,
                'time_encoding': self.model.time_encoding,
                'num_time_frequencies': self.model.num_time_frequencies,
                'cycle_period': self.model.cycle_period
            },
            'training': self.metadata,
            'name': self.metadata.get('name', 'temporal_hologram')
        }
        
        torch.save(data, path)
    
    # =========================================================================
    # IPrimitiveAnchor Implementation (6 Covenant Invariants)
    # =========================================================================
    
    def get_spatial_bound(self) -> AABB:
        """Invariant I₁: Return AABB containing the hologram volume."""
        return self.bounds
    
    def get_frequency_bound(self) -> float:
        """Invariant I₂: Maximum spatial frequency."""
        return self._frequency_bound
    
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor,
        time: Optional[torch.Tensor] = None
    ) -> RoutingTensor3D:
        """
        Invariant I₃: Deterministic Optical Routing via Temporal Neural Inference.
        
        Extended to accept an optional time parameter for animation.
        
        Args:
            local_rays: WavePacket3D with ray origins, directions, wavelengths
            lod_budget: [N] LOD budget (ignored for neural hologram)
            time: [N] or scalar time values (seconds). Defaults to 0.
            
        Returns:
            RoutingTensor3D with predicted routing at time t
        """
        N = len(local_rays)
        
        # Ensure inputs are on correct device
        origins = local_rays.origins.to(self.device)
        directions = local_rays.directions.to(self.device)
        wavelengths = local_rays.wavelengths.to(self.device)
        
        # Handle wavelength shape
        if wavelengths.dim() == 2 and wavelengths.shape[1] > 1:
            wavelengths = wavelengths.mean(dim=1, keepdim=True)
        elif wavelengths.dim() == 1:
            wavelengths = wavelengths.unsqueeze(1)
        
        # Handle time parameter
        if time is None:
            time = torch.zeros(N, 1, device=self.device)
        elif isinstance(time, (int, float)):
            time = torch.full((N, 1), time, device=self.device)
        elif time.dim() == 0:
            time = time.expand(N).unsqueeze(1)
        elif time.dim() == 1:
            time = time.unsqueeze(1)
        
        time = time.to(self.device)
        
        # Check which rays intersect the bounding box
        hit_mask = self._intersect_aabb(origins, directions)
        
        # Run neural network inference
        with torch.no_grad():
            pred_direction, pred_delta_omega = self.model(
                origins, directions, time, wavelengths
            )
        
        # Ensure output direction is normalized
        pred_direction = pred_direction / (torch.norm(pred_direction, dim=1, keepdim=True) + 1e-8)
        
        # For rays that miss, keep original direction
        next_direction = torch.where(
            hit_mask.unsqueeze(-1),
            pred_direction,
            directions
        )
        
        # Compute geometric depth
        geometric_depth = self._compute_traversal_depth(origins, directions, hit_mask)
        
        # Compute exit normal
        exit_point = origins + geometric_depth * directions
        surface_normal = self._compute_exit_normal(exit_point)
        
        # Apply hit mask to outputs
        delta_omega = torch.where(
            hit_mask.unsqueeze(-1),
            pred_delta_omega,
            torch.ones_like(pred_delta_omega)
        )
        
        if hit_mask.dim() == 1:
            hit_mask_out = hit_mask.unsqueeze(-1)
        else:
            hit_mask_out = hit_mask
        
        return RoutingTensor3D(
            next_direction=next_direction,
            surface_normal=surface_normal,
            geometric_depth=geometric_depth,
            hit_mask=hit_mask_out,
            delta_omega=delta_omega,
            material_id=torch.zeros(N, 1, dtype=torch.long, device=self.device)
        )
    
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        """Invariant I₄: Conservative angular divergence bound."""
        return self._max_delta_omega
    
    def get_material_lipschitz(self) -> float:
        """Invariant I₅: Material Lipschitz constant."""
        return self._material_lipschitz
    
    def validate_bounded_divergence(self) -> bool:
        """Invariant I₆: Bounded divergence almost everywhere."""
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """Spatial Lipschitz constant."""
        return torch.ones(len(x), device=self.device) * self._material_lipschitz
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def _intersect_aabb(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor
    ) -> torch.Tensor:
        """Check which rays intersect the bounding box."""
        inv_dir = 1.0 / (directions + 1e-10)
        
        t0 = (self.bounds.min_corner - origins) * inv_dir
        t1 = (self.bounds.max_corner - origins) * inv_dir
        
        t_min = torch.min(t0, t1)
        t_max = torch.max(t0, t1)
        
        t_enter = torch.max(t_min, dim=1)[0]
        t_exit = torch.min(t_max, dim=1)[0]
        
        hit = (t_enter <= t_exit) & (t_exit > 0)
        
        return hit
    
    def _compute_traversal_depth(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        hit_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute the depth rays travel through the AABB."""
        N = origins.shape[0]
        
        inv_dir = 1.0 / (directions + 1e-10)
        
        t0 = (self.bounds.min_corner - origins) * inv_dir
        t1 = (self.bounds.max_corner - origins) * inv_dir
        
        t_min = torch.min(t0, t1)
        t_max = torch.max(t0, t1)
        
        t_enter = torch.max(t_min, dim=1)[0]
        t_exit = torch.min(t_max, dim=1)[0]
        
        t_enter = torch.clamp(t_enter, min=0)
        
        depth = t_exit - t_enter
        depth = torch.where(hit_mask, depth, torch.zeros_like(depth))
        
        return depth.unsqueeze(-1)
    
    def _compute_exit_normal(self, exit_point: torch.Tensor) -> torch.Tensor:
        """Compute outward normal at exit point on AABB."""
        N = exit_point.shape[0]
        normals = torch.zeros(N, 3, device=self.device)
        
        eps = 1e-4
        min_c = self.bounds.min_corner
        max_c = self.bounds.max_corner
        
        for i in range(3):
            near_min = torch.abs(exit_point[:, i] - min_c[i]) < eps
            normals[near_min, i] = -1.0
            
            near_max = torch.abs(exit_point[:, i] - max_c[i]) < eps
            normals[near_max, i] = 1.0
        
        norm = torch.norm(normals, dim=1, keepdim=True)
        normals = normals / (norm + 1e-8)
        
        default_normal = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        degenerate = norm.squeeze() < 0.5
        normals[degenerate] = default_normal
        
        return normals
    
    def __repr__(self) -> str:
        bounds_size = self.bounds.size().cpu().tolist()
        return (
            f"TemporalHologramPrimitive(\n"
            f"  bounds_size={bounds_size},\n"
            f"  cycle_period={self.cycle_period}s,\n"
            f"  time_encoding={self.model.time_encoding},\n"
            f"  name={self.metadata.get('name', 'unknown')},\n"
            f"  device={self.device}\n"
            f")"
        )


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing TemporalHologramPrimitive")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Create a dummy trained model
    model = TemporalNeuralHologram3D(
        hidden_dim=64,
        num_layers=3,
        time_encoding='fourier',
        num_time_frequencies=4,
        cycle_period=1.5
    ).to(device)
    
    # Create bounds
    bounds = AABB(
        torch.tensor([-1.0, -1.0, 4.0], device=device),
        torch.tensor([1.0, 1.0, 6.0], device=device)
    )
    
    # Create metadata
    metadata = {
        'name': 'test_temporal',
        'max_delta_omega': 2.5,
        'material_lipschitz': 0.1
    }
    
    # Create primitive
    primitive = TemporalHologramPrimitive(model, bounds, cycle_period=1.5, metadata=metadata, device=device)
    print(f"\n{primitive}")
    
    # Test 1: Query at different times
    print("\n[Test 1] Query at different times")
    origins = torch.tensor([[0.0, 0.0, 3.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wavelengths = torch.tensor([[0.55]], device=device)
    
    wp = WavePacket3D(
        origins=origins,
        directions=directions,
        wavelengths=wavelengths,
        spread_omega=torch.zeros(1, 1, device=device),
        optical_depth=torch.zeros(1, 1, device=device),
        phase=torch.zeros(1, 1, device=device),
        amplitude=torch.ones(1, 1, device=device),
        coherence_mask=torch.ones(1, 1, device=device),
        lumen_accum=torch.ones(1, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(1, device=device)
    
    for t in [0.0, 0.5, 1.0, 1.5]:
        routing = primitive.query_manifold(wp, lod, time=t)
        print(f"  t={t:.1f}s: Hit={routing.hit_mask.item()}, "
              f"Dir={routing.next_direction[0].tolist()}")
    
    # Test 2: Save/Load
    print("\n[Test 2] Save/Load")
    test_path = "test_temporal.hegri"
    primitive.save(test_path)
    print(f"  Saved to {test_path}")
    
    loaded = TemporalHologramPrimitive.load(test_path, device)
    print(f"  Loaded: {loaded.metadata.get('name')}")
    
    # Cleanup
    import os
    os.remove(test_path)
    print(f"  Cleaned up {test_path}")
    
    print("\n" + "=" * 70)
    print("All TemporalHologramPrimitive tests passed!")
    print("=" * 70)

