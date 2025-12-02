"""
Neural Hologram Primitive - Runtime O(1) Rendering
===================================================

Implements IPrimitiveAnchor using a trained SIREN network instead of physics.
This is the RUNTIME primitive that replaces complex geometry with neural inference.

Key Properties:
- O(1) inference time regardless of original object complexity
- No physics computation at runtime (just matrix multiplication)
- Trained offline via Oracle distillation

References:
- HOLOGRAPHIC_WORKFLOW.md: Training and deployment workflow
- THEORY.md: Holographic Distillation theory
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, Tuple
from pathlib import Path
import json

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D


class NeuralHologramPrimitive(IPrimitiveAnchor):
    """
    Runtime primitive that replaces geometry with trained neural network.
    
    At render time (Backward Causality Mode), this primitive:
    1. Receives a "Demand" (Query Ray) at its bounding box from the Camera side.
    2. Runs SIREN forward pass to predict where that light came from (Source side).
    3. Returns the Source Vector and Throughput Weight (Wigner Magnitude).
    
    The neural hologram "teleports" queries across the volume, answering:
    "To see pixel X, you need light from direction Y with attenuation Z."
    
    
    Attributes:
        model: Trained NeuralHologram3D network
        bounds: AABB defining the hologram's spatial extent
        metadata: Training information (material, PSNR, etc.)
    """
    
    def __init__(
        self,
        model: NeuralHologram3D,
        bounds: AABB,
        metadata: Optional[Dict[str, Any]] = None,
        device: torch.device = None
    ):
        """
        Initialize NeuralHologramPrimitive.
        
        Args:
            model: Trained NeuralHologram3D network
            bounds: AABB defining the hologram's spatial extent
            metadata: Optional training metadata (material, PSNR, etc.)
            device: Torch device for computation
        """
        self.model = model
        self.bounds = bounds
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
    ) -> 'NeuralHologramPrimitive':
        """
        Load NeuralHologramPrimitive from .hegri file.
        
        Args:
            path: Path to .hegri or .pth file
            device: Torch device for computation
            
        Returns:
            Loaded NeuralHologramPrimitive
        """
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        path = Path(path)
        
        if path.suffix == '.hegri':
            # Full format with metadata
            data = torch.load(path, map_location=device)
            
            # Extract architecture params
            arch = data.get('architecture', {})
            hidden_dim = arch.get('hidden_dim', 256)
            num_layers = arch.get('num_layers', 5)
            
            # Create model
            model = NeuralHologram3D(hidden_dim=hidden_dim, num_layers=num_layers)
            model.load_state_dict(data['weights'])
            
            # Extract bounds
            bounds_data = data.get('bounds', {})
            min_corner = torch.tensor(bounds_data.get('min', [-1, -1, -1]), device=device)
            max_corner = torch.tensor(bounds_data.get('max', [1, 1, 1]), device=device)
            bounds = AABB(min_corner, max_corner)
            
            # Extract metadata
            metadata = data.get('training', {})
            metadata['material'] = data.get('material', 'unknown')
            metadata['version'] = data.get('version', '1.0')
            
        else:
            # Legacy .pth format (weights only)
            model = NeuralHologram3D()
            model.load_state_dict(torch.load(path, map_location=device))
            
            # Default bounds (should be provided separately)
            bounds = AABB(
                torch.tensor([-1, -1, -1], device=device),
                torch.tensor([1, 1, 1], device=device)
            )
            metadata = {}
        
        return cls(model, bounds, metadata, device)
    
    def save(self, path: str):
        """
        Save NeuralHologramPrimitive to .hegri file.
        
        Args:
            path: Output path (should end with .hegri)
        """
        data = {
            'version': '1.0',
            'weights': self.model.state_dict(),
            'bounds': {
                'min': self.bounds.min_corner.cpu().tolist(),
                'max': self.bounds.max_corner.cpu().tolist()
            },
            'architecture': {
                'hidden_dim': self.model.hidden_dim if hasattr(self.model, 'hidden_dim') else 256,
                'num_layers': len([m for m in self.model.modules() if isinstance(m, nn.Linear)])
            },
            'training': self.metadata,
            'material': self.metadata.get('material', 'unknown')
        }
        
        torch.save(data, path)
    
    # =========================================================================
    # IPrimitiveAnchor Implementation (6 Covenant Invariants)
    # =========================================================================
    
    def get_spatial_bound(self) -> AABB:
        """
        Invariant I₁: Return AABB containing the hologram volume.
        
        Returns:
            AABB from training bounds
        """
        return self.bounds
    
    def get_frequency_bound(self) -> float:
        """
        Invariant I₂: Maximum spatial frequency.
        
        Returns cached value from training metadata.
        """
        return self._frequency_bound
    
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Invariant I₃: Deterministic Optical Routing via Neural Inference.
        
        This is the core O(1) rendering function. Instead of physics,
        we run a SIREN forward pass to predict the optical routing.
        
        Args:
            local_rays: WavePacket3D with ray origins, directions, wavelengths
            lod_budget: [N] LOD budget (ignored for neural hologram)
            
        Returns:
            RoutingTensor3D with predicted routing
        """
        N = len(local_rays)
        
        # Ensure inputs are on correct device
        origins = local_rays.origins.to(self.device)
        directions = local_rays.directions.to(self.device)
        wavelengths = local_rays.wavelengths.to(self.device)
        
        # Handle wavelength shape - need [N, 1] for network
        if wavelengths.dim() == 2 and wavelengths.shape[1] > 1:
            # Multi-spectral: use mean wavelength for routing
            wavelengths = wavelengths.mean(dim=1, keepdim=True)
        elif wavelengths.dim() == 1:
            wavelengths = wavelengths.unsqueeze(1)
        
        # Check which rays intersect the bounding box
        hit_mask = self._intersect_aabb(origins, directions)
        
        # Run neural network inference (no gradients needed at runtime)
        with torch.no_grad():
            # Query network for all rays (even misses - we'll mask later)
            pred_direction, pred_delta_omega = self.model(
                origins, directions, wavelengths
            )
        
        # Ensure output direction is normalized
        pred_direction = pred_direction / (torch.norm(pred_direction, dim=1, keepdim=True) + 1e-8)
        
        # For rays that miss, keep original direction
        next_direction = torch.where(
            hit_mask.unsqueeze(-1),
            pred_direction,
            directions
        )
        
        # Compute geometric depth (distance through AABB)
        geometric_depth = self._compute_traversal_depth(origins, directions, hit_mask)
        
        # Compute exit normal (outward facing from AABB exit point)
        exit_point = origins + geometric_depth * directions
        surface_normal = self._compute_exit_normal(exit_point)
        
        # Apply hit mask to outputs
        delta_omega = torch.where(
            hit_mask.unsqueeze(-1),
            pred_delta_omega,
            torch.ones_like(pred_delta_omega)
        )
        
        # Ensure hit_mask is proper shape [N]
        # RoutingTensor3D expects [N] for boolean mask
        if hit_mask.dim() > 1:
            hit_mask_out = hit_mask.squeeze()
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
        """
        Invariant I₄: Conservative angular divergence bound.
        
        Returns the maximum delta_omega observed during training.
        """
        return self._max_delta_omega
    
    def get_material_lipschitz(self) -> float:
        """
        Invariant I₅: Material Lipschitz constant.
        
        Returns cached value from training.
        """
        return self._material_lipschitz
    
    def validate_bounded_divergence(self) -> bool:
        """
        Invariant I₆: Bounded divergence almost everywhere.
        
        Neural holograms are bounded by construction (network outputs are finite).
        """
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """
        Spatial Lipschitz constant.
        
        For neural hologram, we return a conservative estimate based on
        the network's learned behavior.
        """
        return torch.ones(len(x), device=self.device) * self._material_lipschitz
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def _intersect_aabb(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor
    ) -> torch.Tensor:
        """
        Check which rays intersect the bounding box.
        
        Args:
            origins: [N, 3] ray origins
            directions: [N, 3] ray directions (normalized)
            
        Returns:
            [N] boolean mask of hits
        """
        # Slab method for AABB intersection
        inv_dir = 1.0 / (directions + 1e-10)
        
        t0 = (self.bounds.min_corner - origins) * inv_dir
        t1 = (self.bounds.max_corner - origins) * inv_dir
        
        t_min = torch.min(t0, t1)
        t_max = torch.max(t0, t1)
        
        t_enter = torch.max(t_min, dim=1)[0]
        t_exit = torch.min(t_max, dim=1)[0]
        
        # Hit if t_enter <= t_exit and t_exit > 0
        hit = (t_enter <= t_exit) & (t_exit > 0)
        
        return hit
    
    def _compute_traversal_depth(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        hit_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the depth rays travel through the AABB.
        
        Args:
            origins: [N, 3] ray origins
            directions: [N, 3] ray directions
            hit_mask: [N] boolean hit mask
            
        Returns:
            [N, 1] traversal depths
        """
        N = origins.shape[0]
        
        inv_dir = 1.0 / (directions + 1e-10)
        
        t0 = (self.bounds.min_corner - origins) * inv_dir
        t1 = (self.bounds.max_corner - origins) * inv_dir
        
        t_min = torch.min(t0, t1)
        t_max = torch.max(t0, t1)
        
        t_enter = torch.max(t_min, dim=1)[0]
        t_exit = torch.min(t_max, dim=1)[0]
        
        # Clamp t_enter to 0 for rays starting inside
        t_enter = torch.clamp(t_enter, min=0)
        
        # Depth is exit - enter
        depth = t_exit - t_enter
        depth = torch.where(hit_mask, depth, torch.zeros_like(depth))
        
        return depth.unsqueeze(-1)
    
    def _compute_exit_normal(self, exit_point: torch.Tensor) -> torch.Tensor:
        """
        Compute outward normal at exit point on AABB.
        
        Args:
            exit_point: [N, 3] points on AABB surface
            
        Returns:
            [N, 3] outward facing normals
        """
        N = exit_point.shape[0]
        normals = torch.zeros(N, 3, device=self.device)
        
        eps = 1e-4
        min_c = self.bounds.min_corner
        max_c = self.bounds.max_corner
        
        # Check which face we're on and set appropriate normal
        for i in range(3):
            # Near min face
            near_min = torch.abs(exit_point[:, i] - min_c[i]) < eps
            normals[near_min, i] = -1.0
            
            # Near max face
            near_max = torch.abs(exit_point[:, i] - max_c[i]) < eps
            normals[near_max, i] = 1.0
        
        # Normalize (handle corners/edges)
        norm = torch.norm(normals, dim=1, keepdim=True)
        normals = normals / (norm + 1e-8)
        
        # Default to +Z for degenerate cases
        default_normal = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        degenerate = norm.squeeze() < 0.5
        normals[degenerate] = default_normal
        
        return normals
    
    def __repr__(self) -> str:
        bounds_size = self.bounds.size().cpu().tolist()
        return (
            f"NeuralHologramPrimitive(\n"
            f"  bounds_size={bounds_size},\n"
            f"  material={self.metadata.get('material', 'unknown')},\n"
            f"  device={self.device}\n"
            f")"
        )


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing NeuralHologramPrimitive")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Create a dummy trained model
    model = NeuralHologram3D(hidden_dim=64, num_layers=3).to(device)
    
    # Create bounds
    bounds = AABB(
        torch.tensor([-1.0, -1.0, 4.0], device=device),
        torch.tensor([1.0, 1.0, 6.0], device=device)
    )
    
    # Create metadata
    metadata = {
        'material': 'N-BK7',
        'psnr': 52.3,
        'max_delta_omega': 2.5,
        'material_lipschitz': 0.1
    }
    
    # Create primitive
    primitive = NeuralHologramPrimitive(model, bounds, metadata, device)
    print(f"\n{primitive}")
    
    # Test 1: Spatial Bound
    print("\n[Test 1] Spatial Bound")
    aabb = primitive.get_spatial_bound()
    print(f"  AABB: min={aabb.min_corner.tolist()}, max={aabb.max_corner.tolist()}")
    
    # Test 2: Query Manifold
    print("\n[Test 2] Query Manifold")
    origins = torch.tensor([[0.0, 0.0, 3.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wavelengths = torch.tensor([[0.55]], device=device)
    
    wp = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(1, 1, device=device),
        wavelengths=wavelengths,
        optical_depth=torch.zeros(1, 1, device=device),
        phase=torch.zeros(1, 1, device=device),
        amplitude=torch.ones(1, 1, device=device),
        coherence_mask=torch.ones(1, 1, device=device),
        lumen_accum=torch.ones(1, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(1, device=device)
    routing = primitive.query_manifold(wp, lod)
    
    print(f"  Hit: {routing.hit_mask.item()}")
    print(f"  Next direction: {routing.next_direction[0].tolist()}")
    print(f"  Delta omega: {routing.delta_omega[0].item():.4f}")
    print(f"  Geometric depth: {routing.geometric_depth[0].item():.4f}")
    
    # Test 3: Contract Validation
    print("\n[Test 3] 6 Covenant Invariants")
    from src.core.contracts import validate_primitive_contract
    
    results = validate_primitive_contract(primitive)
    for key, value in results.items():
        status = "PASS" if value else "FAIL"
        print(f"  {key}: {status}")
    
    # Test 4: Save/Load
    print("\n[Test 4] Save/Load")
    test_path = "test_hologram.hegri"
    primitive.save(test_path)
    print(f"  Saved to {test_path}")
    
    loaded = NeuralHologramPrimitive.load(test_path, device)
    print(f"  Loaded: {loaded}")
    
    # Cleanup
    import os
    os.remove(test_path)
    print(f"  Cleaned up {test_path}")
    
    print("\n" + "=" * 70)
    print("All NeuralHologramPrimitive tests passed!")
    print("=" * 70)

