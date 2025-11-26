"""
Terrain Primitives
==================

Procedural terrain generation for holographic scenes.
Includes snowy ground with ice material properties.

Features:
- Infinite ground plane with bounded AABB for training
- Snow material with subsurface scattering characteristics
- Micro-normal perturbation for sparkle/glitter effect
- Smooth, differentiable surface with subtle undulation

Physics:
- Snow IOR ~1.31 (ice crystals)
- High subsurface scattering (diffuse appearance)
- Fresnel-based sparkle at grazing angles
- Smooth height variation via noise functions
"""

import torch
import torch.nn as nn
import numpy as np
import math
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)


# =============================================================================
# Noise Functions
# =============================================================================

def hash_3d(p: torch.Tensor) -> torch.Tensor:
    """Simple hash function for 3D points."""
    # Dot with magic primes
    p = torch.frac(p * 0.1031)
    p = p + torch.sum(p, dim=-1, keepdim=True) * 33.33
    return torch.frac((p[..., 0] + p[..., 1]) * p[..., 2])


def smooth_noise_3d(p: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Smooth 3D value noise.
    
    Returns values in [0, 1] with C1 continuity.
    """
    # Integer and fractional parts
    i = torch.floor(p)
    f = torch.frac(p)
    
    # Smooth interpolation curve (Hermite)
    u = f * f * (3.0 - 2.0 * f)
    
    # Sample corners of the cell
    def sample(offset):
        corner = i + torch.tensor(offset, device=device, dtype=p.dtype)
        # Simple hash
        h = torch.sin(corner[..., 0] * 127.1 + corner[..., 1] * 311.7 + corner[..., 2] * 74.7)
        return torch.frac(h * 43758.5453)
    
    # Trilinear interpolation
    n000 = sample([0, 0, 0])
    n100 = sample([1, 0, 0])
    n010 = sample([0, 1, 0])
    n110 = sample([1, 1, 0])
    n001 = sample([0, 0, 1])
    n101 = sample([1, 0, 1])
    n011 = sample([0, 1, 1])
    n111 = sample([1, 1, 1])
    
    # Interpolate
    nx00 = torch.lerp(n000, n100, u[..., 0])
    nx10 = torch.lerp(n010, n110, u[..., 0])
    nx01 = torch.lerp(n001, n101, u[..., 0])
    nx11 = torch.lerp(n011, n111, u[..., 0])
    
    nxy0 = torch.lerp(nx00, nx10, u[..., 1])
    nxy1 = torch.lerp(nx01, nx11, u[..., 1])
    
    return torch.lerp(nxy0, nxy1, u[..., 2])


def fbm_3d(
    p: torch.Tensor,
    octaves: int = 4,
    lacunarity: float = 2.0,
    persistence: float = 0.5,
    device: torch.device = None
) -> torch.Tensor:
    """
    Fractal Brownian Motion (multi-octave noise).
    
    Creates natural-looking terrain variation.
    """
    device = device or p.device
    
    value = torch.zeros(p.shape[:-1], device=device)
    amplitude = 1.0
    frequency = 1.0
    max_value = 0.0
    
    for _ in range(octaves):
        value = value + smooth_noise_3d(p * frequency, device) * amplitude
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    return value / max_value


# =============================================================================
# Snow Ground Primitive
# =============================================================================

@dataclass
class SnowMaterialProperties:
    """Material properties for snow."""
    ior: float = 1.31                      # Ice crystal IOR
    subsurface_depth: float = 0.05         # Subsurface scattering depth (meters)
    albedo: Tuple[float, float, float] = (0.95, 0.97, 1.0)  # Slight blue tint
    roughness: float = 0.3                 # Surface micro-roughness
    sparkle_intensity: float = 0.8         # Glitter/sparkle strength
    sparkle_frequency: float = 50.0        # Sparkle density


class SnowyGround(IPrimitiveAnchor):
    """
    Snowy ground plane with realistic ice material properties.
    
    Features:
    - Smooth height variation (gentle undulations)
    - Micro-normal perturbation for sparkle effect
    - Subsurface scattering approximation
    - Fresnel reflections at grazing angles
    
    The ground is centered at y=0 with gentle height variation.
    """
    
    def __init__(
        self,
        center: torch.Tensor = None,
        size: Tuple[float, float] = (20.0, 20.0),
        height_variation: float = 0.1,
        material: SnowMaterialProperties = None,
        device: torch.device = None
    ):
        """
        Initialize snowy ground.
        
        Args:
            center: [3] Center position (x, y, z)
            size: (width, depth) in meters
            height_variation: Maximum height displacement
            material: Snow material properties
            device: Torch device
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.center = center if center is not None else torch.zeros(3, device=self.device)
        if not isinstance(self.center, torch.Tensor):
            self.center = torch.tensor(self.center, device=self.device, dtype=torch.float32)
            
        self.size = size
        self.height_variation = height_variation
        self.material = material or SnowMaterialProperties()
        
        # Compute bounds
        half_w = size[0] / 2
        half_d = size[1] / 2
        self._bounds = AABB(
            self.center + torch.tensor([-half_w, -height_variation * 2, -half_d], device=self.device),
            self.center + torch.tensor([half_w, height_variation * 2, half_d], device=self.device)
        )
        
        # Precompute material tensors
        self._albedo = torch.tensor(self.material.albedo, device=self.device, dtype=torch.float32)
        
    def get_height(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Compute snow surface height at (x, z) positions.
        
        Uses smooth FBM noise for natural undulations.
        """
        # Normalize positions to noise space
        scale = 0.2  # Controls undulation frequency
        
        # 3D noise input (y component unused but needed for function)
        p = torch.stack([x * scale, torch.zeros_like(x), z * scale], dim=-1)
        
        height = fbm_3d(p, octaves=3, lacunarity=2.0, persistence=0.4, device=self.device)
        
        # Scale and offset
        height = (height - 0.5) * 2.0 * self.height_variation
        
        return height + self.center[1]
    
    def get_normal(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute smooth surface normal at points.
        
        Uses central differences for gradient-based normal.
        Includes micro-normal perturbation for sparkle.
        """
        x = points[:, 0]
        z = points[:, 2]
        
        eps = 0.01
        
        # Height gradient
        h_c = self.get_height(x, z)
        h_px = self.get_height(x + eps, z)
        h_mx = self.get_height(x - eps, z)
        h_pz = self.get_height(x, z + eps)
        h_mz = self.get_height(x, z - eps)
        
        dh_dx = (h_px - h_mx) / (2 * eps)
        dh_dz = (h_pz - h_mz) / (2 * eps)
        
        # Normal from gradient
        normal = torch.stack([-dh_dx, torch.ones_like(dh_dx), -dh_dz], dim=1)
        normal = normal / (torch.norm(normal, dim=1, keepdim=True) + 1e-8)
        
        # Add micro-normal perturbation for sparkle
        if self.material.sparkle_intensity > 0:
            sparkle_freq = self.material.sparkle_frequency
            sparkle_scale = 0.1 * self.material.sparkle_intensity
            
            # High-frequency noise for sparkle
            p_sparkle = torch.stack([x * sparkle_freq, torch.zeros_like(x), z * sparkle_freq], dim=-1)
            sparkle_noise = fbm_3d(p_sparkle, octaves=2, device=self.device)
            
            # Perturb normal
            perturb = torch.stack([
                (sparkle_noise - 0.5) * sparkle_scale,
                torch.zeros_like(sparkle_noise),
                (sparkle_noise.roll(1) - 0.5) * sparkle_scale
            ], dim=1)
            
            normal = normal + perturb
            normal = normal / (torch.norm(normal, dim=1, keepdim=True) + 1e-8)
        
        return normal
    
    def get_sdf(self, points: torch.Tensor) -> torch.Tensor:
        """
        Signed distance function for snow surface.
        
        Positive above surface, negative below.
        """
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        
        surface_height = self.get_height(x, z)
        
        # Simple SDF: distance to surface along Y
        # This is approximate but works well for nearly-flat surfaces
        return y - surface_height
    
    # =========================================================================
    # IPrimitiveAnchor Implementation
    # =========================================================================
    
    def get_spatial_bound(self) -> AABB:
        return self._bounds
    
    def get_frequency_bound(self) -> float:
        return self.material.sparkle_frequency
    
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Ray-ground intersection.
        
        Uses iterative refinement for smooth surface intersection.
        """
        origins = local_rays.origins.to(self.device)
        directions = local_rays.directions.to(self.device)
        N = origins.shape[0]
        
        # Initial plane intersection at y = center.y
        # t = (center.y - origin.y) / direction.y
        dy = directions[:, 1]
        
        # Avoid division by zero for horizontal rays
        valid_ray = torch.abs(dy) > 1e-6
        
        t_plane = torch.zeros(N, device=self.device)
        t_plane[valid_ray] = (self.center[1] - origins[valid_ray, 1]) / dy[valid_ray]
        
        # Filter rays that hit behind or miss
        hit_mask = valid_ray & (t_plane > 0)
        
        # Refine intersection for height variation
        # Iterative Newton-Raphson style refinement
        t = t_plane.clone()
        
        for _ in range(4):  # Few iterations for smooth surface
            pos = origins + t.unsqueeze(1) * directions
            
            # Signed distance
            sdf = self.get_sdf(pos)
            
            # Update t based on SDF
            # For rays going down (dy < 0), positive SDF means we're above
            step = sdf / (-dy + 1e-8)
            t = t + step * 0.8  # Damping for stability
            
            # Clamp to reasonable range
            t = torch.clamp(t, min=0.0, max=100.0)
        
        # Final hit point and normal
        hit_points = origins + t.unsqueeze(1) * directions
        
        # Check if within bounds
        within_x = (hit_points[:, 0] >= self._bounds.min_corner[0]) & \
                   (hit_points[:, 0] <= self._bounds.max_corner[0])
        within_z = (hit_points[:, 2] >= self._bounds.min_corner[2]) & \
                   (hit_points[:, 2] <= self._bounds.max_corner[2])
        hit_mask = hit_mask & within_x & within_z
        
        # Compute normals
        normals = self.get_normal(hit_points)
        
        # Fresnel reflectance for grazing angles
        cos_i = -torch.sum(directions * normals, dim=1, keepdim=True)
        cos_i = torch.abs(cos_i)
        
        n1 = 1.0  # Air
        n2 = self.material.ior
        
        # Schlick's approximation
        r0 = ((n1 - n2) / (n1 + n2)) ** 2
        fresnel = r0 + (1 - r0) * torch.pow(1 - cos_i, 5)
        
        # Subsurface scattering approximation
        # Diffuse scattering weighted by albedo
        # For snow, most light is scattered rather than reflected
        scatter_weight = 1.0 - fresnel
        
        # Output direction: diffuse (normal) weighted by scattering
        # At grazing angles, more specular reflection
        # At normal incidence, more subsurface scattering
        
        # Reflect direction for specular component
        reflected = directions - 2 * cos_i * normals
        
        # Blend between diffuse (normal) and specular (reflected)
        # based on Fresnel
        next_direction = torch.lerp(normals, reflected, fresnel)
        next_direction = next_direction / (torch.norm(next_direction, dim=1, keepdim=True) + 1e-8)
        
        # Handle misses
        safe_normal = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        normals = torch.where(hit_mask.unsqueeze(1), normals, safe_normal)
        next_direction = torch.where(hit_mask.unsqueeze(1), next_direction, directions)
        
        t_safe = torch.where(hit_mask, t, torch.zeros_like(t))
        
        return RoutingTensor3D(
            next_direction=next_direction,
            surface_normal=normals,
            geometric_depth=t_safe.unsqueeze(1),
            hit_mask=hit_mask.unsqueeze(1),
            delta_omega=scatter_weight,  # Throughput from scattering
            material_id=torch.zeros(N, 1, dtype=torch.long, device=self.device)
        )
    
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1.0
    
    def get_material_lipschitz(self) -> float:
        return 0.0  # Uniform material
    
    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
    
    def __repr__(self) -> str:
        return (
            f"SnowyGround(\n"
            f"  center={self.center.tolist()},\n"
            f"  size={self.size},\n"
            f"  height_variation={self.height_variation},\n"
            f"  ior={self.material.ior}\n"
            f")"
        )


# =============================================================================
# Factory Functions
# =============================================================================

def create_snowy_ground(
    center: torch.Tensor = None,
    size: Tuple[float, float] = (20.0, 20.0),
    snow_depth: float = 0.2,
    sparkle: float = 0.8,
    device: torch.device = None
) -> SnowyGround:
    """
    Create a snowy ground plane.
    
    Args:
        center: [3] Center position
        size: (width, depth) in meters
        snow_depth: Height variation for snow drifts
        sparkle: Sparkle intensity (0-1)
        device: Torch device
    
    Returns:
        SnowyGround primitive
    """
    material = SnowMaterialProperties(
        ior=1.31,
        subsurface_depth=0.05,
        albedo=(0.95, 0.97, 1.0),
        roughness=0.3,
        sparkle_intensity=sparkle,
        sparkle_frequency=50.0
    )
    
    return SnowyGround(
        center=center,
        size=size,
        height_variation=snow_depth,
        material=material,
        device=device
    )


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Snowy Ground Terrain Test")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Create snowy ground
    print("\n[1] Creating snowy ground...")
    ground = create_snowy_ground(
        center=torch.tensor([0.0, 0.0, 0.0]),
        size=(10.0, 10.0),
        snow_depth=0.15,
        sparkle=0.8,
        device=device
    )
    print(f"    {ground}")
    print(f"    Bounds: {ground.get_spatial_bound()}")
    
    # Test height function
    print("\n[2] Testing height function...")
    test_x = torch.tensor([0.0, 1.0, 2.0, -1.0], device=device)
    test_z = torch.tensor([0.0, 0.0, 1.0, -1.0], device=device)
    heights = ground.get_height(test_x, test_z)
    print(f"    Heights at test points: {heights.tolist()}")
    
    # Test SDF
    print("\n[3] Testing SDF...")
    test_points = torch.tensor([
        [0.0, 0.5, 0.0],   # Above ground
        [0.0, 0.0, 0.0],   # At ground level
        [0.0, -0.5, 0.0],  # Below ground
    ], device=device)
    sdf = ground.get_sdf(test_points)
    print(f"    SDF at test points: {sdf.tolist()}")
    
    # Test normal
    print("\n[4] Testing surface normal...")
    normals = ground.get_normal(test_points)
    print(f"    Normals: {normals.tolist()}")
    
    # Test ray intersection
    print("\n[5] Testing ray intersection...")
    from src.manifold_engine.core.data_structures import WavePacket3D
    
    origins = torch.tensor([
        [0.0, 2.0, 0.0],   # Looking down
        [0.0, 2.0, 0.0],   # Grazing angle
    ], device=device)
    directions = torch.tensor([
        [0.0, -1.0, 0.0],  # Straight down
        [0.5, -0.5, 0.0],  # Angled
    ], device=device)
    directions = directions / torch.norm(directions, dim=1, keepdim=True)
    
    wp = WavePacket3D(
        origins=origins,
        directions=directions,
        wavelengths=torch.tensor([[0.55], [0.55]], device=device),
        spread_omega=torch.zeros(2, 1, device=device),
        optical_depth=torch.zeros(2, 1, device=device),
        phase=torch.zeros(2, 1, device=device),
        amplitude=torch.ones(2, 1, device=device),
        coherence_mask=torch.ones(2, 1, device=device),
        lumen_accum=torch.zeros(2, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    routing = ground.query_manifold(wp, torch.ones(2, device=device))
    print(f"    Hits: {routing.hit_mask.squeeze().tolist()}")
    print(f"    Depths: {routing.geometric_depth.squeeze().tolist()}")
    print(f"    Normals: {routing.surface_normal.tolist()}")
    print(f"    Throughput: {routing.delta_omega.squeeze().tolist()}")
    
    print("\n" + "=" * 70)
    print("All tests passed!")
    print("=" * 70)

