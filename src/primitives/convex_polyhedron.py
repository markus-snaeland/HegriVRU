"""
Convex Polyhedron Primitive
===========================

Represents a generic convex volume defined by a set of planar faces.
Used as the building block for decomposing complex meshes.

Physics:
    - Surfaces are planar, so geometric divergence δΩ = 1 (before refraction).
    - Ray intersection is computed via the slab method (intersection of half-spaces).
"""

import torch
import numpy as np
from typing import Tuple, Optional, Union
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

class ConvexPolyhedronPrimitive(IPrimitiveAnchor):
    """
    A convex primitive defined by a set of plane equations.
    """
    
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, material_id: int = 0, device: Union[str, torch.device] = None):
        """
        Args:
            vertices: [V, 3] float array of vertex positions
            faces: [F, 3] int array of vertex indices
            normals: [F, 3] float array of face normals (unit length)
            material_id: ID for the material associated with this primitive
        """
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Convert to torch tensors, explicitly forcing float32
        self.vertices = torch.tensor(vertices, dtype=torch.float32, device=self.device)
        self.face_indices = torch.tensor(faces, dtype=torch.long, device=self.device)
        self.normals = torch.tensor(normals, dtype=torch.float32, device=self.device)
        self.material_id = material_id
        
        # Precompute plane equations: N . x + D = 0
        # D = -N . v (where v is any vertex on the face)
        # We take the first vertex of each face
        v0s = self.vertices[self.face_indices[:, 0]] # [F, 3]
        self.plane_d = -torch.sum(self.normals * v0s, dim=1) # [F]
        
        # Compute AABB
        self.min_corner = self.vertices.min(dim=0)[0]
        self.max_corner = self.vertices.max(dim=0)[0]
        
    def get_spatial_bound(self) -> AABB:
        """Invariant I₁: Return AABB containing polyhedron."""
        return AABB(self.min_corner, self.max_corner)
        
    def get_frequency_bound(self) -> float:
        """Invariant I₂: Maximum spatial frequency."""
        # SDF of a polyhedron has gradient norm 1 almost everywhere
        return 1.0

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """
        Invariant I₃: Deterministic Optical Routing via Slab Method.
        
        Ray: P(t) = O + t*D
        Plane: N.P + d = 0  => N.(O + t*D) + d = 0 => t = -(N.O + d) / (N.D)
        """
        B = local_rays.origins.shape[0]
        
        # Use simple variable names
        origins = local_rays.origins
        directions = local_rays.directions
        
        # Ensure inputs are float32
        if origins.dtype != torch.float32:
            origins = origins.float()
        if directions.dtype != torch.float32:
            directions = directions.float()
        
        # O: [B, 3], D: [B, 3]
        # N: [F, 3], d: [F]
        
        # Compute numerators and denominators for all rays against all planes
        # Matmul will fail if types differ, so explicit casting above is key.
        n_dot_o = torch.matmul(origins, self.normals.t()) # [B, F]
        n_dot_d = torch.matmul(directions, self.normals.t()) # [B, F]
        
        # Plane equation values for ray at t=0: dist = N.O + d
        dist_at_0 = n_dot_o + self.plane_d.unsqueeze(0) # [B, F]
        
        # t = -dist_at_0 / n_dot_d
        # We need to handle n_dot_d approx 0 (parallel rays) carefully.
        eps = 1e-6
        
        # Mask for non-parallel rays
        is_parallel = torch.abs(n_dot_d) < eps
        
        # If any parallel plane has dist_at_0 > 0, the ray misses the object.
        miss_parallel = (is_parallel & (dist_at_0 > 0)).any(dim=1) # [B]
        
        # Calculate t for non-parallel
        safe_denom = torch.where(is_parallel, torch.ones_like(n_dot_d), n_dot_d)
        t_intersect = -dist_at_0 / safe_denom
        
        # Classification of intersections:
        # If N.D < 0: Ray enters the half-space (front face) -> potential t_enter
        # If N.D > 0: Ray exits the half-space (back face) -> potential t_exit
        
        is_entry = n_dot_d < -eps
        is_exit = n_dot_d > eps
        
        # Valid intervals require: max(t_enter) < min(t_exit)
        
        t_candidates_enter = torch.where(is_entry, t_intersect, torch.tensor(-float('inf'), device=self.device))
        t_candidates_exit = torch.where(is_exit, t_intersect, torch.tensor(float('inf'), device=self.device))
        
        # Find best t
        max_t_enter, idx_enter = torch.max(t_candidates_enter, dim=1)
        min_t_exit, idx_exit = torch.min(t_candidates_exit, dim=1)
        
        # Valid intersection checks:
        # 1. t_enter <= t_exit
        # 2. t_exit > 0 (object is not behind us completely)
        # 3. Not missed by parallel planes
        
        hit_mask = (max_t_enter <= min_t_exit) & (min_t_exit > 0) & (~miss_parallel)
        
        # Determine actual geometric depth
        # Check if origin is inside: Inside if dist_at_0 <= 0 for all planes (approximately)
        is_inside = (dist_at_0 <= 1e-5).all(dim=1)
        
        final_t = torch.where(is_inside, min_t_exit, max_t_enter)
        final_plane_idx = torch.where(is_inside, idx_exit, idx_enter)
        
        # Handle cases where we miss
        final_t = torch.where(hit_mask, final_t, torch.zeros_like(final_t))
        
        # Gather normals
        safe_idx = torch.where(hit_mask, final_plane_idx, torch.zeros_like(final_plane_idx))
        hit_normals = self.normals[safe_idx] # [B, 3]
        
        return RoutingTensor3D(
            next_direction=directions, # Placeholder - no refraction logic here yet, usually handled by caller or full analytic prim
            surface_normal=hit_normals,
            geometric_depth=final_t.unsqueeze(-1),
            hit_mask=hit_mask,
            delta_omega=torch.ones((B, 1), device=self.device), # Flat surface = 1.0
            material_id=torch.full((B, 1), self.material_id, device=self.device),
            angular_divergence=torch.zeros((B, 1), device=self.device) # Flat surface = 0 divergence
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        """Invariant I₄: Conservative divergence bound."""
        return 1.0

    def get_material_lipschitz(self) -> float:
        """Invariant I₅: Material Lipschitz constant."""
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        """Invariant I₆: Verify no divergence singularities."""
        return True

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """Spatial Lipschitz constant."""
        return torch.ones(len(x), device=self.device)

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        """
        Signed Distance Field for convex polyhedron.
        d(x) = max_i (N_i . x + d_i)
        """
        # N.x + d
        # Ensure input is float32
        if x.dtype != torch.float32:
            x = x.float()
            
        dists = torch.matmul(x, self.normals.t()) + self.plane_d.unsqueeze(0) # [B, F]
        sdf_val, _ = torch.max(dists, dim=1)
        return sdf_val
