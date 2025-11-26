"""
Analytic Pattern Primitive
===========================

A meta-primitive that efficiently handles large arrays of identical primitives.

Instead of storing N individual primitives, we store:
1. ONE prototype primitive
2. N transformation matrices (or a generator function)

Wave routing: Transform wave packets into prototype space, query once, transform back.

This enables training data generation for "scales", "teeth", "rivets", etc. with massive
performance and memory gains. Used by Oracle during training, NOT at render time.
"""

import torch
import numpy as np
from typing import List, Callable, Optional, Union
import logging

from src.core.contracts import IPrimitiveAnchor
from manifold_engine.core.data_structures import WavePacket3D, RoutingTensor3D, AABB

logger = logging.getLogger(__name__)


class AnalyticPattern3D(IPrimitiveAnchor):
    """
    A pattern of repeated identical primitives.
    
    Attributes:
        prototype: The base primitive to be instanced
        transforms: [N, 4, 4] transformation matrices (world <- instance)
        inv_transforms: [N, 4, 4] inverse transforms (instance <- world)
    """
    
    def __init__(
        self,
        prototype: IPrimitiveAnchor,
        transforms: Union[torch.Tensor, np.ndarray, List],
        device: torch.device = None
    ):
        """
        Initialize pattern primitive.
        
        Args:
            prototype: The primitive to be repeated
            transforms: [N, 4, 4] transformation matrices or list of 4x4 arrays
            device: torch device
        """
        self.prototype = prototype
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # Convert transforms to tensor
        if isinstance(transforms, list):
            transforms = np.array(transforms)
        if isinstance(transforms, np.ndarray):
            transforms = torch.from_numpy(transforms).float()
        
        self.transforms = transforms.to(device)
        self.n_instances = len(self.transforms)
        
        # Precompute inverse transforms
        self.inv_transforms = torch.linalg.inv(self.transforms)
        
        # Compute global AABB
        self._compute_global_aabb()
        
        logger.info(f"Created AnalyticPattern3D: {self.n_instances} instances of {type(prototype).__name__}")
        
    def _compute_global_aabb(self):
        """Compute bounding box that contains all instances."""
        proto_aabb = self.prototype.get_spatial_bound()
        
        # Get 8 corners of prototype AABB
        min_p = proto_aabb.x_min
        max_p = proto_aabb.x_max
        
        corners = torch.tensor([
            [min_p[0], min_p[1], min_p[2]],
            [max_p[0], min_p[1], min_p[2]],
            [min_p[0], max_p[1], min_p[2]],
            [max_p[0], max_p[1], min_p[2]],
            [min_p[0], min_p[1], max_p[2]],
            [max_p[0], min_p[1], max_p[2]],
            [min_p[0], max_p[1], max_p[2]],
            [max_p[0], max_p[1], max_p[2]],
        ], device=self.device)
        
        # Transform all corners by all transforms
        all_corners = []
        for T in self.transforms:
            # Homogeneous coordinates
            corners_h = torch.cat([corners, torch.ones(8, 1, device=self.device)], dim=1)
            transformed = (T @ corners_h.T).T[:, :3]
            all_corners.append(transformed)
            
        all_corners = torch.cat(all_corners, dim=0)
        
        # Global AABB
        global_min = torch.min(all_corners, dim=0)[0]
        global_max = torch.max(all_corners, dim=0)[0]
        
        self.global_aabb = AABB(global_min, global_max)
        
    def get_spatial_bound(self) -> AABB:
        """Return global AABB containing all instances."""
        return self.global_aabb
        
    def get_frequency_bound(self) -> float:
        """Delegate to prototype."""
        return self.prototype.get_frequency_bound()
        
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Query all instances efficiently.
        
        Strategy:
        1. For each instance, transform rays to instance space
        2. Query prototype
        3. Transform results back to world space
        4. Merge results (keep closest hit per ray)
        
        Args:
            local_rays: Rays in world space
            lod_budget: [N_rays] budget
            
        Returns:
            RoutingTensor3D with closest hits across all instances
        """
        n_rays = len(local_rays.origins)
        
        # Initialize best results
        best_t = torch.full((n_rays, 1), float('inf'), device=self.device)
        best_direction = local_rays.directions.clone()
        best_normal = torch.zeros_like(local_rays.directions)
        best_hit_mask = torch.zeros((n_rays, 1), dtype=torch.bool, device=self.device)
        best_delta_omega = torch.zeros((n_rays, 1), device=self.device)
        best_material_id = torch.zeros((n_rays, 1), dtype=torch.long, device=self.device)
        best_phase_shift = torch.zeros((n_rays, 1), device=self.device)
        best_opl = torch.zeros((n_rays, 1), device=self.device)
        best_fresnel = torch.zeros((n_rays, 1), device=self.device)
        best_polarization = None
        
        # Query each instance
        for i, (T, T_inv) in enumerate(zip(self.transforms, self.inv_transforms)):
            # Transform rays to instance space
            # Ray: P(t) = O + t*D
            # Transformed: P'(t) = T_inv @ P(t)
            #            = T_inv @ (O + t*D)
            #            = (T_inv @ O) + t*(T_inv @ D)
            # But T_inv is 4x4, so we need homogeneous coords
            
            # Origins
            origins_h = torch.cat([local_rays.origins, torch.ones(n_rays, 1, device=self.device)], dim=1)
            origins_inst = (T_inv @ origins_h.T).T[:, :3]
            
            # Directions (no translation)
            directions_h = torch.cat([local_rays.directions, torch.zeros(n_rays, 1, device=self.device)], dim=1)
            directions_inst = (T_inv @ directions_h.T).T[:, :3]
            directions_inst = directions_inst / (torch.norm(directions_inst, dim=1, keepdim=True) + 1e-10)
            
            # Create transformed wave packet
            wp_inst = WavePacket3D(
                origins=origins_inst,
                directions=directions_inst,
                spread_omega=local_rays.spread_omega,
                wavelengths=local_rays.wavelengths,
                optical_depth=local_rays.optical_depth,
                phase=local_rays.phase,
                amplitude=local_rays.amplitude,
                coherence_mask=local_rays.coherence_mask,
                lumen_accum=local_rays.lumen_accum,
                lumen_threshold=local_rays.lumen_threshold,
                polarization=local_rays.polarization,
                device=self.device
            )
            
            # Query prototype
            result = self.prototype.query_manifold(wp_inst, lod_budget)
            
            # Transform results back to world space
            # Hit points in instance space: O_inst + t*D_inst
            # We need to find t in world space
            # P_world = T @ P_inst
            # O_world + t_world*D_world = T @ (O_inst + t_inst*D_inst)
            # 
            # Since transforms are affine, t scales by the transform's scale factor
            # For simplicity, we'll recompute hit points
            
            if result.hit_mask.any():
                # Hit points in instance space
                hit_points_inst = origins_inst + result.geometric_depth * directions_inst
                
                # Transform to world space
                hit_points_h = torch.cat([hit_points_inst, torch.ones(n_rays, 1, device=self.device)], dim=1)
                hit_points_world = (T @ hit_points_h.T).T[:, :3]
                
                # Recompute t in world space
                t_world = torch.norm(hit_points_world - local_rays.origins, dim=1, keepdim=True)
                
                # Transform normals (use transpose of inverse for normals)
                normals_h = torch.cat([result.surface_normal, torch.zeros(n_rays, 1, device=self.device)], dim=1)
                normals_world = (T.T @ normals_h.T).T[:, :3]
                normals_world = normals_world / (torch.norm(normals_world, dim=1, keepdim=True) + 1e-10)
                
                # Transform directions
                dir_out_h = torch.cat([result.next_direction, torch.zeros(n_rays, 1, device=self.device)], dim=1)
                dir_out_world = (T @ dir_out_h.T).T[:, :3]
                dir_out_world = dir_out_world / (torch.norm(dir_out_world, dim=1, keepdim=True) + 1e-10)
                
                # Update best results where this instance is closer
                closer_mask = (t_world < best_t) & result.hit_mask
                
                if closer_mask.any():
                    best_t = torch.where(closer_mask, t_world, best_t)
                    best_direction = torch.where(closer_mask, dir_out_world, best_direction)
                    best_normal = torch.where(closer_mask, normals_world, best_normal)
                    best_hit_mask = best_hit_mask | closer_mask
                    best_delta_omega = torch.where(closer_mask, result.delta_omega, best_delta_omega)
                    best_material_id = torch.where(closer_mask, result.material_id, best_material_id)
                    best_phase_shift = torch.where(closer_mask, result.phase_shift, best_phase_shift)
                    best_opl = torch.where(closer_mask, result.optical_path_length, best_opl)
                    best_fresnel = torch.where(closer_mask, result.fresnel_coeff, best_fresnel)
                    
                    if result.next_polarization is not None:
                        if best_polarization is None:
                            best_polarization = torch.zeros_like(result.next_polarization)
                        # Transform polarization
                        pol_h = torch.cat([result.next_polarization, torch.zeros(n_rays, 1, device=self.device)], dim=1)
                        pol_world = (T @ pol_h.T).T[:, :3]
                        best_polarization = torch.where(closer_mask, pol_world, best_polarization)
                        
        # Return merged result
        return RoutingTensor3D(
            next_direction=best_direction,
            surface_normal=best_normal,
            geometric_depth=best_t,
            hit_mask=best_hit_mask,
            delta_omega=best_delta_omega,
            material_id=best_material_id,
            phase_shift=best_phase_shift,
            optical_path_length=best_opl,
            fresnel_coeff=best_fresnel,
            next_polarization=best_polarization
        )
        
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        """Delegate to prototype."""
        return self.prototype.get_conservative_divergence_bound(region)
        
    def get_material_lipschitz(self) -> float:
        """Delegate to prototype."""
        return self.prototype.get_material_lipschitz()
        
    def validate_bounded_divergence(self) -> bool:
        """Delegate to prototype."""
        return self.prototype.validate_bounded_divergence()
        
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """Delegate to prototype."""
        return self.prototype.delta_P(x, omega)
        
    def __repr__(self):
        return f"AnalyticPattern3D({self.n_instances} × {type(self.prototype).__name__})"


def create_linear_array(
    prototype: IPrimitiveAnchor,
    start_pos: np.ndarray,
    direction: np.ndarray,
    spacing: float,
    count: int,
    device: torch.device = None
) -> AnalyticPattern3D:
    """
    Create a linear array pattern.
    
    Args:
        prototype: Base primitive
        start_pos: [3] starting position
        direction: [3] array direction (will be normalized)
        spacing: distance between instances
        count: number of instances
        device: torch device
        
    Returns:
        AnalyticPattern3D
    """
    direction = direction / (np.linalg.norm(direction) + 1e-10)
    
    transforms = []
    for i in range(count):
        pos = start_pos + i * spacing * direction
        T = np.eye(4)
        T[:3, 3] = pos
        transforms.append(T)
        
    return AnalyticPattern3D(prototype, transforms, device=device)


def create_grid_array(
    prototype: IPrimitiveAnchor,
    origin: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    u_spacing: float,
    v_spacing: float,
    u_count: int,
    v_count: int,
    device: torch.device = None
) -> AnalyticPattern3D:
    """
    Create a 2D grid array pattern.
    
    Args:
        prototype: Base primitive
        origin: [3] grid origin
        u_vec: [3] first grid direction
        v_vec: [3] second grid direction
        u_spacing: spacing along u
        v_spacing: spacing along v
        u_count: number of instances along u
        v_count: number of instances along v
        device: torch device
        
    Returns:
        AnalyticPattern3D
    """
    u_vec = u_vec / (np.linalg.norm(u_vec) + 1e-10)
    v_vec = v_vec / (np.linalg.norm(v_vec) + 1e-10)
    
    transforms = []
    for i in range(u_count):
        for j in range(v_count):
            pos = origin + i * u_spacing * u_vec + j * v_spacing * v_vec
            T = np.eye(4)
            T[:3, 3] = pos
            transforms.append(T)
            
    return AnalyticPattern3D(prototype, transforms, device=device)


def create_radial_array(
    prototype: IPrimitiveAnchor,
    center: np.ndarray,
    axis: np.ndarray,
    radius: float,
    count: int,
    device: torch.device = None
) -> AnalyticPattern3D:
    """
    Create a radial (circular) array pattern.
    
    Args:
        prototype: Base primitive
        center: [3] center of circle
        axis: [3] normal to circle plane
        radius: radius of circle
        count: number of instances
        device: torch device
        
    Returns:
        AnalyticPattern3D
    """
    axis = axis / (np.linalg.norm(axis) + 1e-10)
    
    # Find two orthogonal vectors in the plane
    if abs(axis[2]) < 0.9:
        u = np.cross(axis, np.array([0, 0, 1]))
    else:
        u = np.cross(axis, np.array([1, 0, 0]))
    u = u / (np.linalg.norm(u) + 1e-10)
    v = np.cross(axis, u)
    
    transforms = []
    for i in range(count):
        angle = 2 * np.pi * i / count
        pos = center + radius * (np.cos(angle) * u + np.sin(angle) * v)
        T = np.eye(4)
        T[:3, 3] = pos
        transforms.append(T)
        
    return AnalyticPattern3D(prototype, transforms, device=device)

