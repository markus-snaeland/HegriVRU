"""
Analytic Extrusion Primitive
============================

Represents a 2D polygonal profile extruded along a linear axis.
This generalizes Prisms and approximate Cylinders.
"""

import torch
import numpy as np
from typing import List, Tuple, Optional, Union
import logging

from src.core.contracts import IPrimitiveAnchor
from manifold_engine.core.data_structures import WavePacket3D, RoutingTensor3D, AABB

logger = logging.getLogger(__name__)


class AnalyticExtrusion3D(IPrimitiveAnchor):
    """
    3D Extrusion of a 2D Polygon profile.
    
    Attributes:
        center: [3] center of the base plane
        axis: [3] extrusion direction (unit vector)
        height: length of extrusion
        profile: [M, 2] tensor defining M vertices of the closed polygon.
    """
    
    def __init__(
        self,
        center: list,
        axis: list,
        height: float,
        profile_vertices: Union[np.ndarray, torch.Tensor],
        ior: float = 1.5,
        material_id: int = 0,
        device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ):
        self.device = device
        self.material_id_val = material_id
        
        # Transform data
        self.center = torch.as_tensor(center, dtype=torch.float32, device=device)
        self.axis = torch.as_tensor(axis, dtype=torch.float32, device=device)
        self.axis = self.axis / (torch.norm(self.axis) + 1e-8)
        self.height = torch.as_tensor(height, dtype=torch.float32, device=device)
        self.ior = torch.as_tensor(ior, dtype=torch.float32, device=device)
        
        # Profile: [M, 2]
        if isinstance(profile_vertices, np.ndarray):
            self.profile = torch.from_numpy(profile_vertices).float().to(device)
        else:
            self.profile = profile_vertices.to(device)
            
        self.n_exterior = 1.0
        self.n_interior = ior
        
        # Construct local frame (U, V) orthogonal to Axis
        if torch.abs(self.axis[2]) < 0.9:
            self.u_vec = torch.cross(self.axis, torch.tensor([0., 0., 1.], device=device))
        else:
            self.u_vec = torch.cross(self.axis, torch.tensor([1., 0., 0.], device=device))
        self.u_vec = self.u_vec / (torch.norm(self.u_vec) + 1e-8)
        self.v_vec = torch.cross(self.axis, self.u_vec)
        
        # Compute AABB
        self._compute_aabb()
        
    def _compute_aabb(self):
        # P_world = center + u*U + v*V + h*Axis
        flat_pts = self.profile # [M, 2]
        u = flat_pts[:, 0:1]
        v = flat_pts[:, 1:2]
        
        # Base points
        base_pts = self.center + u * self.u_vec + v * self.v_vec
        # Top points
        top_pts = base_pts + self.height * self.axis
        
        all_pts = torch.cat([base_pts, top_pts], dim=0)
        
        min_p = torch.min(all_pts, dim=0)[0]
        max_p = torch.max(all_pts, dim=0)[0]
        
        self.aabb = AABB(min_p, max_p)
        
    def get_spatial_bound(self) -> AABB:
        return self.aabb
        
    def get_frequency_bound(self) -> float:
        return 100.0
        
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Intersect rays with extruded polygon.
        """
        o = local_rays.origins
        d = local_rays.directions
        
        N = len(o)
        
        # 1. Transform to Local Frame
        # R = [U, V, A]
        R_T = torch.stack([self.u_vec, self.v_vec, self.axis], dim=0) # [3, 3]
        
        o_local = (R_T @ (o - self.center).T).T
        d_local = (R_T @ d.T).T
        
        # 2D Ray in UV plane
        o_uv = o_local[:, :2]
        d_uv = d_local[:, :2]
        
        # 2. Polygon Intersection (Slab-like or Segment-wise)
        # We iterate over segments.
        M = len(self.profile)
        
        best_t = torch.full((N, 1), float('inf'), device=self.device)
        hit_mask_final = torch.zeros((N, 1), dtype=torch.bool, device=self.device)
        normal_final = torch.zeros_like(d)
        
        # Precompute edge vectors and normals on GPU
        # P[i] -> P[i+1]
        p1_vec = self.profile # [M, 2]
        p2_vec = torch.roll(self.profile, -1, dims=0) # [M, 2]
        
        edge_vecs = p2_vec - p1_vec # [M, 2]
        edge_len = torch.norm(edge_vecs, dim=1, keepdim=True)
        edge_dirs = edge_vecs / (edge_len + 1e-8)
        
        # Normal is (-dy, dx)
        edge_normals = torch.stack([-edge_dirs[:, 1], edge_dirs[:, 0]], dim=1) # [M, 2]
        
        # For each segment (vectorized over M? Maybe loop is better for memory if M large)
        # N rays, M segments. If M < 100, we can loop.
        
        for i in range(M):
            p1 = p1_vec[i]
            edge = edge_vecs[i]
            normal_2d = edge_normals[i]
            
            # Intersection:
            # denom = D_uv x Edge
            denom = d_uv[:, 0] * edge[1] - d_uv[:, 1] * edge[0]
            
            # Filter parallel
            valid_denom = torch.abs(denom) > 1e-8
            
            delta = p1 - o_uv
            # t = (delta x Edge) / denom
            t_num = delta[:, 0] * edge[1] - delta[:, 1] * edge[0]
            t = t_num / (denom + 1e-10)
            
            # s = (delta x D) / denom
            s_num = delta[:, 0] * d_uv[:, 1] - delta[:, 1] * d_uv[:, 0]
            s = s_num / (denom + 1e-10)
            
            # Check s in [0, 1] and t > 0
            hit = valid_denom & (s >= 0.0) & (s <= 1.0) & (t > 1e-4) & (t < best_t.squeeze())
            
            # Check height bounds
            if hit.any():
                h_hit = o_local[:, 2] + t * d_local[:, 2]
                in_height = (h_hit >= 0.0) & (h_hit <= self.height)
                
                valid_hit = hit & in_height
                
                if valid_hit.any():
                    best_t[valid_hit] = t[valid_hit].unsqueeze(1)
                    hit_mask_final[valid_hit] = True
                    
                    # Calculate Normal in World Space
                    # Local normal: [nx, ny, 0]
                    n_local = torch.tensor([normal_2d[0], normal_2d[1], 0.0], device=self.device)
                    n_world = (R_T.T @ n_local) # [3]
                    
                    # Broadcast to [N, 3] (implicit)
                    normal_final[valid_hit] = n_world

        # 3. Physics (Fresnel/Snell)
        # Only process hits
        final_mask = hit_mask_final & (best_t < float('inf'))
        
        return RoutingTensor3D(
            next_direction=local_rays.directions, # Placeholder - needs actual refraction
            surface_normal=normal_final,
            geometric_depth=best_t,
            hit_mask=final_mask,
            delta_omega=torch.ones_like(best_t),
            material_id=torch.full_like(best_t, self.material_id_val, dtype=torch.long),
            phase_shift=torch.zeros_like(best_t),
            optical_path_length=torch.zeros_like(best_t),
            fresnel_coeff=torch.zeros_like(best_t),
            next_polarization=None
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 2.0
        
    def get_material_lipschitz(self) -> float:
        return 0.0
        
    def validate_bounded_divergence(self) -> bool:
        return True
        
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
