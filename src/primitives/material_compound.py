"""
Material Compound Primitive
===========================

Handles complex objects composed of multiple convex sub-volumes (e.g. from V-HACD).
Implements "Virtual Boundary" logic to allow light to pass seamlessly between
internal partitions of the same material.

Physics:
    - Internal boundaries (shared faces) have transmission T=1, n1=n2.
    - Rays are traced iteratively through the convex graph until they exit the compound.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import networkx as nx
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
from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive

class MaterialCompoundPrimitive(IPrimitiveAnchor):
    """
    A unified material volume built from convex parts.
    """
    
    def __init__(self, children: List[ConvexPolyhedronPrimitive], adjacency: nx.Graph = None):
        """
        Args:
            children: List of convex primitives making up this volume.
            adjacency: Graph where nodes are indices into 'children' and edges represent connectivity.
                       If None, will be computed (expensive).
        """
        self.children = children
        self.device = children[0].device
        self.material_id = children[0].material_id
        
        # Validate material consistency
        for c in children:
            if c.material_id != self.material_id:
                raise ValueError("All children of MaterialCompound must have the same material_id")
                
        # Compute AABB Union
        self.min_corner = children[0].min_corner.clone()
        self.max_corner = children[0].max_corner.clone()
        
        for c in children[1:]:
            self.min_corner = torch.min(self.min_corner, c.min_corner)
            self.max_corner = torch.max(self.max_corner, c.max_corner)
            
        # Adjacency
        self.adjacency = adjacency
        self.connection_map = self._build_connection_map()

    def get_spatial_bound(self) -> AABB:
        """Invariant I₁: Return Union AABB."""
        return AABB(self.min_corner, self.max_corner)
        
    def get_frequency_bound(self) -> float:
        """Invariant I₂."""
        return 1.0

    def _build_connection_map(self) -> Dict[Tuple[int, int], int]:
        """Builds a map of internal portals."""
        connection_map = {}
        n = len(self.children)
        
        # Precompute face centroids for all children
        centroids_list = []
        for child in self.children:
            v = child.vertices[child.face_indices] # [F, 3, 3]
            c = v.mean(dim=1) # [F, 3]
            centroids_list.append(c)
            
        # Compare
        for i in range(n):
            for j in range(i + 1, n):
                if not self._aabb_overlap(self.children[i], self.children[j]):
                    continue
                    
                c_i = centroids_list[i]
                c_j = centroids_list[j]
                
                diff = c_i.unsqueeze(1) - c_j.unsqueeze(0)
                dist_sq = (diff ** 2).sum(dim=-1)
                
                matches = torch.nonzero(dist_sq < 1e-8, as_tuple=False)
                
                for match in matches:
                    f_i, f_j = match[0].item(), match[1].item()
                    
                    n_i = self.children[i].normals[f_i]
                    n_j = self.children[j].normals[f_j]
                    
                    if torch.dot(n_i, n_j) < -0.99:
                        connection_map[(i, f_i)] = j
                        connection_map[(j, f_j)] = i
                        
        return connection_map

    def _aabb_overlap(self, c1, c2):
        min1, max1 = c1.min_corner, c1.max_corner
        min2, max2 = c2.min_corner, c2.max_corner
        return torch.all(max1 >= min2) and torch.all(max2 >= min1)

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """
        Invariant I₃: Traces rays through the compound volume (Virtual Boundary Logic).
        """
        cone = local_rays
        B = cone.origins.shape[0]
        
        # 1. Find Entry
        best_entry_t = torch.full((B,), float('inf'), device=self.device)
        entry_child_idx = torch.full((B,), -1, dtype=torch.long, device=self.device)
        
        for i, child in enumerate(self.children):
            t_enter, t_exit, hit_mask, enter_face, exit_face = self._intersect_convex(child, cone.origins, cone.directions)
            
            is_closer = (t_enter < best_entry_t) & hit_mask & (t_enter > 0)
            best_entry_t = torch.where(is_closer, t_enter, best_entry_t)
            entry_child_idx = torch.where(is_closer, torch.tensor(i, device=self.device), entry_child_idx)

        active_mask = entry_child_idx != -1
        
        current_origins = cone.origins + best_entry_t.unsqueeze(-1) * cone.directions
        current_child = entry_child_idx
        
        total_depth = torch.zeros((B,), device=self.device)
        
        max_steps = 32
        step = 0
        
        final_normals = torch.zeros_like(cone.directions)
        final_mask = torch.zeros_like(active_mask)
        
        loop_active = active_mask.clone()
        
        while loop_active.any() and step < max_steps:
            step += 1
            unique_children = torch.unique(current_child[loop_active])
            next_child = torch.full_like(current_child, -1)
            
            for child_idx in unique_children:
                if child_idx == -1: continue
                mask = (current_child == child_idx) & loop_active
                if not mask.any(): continue
                
                child = self.children[child_idx.item()]
                
                t_enter, t_exit, hit, enter_f, exit_f = self._intersect_convex(
                    child, 
                    current_origins[mask], 
                    cone.directions[mask]
                )
                
                total_depth[mask] += t_exit
                
                exit_points = current_origins[mask] + t_exit.unsqueeze(-1) * cone.directions[mask]
                current_origins[mask] = exit_points
                
                unique_faces = torch.unique(exit_f)
                batch_next_child = torch.full((mask.sum(),), -1, device=self.device, dtype=torch.long)
                
                for f in unique_faces:
                    key = (child_idx.item(), f.item())
                    neighbor = self.connection_map.get(key, -1)
                    
                    face_mask = (exit_f == f)
                    if neighbor != -1:
                        batch_next_child[face_mask] = neighbor
                    else:
                        final_normals[mask][face_mask] = child.normals[f]
                        final_mask[mask][face_mask] = True
                        
                next_child[mask] = batch_next_child
                
            has_neighbor = (next_child != -1) & loop_active
            current_child = torch.where(has_neighbor, next_child, current_child)
            loop_active = has_neighbor
            
        return RoutingTensor3D(
            next_direction=cone.directions,
            surface_normal=final_normals,
            geometric_depth=total_depth.unsqueeze(-1),
            hit_mask=final_mask,
            delta_omega=torch.ones((B, 1), device=self.device),
            material_id=torch.full((B, 1), self.material_id, device=self.device),
            angular_divergence=torch.zeros((B, 1), device=self.device)
        )

    def _intersect_convex(self, primitive, origins, directions):
        """Helper to get t_enter, t_exit and face indices."""
        n_dot_o = torch.matmul(origins, primitive.normals.t())
        n_dot_d = torch.matmul(directions, primitive.normals.t())
        dist_at_0 = n_dot_o + primitive.plane_d.unsqueeze(0)
        
        eps = 1e-6
        is_parallel = torch.abs(n_dot_d) < eps
        safe_denom = torch.where(is_parallel, torch.ones_like(n_dot_d), n_dot_d)
        t_intersect = -dist_at_0 / safe_denom
        
        is_entry = n_dot_d < -eps
        is_exit = n_dot_d > eps
        
        t_enter_c = torch.where(is_entry, t_intersect, torch.tensor(-float('inf'), device=self.device))
        t_exit_c = torch.where(is_exit, t_intersect, torch.tensor(float('inf'), device=self.device))
        
        max_t_enter, idx_enter = torch.max(t_enter_c, dim=1)
        min_t_exit, idx_exit = torch.min(t_exit_c, dim=1)
        
        miss_parallel = (is_parallel & (dist_at_0 > 0)).any(dim=1)
        hit = (max_t_enter <= min_t_exit) & (~miss_parallel)
        
        return max_t_enter, min_t_exit, hit, idx_enter, idx_exit

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        """Invariant I₄."""
        return 1.0

    def get_material_lipschitz(self) -> float:
        """Invariant I₅."""
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        """Invariant I₆."""
        return True

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """Spatial Lipschitz."""
        return torch.ones(len(x), device=self.device)

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        s_min = torch.full((x.shape[0],), float('inf'), device=self.device)
        for c in self.children:
            s = c.sdf(x)
            s_min = torch.min(s_min, s)
        return s_min
