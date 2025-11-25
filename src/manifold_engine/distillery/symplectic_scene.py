"""
Symplectic Scene Oracle
=======================

Orchestrates the "Phase Topology" Global Illumination system.
Aggregates individual primitive oracles into a unified scene manifold.

Implements:
- Manifold Erosion (Corridor Excavation)
- Conservative Hitzone Painting
- Scene-level Symplectic Flow Query

Reference: PHASE_TOPOLOGY_GI.md
"""

import torch
from torch import Tensor
from typing import List, Optional, Tuple, Set
import math

from src.core.contracts import ISymplecticOracle
from ..core.data_structures import (
    WavePacket3D, 
    RoutingTensor3D, 
    PhaseTopology,
    AABB
)

class SymplecticSceneOracle(ISymplecticOracle):
    """
    Scene-level oracle that manages the Phase Topology and routes queries 
    to underlying primitives.
    """
    
    def __init__(
        self, 
        primitives: List[ISymplecticOracle], 
        bounds: AABB, 
        resolution: Tuple[int, int, int] = (128, 128, 128),
        device: Optional[torch.device] = None
    ):
        """
        Initialize the scene oracle.
        
        Args:
            primitives: List of primitive oracles.
            bounds: Scene bounding box for the Phase Topology grid.
            resolution: Grid resolution (W, H, D).
            device: Computation device.
        """
        self.primitives = primitives
        self.bounds = bounds
        self.resolution = resolution
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize Phase Topology (The "Vacuum State")
        self.topology = self._init_topology()
        
    def _init_topology(self) -> PhaseTopology:
        """Initialize the Phase Topology grid (Vacuum State)."""
        W, H, D = self.resolution
        
        # Calculate grid spacing (assuming uniform for now, or max dim)
        size = self.bounds.size().to(self.device)
        max_dim = size.max()
        spacing = max_dim / max(W, H, D)
        
        return PhaseTopology(
            flow_density=torch.zeros((W, H, D, 1), device=self.device),
            flow_direction=torch.zeros((W, H, D, 3), device=self.device),
            phase_variance=torch.zeros((W, H, D, 1), device=self.device),
            grid_origin=self.bounds.min_corner.to(self.device),
            grid_spacing=spacing.item(),
            corridor_mask=torch.zeros((W, H, D, 1), dtype=torch.bool, device=self.device)
        )

    def query_flow(self, query: WavePacket3D) -> RoutingTensor3D:
        """
        Trace rays against the scene.
        Currently implements linear search (O(N)). 
        TODO: Implement BVH for O(log N).
        """
        B = len(query)

        # Track closest hit depth per ray (flat for easier masking)
        closest_depth = torch.full((B,), float('inf'), device=self.device)
        closest_hit_mask = torch.zeros((B,), dtype=torch.bool, device=self.device)

        # Accumulators seeded with "miss" defaults
        final_next_dir = query.directions.detach().clone()
        final_normal = torch.zeros_like(query.directions)
        final_delta_omega = torch.zeros((B, 1), device=self.device)
        final_material_id = torch.full((B, 1), -1, dtype=torch.long, device=self.device)
        final_divergence = torch.zeros((B, 1), device=self.device)
        
        for primitive in self.primitives:
            # Query each primitive
            # Note: This assumes primitives handle "misses" gracefully 
            # or we need a way to check intersection before full query.
            # For now, we assume query_flow returns valid routing with hit_mask.
            
            routing = primitive.query_flow(query)
            
            # Check for closer hits
            # We need geometric depth from the routing result
            # Assuming routing.geometric_depth is the distance to intersection
            
            hit = routing.hit_mask.bool()
            if hit.dim() > 1:
                hit = hit.squeeze(-1)
            depth = routing.geometric_depth.squeeze(-1)

            is_closer = hit & (depth < closest_depth)
            if not is_closer.any():
                continue

            indices = torch.nonzero(is_closer, as_tuple=False).squeeze(-1)
            closest_depth[indices] = depth[indices]
            closest_hit_mask[indices] = True

            final_next_dir[indices] = routing.next_direction[indices]
            final_normal[indices] = routing.surface_normal[indices]
            final_delta_omega[indices] = routing.delta_omega[indices]
            final_material_id[indices] = routing.material_id[indices]

            if routing.angular_divergence is not None:
                final_divergence[indices] = routing.angular_divergence[indices]
        
        geom_depth = closest_depth.unsqueeze(-1)
        if (~closest_hit_mask).any():
            miss_idx = torch.nonzero(~closest_hit_mask, as_tuple=False).squeeze(-1)
            geom_depth[miss_idx] = 0.0
            final_next_dir[miss_idx] = query.directions[miss_idx]
            final_delta_omega[miss_idx] = 0.0
            final_material_id[miss_idx] = -1
            final_divergence[miss_idx] = 0.0

        assert final_next_dir.shape == (B, 3), f"final_next_dir bad shape {final_next_dir.shape}"
        assert final_normal.shape == (B, 3), f"final_normal bad shape {final_normal.shape}"
        assert geom_depth.shape == (B, 1), f"geometric depth bad shape {geom_depth.shape}"
        assert final_delta_omega.shape == (B, 1)
        assert final_material_id.shape == (B, 1)
        assert final_divergence.shape == (B, 1)
        
        return RoutingTensor3D(
            next_direction=final_next_dir,
            surface_normal=final_normal,
            geometric_depth=geom_depth,
            hit_mask=closest_hit_mask,
            delta_omega=final_delta_omega,
            material_id=final_material_id,
            angular_divergence=final_divergence
        )

    def excavate_corridors(
        self, 
        emitters: WavePacket3D, 
        sensor_view: WavePacket3D
    ) -> PhaseTopology:
        """
        Build the Phase Topology by tracing light paths.
        
        1. Trace from emitters (Photon Mapping style) or
        2. Trace from sensor (Path Tracing style) and cache.
        
        For "Manifold Erosion", we typically trace from emitters to find 
        valid paths to the sensor (or general light distribution).
        """
        # 1. Trace from emitters into the scene
        # For simplicity, we just trace one bounce and rasterize the rays into the grid.
        
        # Query scene flow
        routing = self.query_flow(emitters)
        
        # Filter hits
        hits = routing.hit_mask
        if not hits.any():
            return self.topology
            
        # 2. Rasterize paths into the grid (Voxelization)
        # This is a simplified "splatting" of light paths.
        
        # Convert hit positions to grid coordinates
        # Position = Origin + Direction * Depth
        hit_positions = emitters.origins[hits] + emitters.directions[hits] * routing.geometric_depth[hits]
        
        # Normalize to [0, resolution]
        grid_pos = (hit_positions - self.topology.grid_origin) / self.topology.grid_spacing
        grid_indices = grid_pos.long()
        
        # Filter out of bounds
        W, H, D = self.resolution
        valid_indices = (
            (grid_indices[:, 0] >= 0) & (grid_indices[:, 0] < W) &
            (grid_indices[:, 1] >= 0) & (grid_indices[:, 1] < H) &
            (grid_indices[:, 2] >= 0) & (grid_indices[:, 2] < D)
        )
        
        valid_grid_indices = grid_indices[valid_indices]
        
        if len(valid_grid_indices) > 0:
            # Accumulate density (simple counting for now)
            # In a real system, we'd use scatter_add and weight by flux
            
            # Flatten indices for scatter
            flat_indices = (
                valid_grid_indices[:, 0] * H * D + 
                valid_grid_indices[:, 1] * D + 
                valid_grid_indices[:, 2]
            )
            
            # Update Density
            # We add a constant amount for each hit (representing flux)
            # TODO: Weight by emitter intensity
            self.topology.flow_density.view(-1).scatter_add_(
                0, flat_indices, torch.ones_like(flat_indices, dtype=torch.float32)
            )
            
            # Update Direction (Average flow)
            # This is harder with scatter, usually requires running average.
            # For now, we just mark the corridor mask.
            self.topology.corridor_mask.view(-1).scatter_(
                0, flat_indices, torch.ones_like(flat_indices, dtype=torch.bool)
            )
            
        return self.topology

    def paint_hitzone(
        self, 
        sensor_rays: WavePacket3D, 
        contributor_set: Set[ISymplecticOracle]
    ) -> Set[ISymplecticOracle]:
        """
        Conservative Hitzone Painting.
        
        Identifies all primitives that *could* contribute to the sensor rays,
        considering the "thick ray" nature (epsilon).
        """
        # For each primitive, check if it intersects the "thick" sensor rays.
        # This delegates to the primitive's own paint_hitzone if possible,
        # or does a conservative bound check.
        
        for primitive in self.primitives:
            # We can use the primitive's paint_hitzone method
            # which should handle the "thick ray" logic (e.g. cone intersection)
            primitive.paint_hitzone(sensor_rays, contributor_set)
            
        return contributor_set
    
    def get_computational_cost(self) -> float:
        """
        Return average query time in seconds.
        Aggregates cost from all primitives.
        """
        total_cost = 0.0
        count = 0
        for p in self.primitives:
            cost = p.get_computational_cost()
            if cost > 0:
                total_cost += cost
                count += 1
        
        return total_cost / count if count > 0 else 0.0

    def get_statistics(self) -> dict:
        """Return aggregated statistics."""
        stats = {
            'primitive_count': len(self.primitives),
            'avg_primitive_cost_us': self.get_computational_cost() * 1e6
        }
        return stats
