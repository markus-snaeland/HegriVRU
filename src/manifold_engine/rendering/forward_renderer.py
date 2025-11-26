"""
Forward Holographic Renderer
============================

Implements the "Forward Illumination / Backward Query" rendering model.
Replaces recursive path tracing with direct hologram-to-hologram queries.

Architecture:
1. Primary Scan: Camera rays hit the nearest surface (Reflector).
2. Illumination Query: Surface asks all Emitters "What light do you send here?"
3. Transfer Query: Surface asks itself "How much of that light goes to the camera?"
4. Accumulation: Sum contributions.

Complexity: O(Pixels * Emitters), No recursion depth.
"""

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional

from src.manifold_engine.core.data_structures import WavePacket3D, AABB, IlluminationResult
from src.core.contracts import IHologram, IPrimitiveAnchor
from src.primitives.neural_emitter import NeuralEmitter
from src.primitives.neural_reflector import NeuralReflector

logger = logging.getLogger(__name__)

class ForwardRenderer:
    """
    Orchestrates the rendering of holographic scenes via forward illumination.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Scene Components
        self.emitters: List[NeuralEmitter] = []
        self.reflectors: List[NeuralReflector] = []
        
        # Background
        self.background_color = torch.tensor([0.0, 0.0, 0.0], device=self.device) # Black
        
    def add_emitter(self, emitter: NeuralEmitter):
        """Add a light source hologram."""
        emitter.network.to(self.device)
        self.emitters.append(emitter)
        
    def add_reflector(self, reflector: NeuralReflector):
        """Add a surface/object hologram."""
        reflector.network.to(self.device)
        self.reflectors.append(reflector)
        
    def trace_primary_rays(self, camera_rays: WavePacket3D) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Find the first intersection for camera rays.
        
        Returns:
            hit_mask: [N] boolean
            hit_points: [N, 3] world positions
            hit_normals: [N, 3] surface normals
            hit_reflector_indices: [N] index into self.reflectors (-1 if miss)
        """
        # Simple brute-force over reflectors for MVP
        # In production, use BVH
        
        N = camera_rays.origins.shape[0]
        
        closest_t = torch.full((N,), float('inf'), device=self.device)
        closest_idx = torch.full((N,), -1, dtype=torch.long, device=self.device)
        
        # We need to query each reflector to get precise intersection
        # NeuralReflector implements IPrimitiveAnchor (query_manifold)
        
        lod = torch.ones(N, device=self.device)
        
        # Accumulate hit data
        # Since query_manifold returns updated state, we need to track it.
        # But for Neural Holograms (AABB proxy), query_manifold might just be AABB hit?
        # NeuralReflector wraps a SIREN. Does it have geometry?
        # Usually Neural Hologram REPLACES geometry. So it acts as a volume/surface.
        # Its query_manifold should return intersection with its AABB or proxy geometry.
        # Let's assume NeuralReflector uses its AABB for intersection.
        
        # But wait, if it's just AABB, everything is a box.
        # A refined hologram might have an SDF or Alpha mask.
        # For MVP, let's assume AABB intersection is the "surface".
        # Or we use the attached geometry if available?
        # NeuralReflector IS the primitive.
        
        # If NeuralReflector.query_manifold implements AABB intersection:
        
        final_normals = torch.zeros(N, 3, device=self.device)
        
        for i, reflector in enumerate(self.reflectors):
            # Query routing (intersection)
            routing = reflector.query_manifold(camera_rays, lod)
            
            # Check hits
            hit = routing.hit_mask.squeeze() # [N]
            depth = routing.geometric_depth.squeeze() # [N]
            
            # Update closest
            # We need to handle the case where hit is False (depth might be garbage)
            mask = hit & (depth < closest_t)
            
            closest_t[mask] = depth[mask]
            closest_idx[mask] = i
            final_normals[mask] = routing.surface_normal[mask]
            
        hit_mask = closest_idx >= 0
        
        # Compute hit points
        # P = O + t * D
        hit_points = camera_rays.origins + closest_t.unsqueeze(1) * camera_rays.directions
        
        return hit_mask, hit_points, final_normals, closest_idx

    def gather_illumination(self, hit_points: torch.Tensor, hit_mask: torch.Tensor) -> IlluminationResult:
        """
        Query all emitters for light reaching the hit points.
        Accumulates light from all sources.
        """
        raise NotImplementedError("Implement in next step")

    def render(self, width: int, height: int, camera_pose: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Render a frame.
        """
        # 1. Generate Rays
        rays = self._generate_camera_rays(width, height, camera_pose)
        N = rays.origins.shape[0]
        
        # 2. Primary Trace
        hit_mask, hit_points, hit_normals, hit_indices = self.trace_primary_rays(rays)
        
        # Initialize Output
        final_color = torch.zeros(N, 3, device=self.device)
        
        # If no hits, return background
        if not hit_mask.any():
            return final_color.view(height, width, 3)
            
        # 3. Process Hits
        # Group by reflector to batch transfer queries?
        # Or query illumination for all hits first?
        
        # Step 3a: Illumination (All Emitters -> All Hit Points)
        # We only care about valid hits
        # But to keep tensor shapes aligned, we can pass everything or gather/scatter.
        # Gather/Scatter is better for sparse hits.
        
        active_indices = torch.nonzero(hit_mask, as_tuple=True)[0]
        active_points = hit_points[active_indices]
        active_normals = hit_normals[active_indices]
        active_view_dirs = -rays.directions[active_indices] # View is opposite to ray
        active_reflector_indices = hit_indices[active_indices]
        
        M = active_indices.shape[0]
        accumulated_radiance = torch.zeros(M, 3, device=self.device)
        
        # For each emitter
        for emitter in self.emitters:
            # Query Illumination
            # "What light do you send to these points?"
            light = emitter.illuminate(active_points)
            
            # Now we have light at each point.
            # We need to transfer it to the camera.
            # Who does the transfer? The reflector at that point.
            
            # We have different reflectors at different points.
            # We need to iterate unique reflectors present in the active set.
            
            unique_refs = torch.unique(active_reflector_indices)
            
            for ref_idx in unique_refs:
                # Mask for points belonging to this reflector
                ref_mask = (active_reflector_indices == ref_idx)
                
                if not ref_mask.any(): continue
                
                reflector = self.reflectors[ref_idx]
                
                # Extract subset for this reflector
                # We need to slice IlluminationResult fields
                sub_light = IlluminationResult(
                    intensity=light.intensity[ref_mask],
                    color=light.color[ref_mask],
                    incident_direction=light.incident_direction[ref_mask]
                )
                sub_view = active_view_dirs[ref_mask]
                sub_points = active_points[ref_mask]
                
                # Transfer Query
                # "Given this light, what goes to camera?"
                radiance = reflector.transfer(sub_points, sub_light, sub_view)
                
                # Accumulate
                # accumulated_radiance[ref_mask] += radiance
                # In-place update with boolean mask is tricky if indices don't match
                # accumulate directly into the dense tensor
                # We need global indices of these points relative to 'accumulated_radiance' (which is M long)
                
                # active_indices are global (N)
                # ref_mask is local to active_indices (M)
                
                accumulated_radiance[ref_mask] += radiance
                
        # Scatter back to image
        final_color[active_indices] = accumulated_radiance
        
        return final_color.view(height, width, 3)

    def _generate_camera_rays(self, W, H, pose):
        """Generate primary camera rays."""
        x = torch.linspace(-1, 1, W, device=self.device)
        y = torch.linspace(-1 * (H/W), 1 * (H/W), H, device=self.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        
        origin = pose['origin']
        forward = pose['forward']
        right = pose['right']
        up = pose['up']
        
        dirs = forward.view(1, 3) + \
               grid_x.flatten().unsqueeze(1) * right.view(1, 3) + \
               grid_y.flatten().unsqueeze(1) * up.view(1, 3)
               
        dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
        origins = origin.expand(dirs.shape[0], -1)
        
        # Dummy wavelength/etc
        N = W * H
        return WavePacket3D(
            origins=origins,
            directions=dirs,
            wavelengths=torch.full((N, 1), 0.55, device=self.device),
            spread_omega=torch.zeros(N, 1, device=self.device),
            optical_depth=torch.zeros(N, 1, device=self.device),
            phase=torch.zeros(N, 1, device=self.device),
            amplitude=torch.ones(N, 1, device=self.device),
            coherence_mask=torch.ones(N, 1, device=self.device),
            lumen_accum=torch.zeros(N, 1, device=self.device),
            lumen_threshold=0.01,
            device=self.device
        )

