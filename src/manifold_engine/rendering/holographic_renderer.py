"""
Holographic Renderer (Runtime Engine)
=====================================

The dedicated runtime engine for the HegriVRU.
Executes the Backward Causality Chain (Eye -> Hologram -> Light) using
trained Neural Holograms.

Architecture:
- Purely geometric intersections (AABB/Ray)
- Neural Network Inference for Optical Routing
- Zero Physics Simulation at Runtime

References:
- docs/WIGNER_HOLOGRAPHY_DEEP_DIVE.md
"""

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path

from src.manifold_engine.core.data_structures import WavePacket3D, AABB, RoutingTensor3D
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive

logger = logging.getLogger(__name__)

class HolographicRenderer:
    """
    Orchestrates the rendering of scenes composed of Neural Holograms.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scene_objects: List[NeuralHologramPrimitive] = []
        self.light_sources: List[Dict] = [] # Simple dicts for now
        self.max_bounces = 3 # Recursive depth
        
    def add_hologram(self, hologram: NeuralHologramPrimitive):
        """Add a trained hologram to the scene."""
        # Ensure it's on the right device
        if hologram.device != self.device:
            # We can't easily move the whole primitive, ideally it's created on device
            pass 
        self.scene_objects.append(hologram)
        
    def load_hologram(self, path: str):
        """Load a hologram from a .hegri file."""
        hologram = NeuralHologramPrimitive.load(path, device=self.device)
        self.add_hologram(hologram)
        
    def add_light(self, direction: Tuple[float, float, float], intensity: float = 1.0, color: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        """Add a directional light source."""
        d = torch.tensor(direction, device=self.device, dtype=torch.float32)
        d = d / torch.norm(d)
        self.light_sources.append({
            'direction': d, # Vector pointing TO light (or FROM? Standard is TO light for lighting)
            # In demo we used TO light. Let's stick to that.
            'intensity': intensity,
            'color': torch.tensor(color, device=self.device, dtype=torch.float32)
        })

    def render(self, width: int, height: int, camera_pose: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Render a frame using Recursive Backward Causality Tracing.
        
        Args:
            width, height: Resolution
            camera_pose: Dict with 'origin', 'forward', 'up', 'right' vectors
            
        Returns:
            [H, W, 3] RGB image tensor
        """
        logger.info(f"Rendering {width}x{height} frame with {len(self.scene_objects)} holograms...")
        
        # 1. Generate Primary Rays (The Demand)
        rays_o, rays_d = self._generate_camera_rays(width, height, camera_pose)
        N = rays_o.shape[0]
        
        # Global State Arrays (Size N)
        active_o = rays_o
        active_d = rays_d
        active_mask = torch.ones(N, dtype=torch.bool, device=self.device)
        accum_color = torch.zeros(N, 3, device=self.device)
        throughput = torch.ones(N, 1, device=self.device) # Intensity scalar (RGB later)
        
        # Recursive Bounce Loop
        for bounce in range(self.max_bounces):
            # If no rays active, stop
            if not active_mask.any():
                break
                
            # Filter to current active set for processing
            # We must map back to global N indices to update buffers
            # active_indices_global: indices in [0...N-1] that are active
            active_indices_global = torch.nonzero(active_mask, as_tuple=True)[0]
            
            current_o = active_o[active_indices_global]
            current_d = active_d[active_indices_global]
            M = current_o.shape[0] # Number of active rays
            
            # 2. Trace Scene (Intersection)
            # Find closest hit among all objects
            closest_t = torch.full((M,), float('inf'), device=self.device)
            closest_obj_idx = torch.full((M,), -1, dtype=torch.long, device=self.device)
            
            # Brute force check all objects
            for idx, obj in enumerate(self.scene_objects):
                t_enter, hit_mask = self._intersect_aabb(current_o, current_d, obj.bounds)
                
                # Update closest
                update = hit_mask & (t_enter < closest_t)
                closest_t[update] = t_enter[update]
                closest_obj_idx[update] = idx
            
            # Buffers for next bounce state (initialized to 0/False)
            # Size M (matching current active set)
            next_o_local = torch.zeros_like(current_o)
            next_d_local = torch.zeros_like(current_d)
            next_active_mask_local = torch.zeros(M, dtype=torch.bool, device=self.device)
            
            # 3. Process Hits (Inference)
            unique_hits = torch.unique(closest_obj_idx)
            
            for obj_idx in unique_hits:
                if obj_idx == -1: continue # Missed everything
                
                # Local indices (subset of M) hitting this object
                mask = (closest_obj_idx == obj_idx)
                local_indices = torch.nonzero(mask, as_tuple=True)[0]
                
                if len(local_indices) == 0: continue
                
                obj = self.scene_objects[obj_idx]
                
                # Gather Data
                p_hit = current_o[local_indices] + closest_t[local_indices].unsqueeze(1) * current_d[local_indices]
                d_in = current_d[local_indices]
                
                # Construct Query WavePacket
                wl = torch.full((len(local_indices), 1), 0.55, device=self.device)
                wp = WavePacket3D(
                    origins=p_hit, directions=d_in, wavelengths=wl,
                    spread_omega=torch.zeros(len(local_indices), 1, device=self.device),
                    optical_depth=torch.zeros(len(local_indices), 1, device=self.device),
                    phase=torch.zeros(len(local_indices), 1, device=self.device),
                    amplitude=torch.ones(len(local_indices), 1, device=self.device),
                    coherence_mask=torch.ones(len(local_indices), 1, device=self.device),
                    lumen_accum=torch.zeros(len(local_indices), 1, device=self.device),
                    lumen_threshold=0.01, device=self.device
                )
                
                # EXECUTE INFERENCE
                routing = obj.query_manifold(wp, torch.ones(len(local_indices), device=self.device))
                
                incoming_dir = routing.next_direction
                weight = routing.delta_omega
                
                # Determine Material Type
                mat_type = obj.metadata.get('type', 'diffuse')
                
                # Map local_indices (subset of M) to global_indices (subset of N)
                global_hit_indices = active_indices_global[local_indices]
                
                if mat_type == 'coherent':
                    # LENS: Teleport and Continue
                    # Update Throughput
                    throughput[global_hit_indices] *= weight
                    
                    # Update Next Ray State (in local M buffers)
                    # Start slightly offset to avoid self-intersection
                    # Note: 'geometric_depth' is distance through AABB. 
                    # But we want to start the new ray from the *exit point* (or entrance if reflection).
                    # The primitive returns `geometric_depth`.
                    # Ray start = hit_point + geometric_depth * direction?
                    # No, NeuralHologramPrimitive returns `next_direction` which is the refracted/reflected direction.
                    # If transmission, we assume it exits the volume.
                    # The primitive `query_manifold` calculates `exit_point = origins + geometric_depth * directions`.
                    # Wait, `query_manifold` returns `geometric_depth` which is just AABB traversal.
                    # But `next_direction` is the *output* direction.
                    # The new ray should start at the EXIT point of the AABB.
                    # `NeuralHologramPrimitive.query_manifold` computes `exit_point`.
                    # But `RoutingTensor3D` doesn't store `exit_point`.
                    # We can recompute it: origin + depth * input_dir (if going straight through)
                    # But refractive rays bend *inside*?
                    # Neural Hologram assumption: Teleportation.
                    # Ray enters at P_in, leaves at P_out.
                    # Currently `NeuralHologramPrimitive` calculates `geometric_depth` as straight line AABB depth.
                    # So `P_out = P_in + depth * D_in`.
                    # And the new ray starts at `P_out` with direction `D_out`.
                    
                    p_exit = p_hit + routing.geometric_depth * d_in
                    
                    next_o_local[local_indices] = p_exit + incoming_dir * 0.001
                    next_d_local[local_indices] = incoming_dir
                    next_active_mask_local[local_indices] = True
                    
                else:
                    # DIFFUSE (Snowman): Connect to Lights
                    # Terminate ray
                    
                    # Normal is usually `incoming_dir` (predicted normal) for diffuse
                    normal = incoming_dir
                    
                    lighting_accum = torch.zeros(len(local_indices), 3, device=self.device)
                    
                    for light in self.light_sources:
                        L = light['direction']
                        # Lambertian dot
                        dot = torch.sum(normal * L, dim=1, keepdim=True)
                        factor = torch.clamp(dot, min=0.0)
                        
                        contrib = factor * weight * light['intensity']
                        lighting_accum += contrib * light['color']
                    
                    # Add to global accumulator
                    accum_color[global_hit_indices] += lighting_accum * throughput[global_hit_indices]
                    
                    # Do NOT set next_active_mask (ray dies)
            
            # Update Global State for next iteration
            # We need to construct the new `active_mask` for N rays
            # And update `active_o/d` for those that remain active
            
            # Indices in M that survive
            continuing_indices_in_M = torch.nonzero(next_active_mask_local, as_tuple=True)[0]
            
            if len(continuing_indices_in_M) == 0:
                break # No rays continue
                
            # Map to global N
            continuing_indices_global = active_indices_global[continuing_indices_in_M]
            
            # Update State
            active_o[continuing_indices_global] = next_o_local[continuing_indices_in_M]
            active_d[continuing_indices_global] = next_d_local[continuing_indices_in_M]
            
            # Update Mask: Only continuing rays remain active. Others (misses or terminated) become false.
            new_mask = torch.zeros_like(active_mask)
            new_mask[continuing_indices_global] = True
            active_mask = new_mask
            
        return accum_color.view(height, width, 3)

    def _generate_camera_rays(self, W, H, pose):
        # Standard Pinhole Camera
        x = torch.linspace(-1, 1, W, device=self.device)
        y = torch.linspace(-1 * (H/W), 1 * (H/W), H, device=self.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        
        origin = pose['origin']
        forward = pose['forward']
        right = pose['right']
        up = pose['up']
        
        # Directions
        # D = Forward + u*Right + v*Up
        # This creates a frustum
        dirs = forward.view(1, 3) + \
               grid_x.flatten().unsqueeze(1) * right.view(1, 3) + \
               grid_y.flatten().unsqueeze(1) * up.view(1, 3)
               
        dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
        origins = origin.expand(dirs.shape[0], -1)
        
        return origins, dirs

    def _intersect_aabb(self, origins, dirs, bounds: AABB):
        inv_dir = 1.0 / (dirs + 1e-10)
        t0 = (bounds.min_corner - origins) * inv_dir
        t1 = (bounds.max_corner - origins) * inv_dir
        t_min = torch.min(t0, t1)
        t_max = torch.max(t0, t1)
        t_enter = torch.max(t_min, dim=1)[0]
        t_exit = torch.min(t_max, dim=1)[0]
        # Hit if t_enter <= t_exit and t_exit > 0
        # Use a small epsilon for t_exit to avoid self-intersection at 0
        hit = (t_enter <= t_exit) & (t_exit > 1e-4)
        
        # If start inside (t_enter < 0), use 0? Or use t_enter?
        # We usually want the first hit. If inside, t_enter is negative.
        # For AABB traversal, we want entry point. If inside, entry is origin.
        t_hit = torch.where(t_enter > 0, t_enter, torch.zeros_like(t_enter))
        
        return t_hit, hit
