"""
Adaptive Phase-Space Sampling
=============================

Implements rigorous "Ticket Price" sampling for Neural Hologram training.
Ensures comprehensive coverage of the 4D phase space (position x direction)
with adaptive refinement based on the optical Jacobian (delta_omega).

Key Features:
1. AABB Face Sampling: Stratified grid on all 6 faces.
2. Angular Sampling: Hemispherical coverage at each spatial point.
3. Adaptive Refinement: Higher density where output angle changes rapidly.
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict

from src.manifold_engine.core.data_structures import WavePacket3D, AABB, RoutingTensor3D
from src.core.contracts import IPrimitiveAnchor

@dataclass
class SamplingConfig:
    """Configuration for adaptive phase-space sampling."""
    # Spatial
    spatial_samples_per_face: int = 32  # 32x32 grid per face
    
    # Angular
    angular_samples_per_point: int = 64 # Rays per spatial point
    
    # Adaptive
    use_adaptive: bool = True
    refinement_passes: int = 2
    jacobian_threshold: float = 2.0 # Refine if delta_omega > this
    variance_threshold: float = 0.1 # Refine if neighbor variance > this
    
    # Spectral
    wavelengths: List[float] = None # Default: [0.55e-6]
    
    # System
    device: torch.device = None

    def __post_init__(self):
        if self.wavelengths is None:
            self.wavelengths = [0.55e-6] # Green
        if self.device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PhaseSpaceSampler:
    """
    Generates comprehensive training data for Neural Holograms.
    """
    
    def __init__(self, primitive: IPrimitiveAnchor, config: SamplingConfig = None):
        self.primitive = primitive
        self.config = config or SamplingConfig()
        self.device = self.config.device
        
    def generate_pilot_batch(self) -> WavePacket3D:
        """
        Generate initial coarse sampling of the phase space.
        - Stratified sampling on AABB faces.
        - Hemispherical sampling for directions.
        """
        bounds = self.primitive.get_spatial_bound()
        min_c = bounds.min_corner.to(self.device)
        max_c = bounds.max_corner.to(self.device)
        
        all_origins = []
        all_directions = []
        all_wavelengths = []
        
        # 6 Faces of AABB
        # 0: -X (left), 1: +X (right)
        # 2: -Y (bottom), 3: +Y (top)
        # 4: -Z (back), 5: +Z (front)
        
        dims = [0, 0, 1, 1, 2, 2]
        normals = [
            [-1, 0, 0], [1, 0, 0],
            [0, -1, 0], [0, 1, 0],
            [0, 0, -1], [0, 0, 1]
        ]
        
        for i in range(6):
            dim = dims[i]
            normal = torch.tensor(normals[i], dtype=torch.float32, device=self.device)
            
            # Generate points on face
            origins = self._sample_face(min_c, max_c, dim, normals[i][dim] > 0)
            num_points = origins.shape[0]
            
            # Generate directions (hemisphere pointing INWARD = opposite to normal)
            # We want directions d such that dot(d, -normal) > 0
            # or dot(d, normal) < 0
            
            # We expand each origin by N_angular directions
            batch_origins = origins.repeat_interleave(self.config.angular_samples_per_point, dim=0)
            
            batch_dirs = self._sample_hemisphere(
                -normal, # Inward direction
                num_points, 
                self.config.angular_samples_per_point
            )
            
            all_origins.append(batch_origins)
            all_directions.append(batch_dirs)
            
        # Concatenate all faces
        origins = torch.cat(all_origins, dim=0)
        directions = torch.cat(all_directions, dim=0)
        num_total = origins.shape[0]
        
        # Wavelengths (randomly assigned from config list for now, or stratified?)
        # Let's just pick random for pilot
        wl_indices = torch.randint(0, len(self.config.wavelengths), (num_total,), device=self.device)
        wavelength_tensor = torch.tensor(self.config.wavelengths, device=self.device)
        wavelengths = wavelength_tensor[wl_indices].unsqueeze(1)
        
        # Construct WavePacket
        return WavePacket3D(
            origins=origins,
            directions=directions,
            wavelengths=wavelengths,
            spread_omega=torch.zeros(num_total, 1, device=self.device),
            optical_depth=torch.zeros(num_total, 1, device=self.device),
            phase=torch.zeros(num_total, 1, device=self.device),
            amplitude=torch.ones(num_total, 1, device=self.device),
            coherence_mask=torch.ones(num_total, 1, device=self.device),
            lumen_accum=torch.zeros(num_total, 1, device=self.device),
            lumen_threshold=0.01,
            device=self.device
        )

    def _sample_face(self, min_c: torch.Tensor, max_c: torch.Tensor, fixed_dim: int, is_max: bool) -> torch.Tensor:
        """Generate stratified grid on a specific AABB face."""
        u_dim = (fixed_dim + 1) % 3
        v_dim = (fixed_dim + 2) % 3
        
        N = self.config.spatial_samples_per_face
        
        # Stratified grid
        u = torch.linspace(min_c[u_dim], max_c[u_dim], N, device=self.device)
        v = torch.linspace(min_c[v_dim], max_c[v_dim], N, device=self.device)
        
        # Add jitter?
        du = (max_c[u_dim] - min_c[u_dim]) / N
        dv = (max_c[v_dim] - min_c[v_dim]) / N
        
        grid_v, grid_u = torch.meshgrid(v, u, indexing='ij')
        
        # Add jitter
        jitter_u = (torch.rand_like(grid_u) - 0.5) * du
        jitter_v = (torch.rand_like(grid_v) - 0.5) * dv
        
        grid_u = grid_u + jitter_u
        grid_v = grid_v + jitter_v
        
        # Flatten
        flat_u = grid_u.flatten()
        flat_v = grid_v.flatten()
        num_points = flat_u.shape[0]
        
        points = torch.zeros(num_points, 3, device=self.device)
        points[:, u_dim] = flat_u
        points[:, v_dim] = flat_v
        
        fixed_val = max_c[fixed_dim] if is_max else min_c[fixed_dim]
        points[:, fixed_dim] = fixed_val
        
        return points

    def _sample_hemisphere(self, normal: torch.Tensor, num_points: int, samples_per_point: int) -> torch.Tensor:
        """
        Generate cosine-weighted hemisphere samples around normal.
        Returns [num_points * samples_per_point, 3] directions.
        """
        total_samples = num_points * samples_per_point
        
        # 1. Generate samples on Z-up hemisphere
        # Cosine weighted sampling: theta = acos(sqrt(rand))
        # phi = 2 * pi * rand
        
        u1 = torch.rand(total_samples, device=self.device)
        u2 = torch.rand(total_samples, device=self.device)
        
        r = torch.sqrt(u1)
        theta = 2 * np.pi * u2
        
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        z = torch.sqrt(torch.clamp(1 - u1, min=0)) # z = sqrt(1 - r^2) = sqrt(1 - u1)
        
        local_dirs = torch.stack([x, y, z], dim=1)
        
        # 2. Rotate to align Z with normal
        # We need a rotation for EACH point (since normal is constant for a face, this is easy)
        # But normal is just one vector here.
        
        # Construct basis from normal
        # tangent, bitangent
        
        # Arbitrary up vector (not parallel to normal)
        up = torch.tensor([0., 1., 0.], device=self.device)
        if torch.abs(normal[1]) > 0.9:
            up = torch.tensor([1., 0., 0.], device=self.device)
            
        tangent = torch.cross(normal, up)
        tangent = tangent / torch.norm(tangent)
        bitangent = torch.cross(normal, tangent)
        
        # Rotation matrix [3, 3]
        # Columns are T, B, N
        R = torch.stack([tangent, bitangent, normal], dim=1)
        
        # Rotate: D_world = R * D_local
        # [N, 3] = [N, 3] @ [3, 3]
        world_dirs = local_dirs @ R.T
        
        return world_dirs

    def analyze_batch(self, inputs: WavePacket3D, outputs: RoutingTensor3D) -> Dict[str, torch.Tensor]:
        """
        Analyze simulation results to find high-variance/high-Jacobian regions.
        Returns metrics and mask of regions needing refinement.
        """
        # 1. Jacobian Analysis (delta_omega)
        # delta_omega tells us how much the solid angle changed.
        # Large delta_omega (> 1) means focusing (caustics).
        # Small delta_omega (< 1) means spreading.
        # We care about rapid CHANGES in direction, which often correlates with extreme delta_omega.
        
        jacobian = outputs.delta_omega.squeeze() # [N]
        jacobian_mask = jacobian > self.config.jacobian_threshold
        
        # 2. Local Variance Analysis (Neighboring Rays)
        # We want to find where output direction varies rapidly w.r.t input.
        # Since inputs are not strictly grid-ordered in the flat batch, this is tricky.
        # However, we generated them in blocks: (Face -> Point -> Hemisphere).
        # The inner loop is the hemisphere.
        # We can look at variance within each "Point's Hemisphere".
        
        # Reshape to [Num_Points, Samples_Per_Point, 3]
        N_total = inputs.directions.shape[0]
        K = self.config.angular_samples_per_point
        M = N_total // K
        
        # Output directions [M, K, 3]
        out_dirs = outputs.next_direction.view(M, K, 3)
        
        # Compute variance of directions within each bundle
        # Var = Mean( ||d - d_mean||^2 )
        mean_dir = out_dirs.mean(dim=1, keepdim=True)
        mean_dir = mean_dir / (torch.norm(mean_dir, dim=2, keepdim=True) + 1e-8)
        
        # Angular distance approx: 1 - cos(theta)
        # Variance of dot products? 
        # Or just variance of components.
        var_dirs = ((out_dirs - mean_dir) ** 2).sum(dim=2).mean(dim=1) # [M]
        
        # If variance is high, it means this spatial point sees a complex angular mapping
        # (e.g. edge of a lens, or a scattering volume).
        # We should refine this SPATIAL point (sample more angles? or more spatial neighbors?)
        # Here we flag the whole bundle.
        
        variance_mask_M = var_dirs > self.config.variance_threshold # [M]
        
        # Expand mask back to N
        variance_mask = variance_mask_M.repeat_interleave(K)
        
        # Combine masks
        refine_mask = jacobian_mask | variance_mask
        
        return {
            'jacobian': jacobian,
            'variance': var_dirs, # [M]
            'refine_mask': refine_mask, # [N] - Ray-wise mask
            'spatial_refine_mask': variance_mask_M # [M] - Point-wise mask
        }

    def subdivide_and_resample(self, parent_rays: WavePacket3D, refine_mask: torch.Tensor) -> WavePacket3D:
        """
        Generate dense ray batch in regions identified by refine_mask.
        Spawns 4 sub-rays for each flagged ray (2x2 refinement in phase space).
        """
        num_refine = refine_mask.sum().item()
        if num_refine == 0:
            return None
            
        # Extract parent rays
        indices = torch.nonzero(refine_mask, as_tuple=True)[0]
        parents = parent_rays[indices] # [M]
        
        # Parameters for subdivision
        # We want to span the "gap" between samples.
        # Estimate gap size?
        # Spatial: L / N_spatial
        # Angular: 2pi / N_angular
        
        # Let's use a fixed small epsilon relative to the bounds
        bounds = self.primitive.get_spatial_bound()
        size = (bounds.max_corner - bounds.min_corner).max()
        
        spatial_eps = size / (self.config.spatial_samples_per_face * 2)
        angular_eps = 0.1 # Radians (~6 degrees)
        
        # Generate 4 children per parent
        # 2 spatial offsets x 2 angular offsets?
        # Or just random jitter?
        # Let's do random jitter within the Voronoi cell
        
        M = len(indices)
        K = 4 # Expansion factor
        
        # Repeat parents [M * K]
        origins = parents.origins.repeat_interleave(K, dim=0)
        directions = parents.directions.repeat_interleave(K, dim=0)
        wavelengths = parents.wavelengths.repeat_interleave(K, dim=0)
        
        # Jitter
        # Spatial: uniform in [-eps, eps]
        # We should ideally constrain to the face manifold, but small 3D jitter is okay for volumetric queries
        # or if we project back to face.
        # For now, 3D jitter is simplest.
        jitter_pos = (torch.rand_like(origins) - 0.5) * 2 * spatial_eps
        new_origins = origins + jitter_pos
        
        # Angular: add random vector and re-normalize
        # D_new = normalize(D + eps * rand_vec)
        jitter_dir = (torch.rand_like(directions) - 0.5) * 2 * angular_eps
        new_directions = directions + jitter_dir
        new_directions = new_directions / (torch.norm(new_directions, dim=1, keepdim=True) + 1e-8)
        
        return WavePacket3D(
            origins=new_origins,
            directions=new_directions,
            wavelengths=wavelengths,
            spread_omega=torch.zeros(M*K, 1, device=self.device),
            optical_depth=torch.zeros(M*K, 1, device=self.device),
            phase=torch.zeros(M*K, 1, device=self.device),
            amplitude=torch.ones(M*K, 1, device=self.device),
            coherence_mask=torch.ones(M*K, 1, device=self.device),
            lumen_accum=torch.zeros(M*K, 1, device=self.device),
            lumen_threshold=0.01,
            device=self.device
        )

