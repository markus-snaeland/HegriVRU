"""
Analytic Prism Primitive with Dispersion
========================================

Implements a triangular prism with exact analytic routing and dispersion support.
"""

import torch
import numpy as np
from typing import Optional, Tuple

from src.core.contracts import IPrimitiveAnchor
from src.primitives.csg_core import IntervalResult
from manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

class AnalyticPrism3D(IPrimitiveAnchor):
    """
    3D Triangular Prism with Dispersion.
    
    Defined by an equilateral triangle base in the XY plane, extruded along Z.
    Supports Cauchy dispersion for rainbow generation.
    
    Attributes:
        radius: Circumradius of the equilateral triangle base
        height: Extrusion height along Z axis (centered at 0)
        cauchy_A: Cauchy dispersion coefficient A (base index)
        cauchy_B: Cauchy dispersion coefficient B (dispersion strength)
    """
    
    def __init__(
        self,
        radius: float,
        height: float,
        cauchy_A: float = 1.5046, # BK7 approx
        cauchy_B: float = 0.0042, # BK7 approx (um^2)
        material_id: int = 0,
        device: Optional[torch.device] = None
    ):
        self.device = device or torch.device('cpu')
        self.radius = torch.tensor(radius, device=self.device, dtype=torch.float32)
        self.height = torch.tensor(height, device=self.device, dtype=torch.float32)
        self.cauchy_A = torch.tensor(cauchy_A, device=self.device, dtype=torch.float32)
        self.cauchy_B = torch.tensor(cauchy_B, device=self.device, dtype=torch.float32)
        self.material_id_val = material_id
        
        # Define plane normals for equilateral triangle
        # Pointing OUTWARDS
        # Triangle vertices (CCW):
        # v0: (r, 0) -> angle 0? No, usually flat bottom or flat top.
        # Let's align flat bottom parallel to X axis.
        # Angles: 90, 210, 330 degrees?
        # Let's use standard orientation: Top vertex at (0, r)
        # v0 = (0, r)
        # v1 = (r * cos(210), r * sin(210)) = (-r*sqrt(3)/2, -r/2)
        # v2 = (r * cos(330), r * sin(330)) = (r*sqrt(3)/2, -r/2)
        
        # Normals:
        # n0 (v1->v2): (0, -1)
        # n1 (v2->v0): (sqrt(3)/2, 1/2)
        # n2 (v0->v1): (-sqrt(3)/2, 1/2)
        
        self.normals_2d = torch.tensor([
            [0.0, -1.0],
            [np.sqrt(3)/2, 0.5],
            [-np.sqrt(3)/2, 0.5]
        ], device=self.device, dtype=torch.float32)
        
        # Distances from origin to planes (d = dot(p, n))
        # For equilateral triangle centered at 0?
        # Centroid of vertices above is (0, 0).
        # Distance to edges is r/2 (apothem).
        self.plane_d = self.radius * 0.5

    def get_ior(self, wavelengths: torch.Tensor) -> torch.Tensor:
        """Calculate IOR using Cauchy equation: n = A + B/lambda^2"""
        # wavelengths in meters. Cauchy B usually in um^2.
        # Convert lambda to microns
        lam_um = wavelengths * 1e6
        return self.cauchy_A + self.cauchy_B / (lam_um**2 + 1e-8)

    def get_spatial_bound(self) -> AABB:
        # Bounds of equilateral triangle with circumradius r
        # Y range: [-r/2, r]
        # X range: [-r*sqrt(3)/2, r*sqrt(3)/2]
        r = self.radius
        h = self.height
        min_pt = torch.tensor([-r*np.sqrt(3)/2, -r*0.5, -h/2], device=self.device)
        max_pt = torch.tensor([r*np.sqrt(3)/2, r, h/2], device=self.device)
        return AABB(min_pt, max_pt)

    def get_frequency_bound(self) -> float:
        return 200.0 # Higher due to sharp edges

    def get_intervals(self, origins: torch.Tensor, directions: torch.Tensor) -> IntervalResult:
        """
        Compute intersection intervals for prism.
        Intersection of 3 infinite planes (prism sides) + 2 cap planes (Z).
        """
        N = origins.shape[0]
        inf = float('inf')
        
        t_enter = torch.full((N, 1), -inf, device=self.device) # Max of entries
        t_exit = torch.full((N, 1), inf, device=self.device)   # Min of exits
        
        # 1. Side Planes (Infinite Prism)
        # Plane equation: dot(p, n) = d  -> dot(o + t*d, n) = d
        # t = (d - dot(o, n)) / dot(dir, n)
        
        for i in range(3):
            n = self.normals_2d[i] # [2]
            d_plane = self.plane_d
            
            # Dot products (2D XY)
            o_dot_n = origins[:, 0] * n[0] + origins[:, 1] * n[1]
            dir_dot_n = directions[:, 0] * n[0] + directions[:, 1] * n[1]
            
            # Avoid parallel
            valid = torch.abs(dir_dot_n) > 1e-6
            
            t = (d_plane - o_dot_n) / (dir_dot_n + 1e-10)
            t = t.unsqueeze(-1) # [N] -> [N, 1]
            
            # If denom > 0, normal faces ray -> Exiting
            # If denom < 0, normal opposes ray -> Entering
            
            # Entering: t is a lower bound for interval
            entering_mask = (valid & (dir_dot_n < 0)).unsqueeze(-1)
            t_enter = torch.where(entering_mask, torch.maximum(t_enter, t), t_enter)
            
            # Exiting: t is an upper bound
            exiting_mask = (valid & (dir_dot_n > 0)).unsqueeze(-1)
            t_exit = torch.where(exiting_mask, torch.minimum(t_exit, t), t_exit)

        # 2. Z Caps
        # Z = h/2 and Z = -h/2
        # Normal (0,0,1) and (0,0,-1)
        
        # Top cap (Z=h/2, n=(0,0,1))
        # t = (h/2 - o.z) / d.z
        dz = directions[:, 2]
        oz = origins[:, 2]
        valid_z = torch.abs(dz) > 1e-6
        
        t_top = ((self.height/2 - oz) / (dz + 1e-10)).unsqueeze(-1)
        
        # If dz > 0, exiting top
        # If dz < 0, entering top
        entering_top = (valid_z & (dz < 0)).unsqueeze(-1)
        exiting_top = (valid_z & (dz > 0)).unsqueeze(-1)
        t_enter = torch.where(entering_top, torch.maximum(t_enter, t_top), t_enter)
        t_exit = torch.where(exiting_top, torch.minimum(t_exit, t_top), t_exit)
        
        # Bottom cap (Z=-h/2, n=(0,0,-1))
        # t = (-h/2 - o.z) / d.z
        t_bot = ((-self.height/2 - oz) / (dz + 1e-10)).unsqueeze(-1)
        
        # If dz > 0, entering bottom (going up)
        # If dz < 0, exiting bottom (going down)
        entering_bot = (valid_z & (dz > 0)).unsqueeze(-1)
        exiting_bot = (valid_z & (dz < 0)).unsqueeze(-1)
        t_enter = torch.where(entering_bot, torch.maximum(t_enter, t_bot), t_enter)
        t_exit = torch.where(exiting_bot, torch.minimum(t_exit, t_bot), t_exit)
        
        # Finalize
        hit_mask = (t_enter <= t_exit) & (t_exit > 0)
        
        # If inside (t_enter < 0), set t_enter to 0? Or keep negative?
        # Standard is t_enter.
        
        t_enter = torch.where(hit_mask, t_enter, torch.tensor(inf, device=self.device))
        t_exit = torch.where(hit_mask, t_exit, torch.tensor(inf, device=self.device))
        
        return IntervalResult(
            t_enter=t_enter,
            t_exit=t_exit,
            hit_mask=hit_mask
        )

    def get_normal(self, points: torch.Tensor) -> torch.Tensor:
        """Compute normal at surface points."""
        # Determine which face is closest
        
        # 3 Side planes
        d0 = torch.abs(points[:, 0]*self.normals_2d[0,0] + points[:, 1]*self.normals_2d[0,1] - self.plane_d)
        d1 = torch.abs(points[:, 0]*self.normals_2d[1,0] + points[:, 1]*self.normals_2d[1,1] - self.plane_d)
        d2 = torch.abs(points[:, 0]*self.normals_2d[2,0] + points[:, 1]*self.normals_2d[2,1] - self.plane_d)
        
        # 2 Caps
        d_top = torch.abs(points[:, 2] - self.height/2)
        d_bot = torch.abs(points[:, 2] + self.height/2)
        
        # Stack distances
        dists = torch.stack([d0, d1, d2, d_top, d_bot], dim=1) # [N, 5]
        min_idx = torch.argmin(dists, dim=1) # [N]
        
        normals = torch.zeros_like(points)
        
        # Side normals (z=0)
        n0 = torch.cat([self.normals_2d[0], torch.tensor([0.], device=self.device)])
        n1 = torch.cat([self.normals_2d[1], torch.tensor([0.], device=self.device)])
        n2 = torch.cat([self.normals_2d[2], torch.tensor([0.], device=self.device)])
        n_top = torch.tensor([0., 0., 1.], device=self.device)
        n_bot = torch.tensor([0., 0., -1.], device=self.device)
        
        normals_lookup = torch.stack([n0, n1, n2, n_top, n_bot], dim=0) # [5, 3]
        
        return normals_lookup[min_idx]

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """Exact analytic routing with dispersion."""
        o = local_rays.origins
        d = local_rays.directions
        lam = local_rays.wavelengths
        
        # 1. Intersect
        intervals = self.get_intervals(o, d)
        t_enter = intervals.t_enter  # [N, 1]
        t_exit = intervals.t_exit    # [N, 1]
        hit_mask_intervals = intervals.hit_mask  # [N, 1] or [N, K]
        
        # Collapse to single boolean per ray
        if hit_mask_intervals.dim() > 1:
            hit_mask = hit_mask_intervals.any(dim=1)  # [N]
        else:
            hit_mask = hit_mask_intervals.squeeze(-1)  # [N]
        
        # Use entry if positive, else exit (inside)
        epsilon = 1e-5
        # Take first interval's t_enter/t_exit
        t_enter_single = t_enter[:, 0] if t_enter.dim() > 1 else t_enter.squeeze(-1)
        t_exit_single = t_exit[:, 0] if t_exit.dim() > 1 else t_exit.squeeze(-1)
        
        t = torch.where(t_enter_single > epsilon, t_enter_single, t_exit_single)
        t = torch.where(hit_mask, t, torch.tensor(float('inf'), device=self.device))
        t = t.unsqueeze(-1)  # [N, 1] for broadcasting
        
        # Debug shapes
        # print(f"DEBUG: o={o.shape}, d={d.shape}, t={t.shape}")
        
        hit_p = o + t * d
        normal = self.get_normal(hit_p)
        
        # Safe normal
        safe_normal = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand_as(normal)
        normal = torch.where(hit_mask.unsqueeze(-1), normal, safe_normal)
        
        # 2. Snell's Law with Dispersion
        n_ext = 1.0
        n_int = self.get_ior(lam) # [N, 1]
        
        cos_i = -torch.sum(d * normal, dim=1, keepdim=True)
        entering = cos_i > 0
        
        n1 = torch.where(entering, torch.tensor(n_ext, device=self.device), n_int)
        n2 = torch.where(entering, n_int, torch.tensor(n_ext, device=self.device))
        
        normal_oriented = torch.where(entering, normal, -normal)
        cos_i = torch.abs(cos_i)
        
        eta = n1 / n2
        sin_i_sq = 1 - cos_i**2
        sin_t_sq = eta**2 * sin_i_sq
        
        tir_mask = (sin_t_sq > 1.0 - epsilon).squeeze()
        
        cos_t = torch.sqrt(torch.clamp(1 - sin_t_sq, min=0.0))
        refracted = eta * d + (eta * cos_i - cos_t) * normal_oriented
        refracted = refracted / (torch.norm(refracted, dim=1, keepdim=True) + epsilon)
        
        reflected = d - 2 * (d * normal_oriented).sum(dim=1, keepdim=True) * normal_oriented
        
        if tir_mask.dim() == 0:
            next_direction = reflected if tir_mask else refracted
        else:
            next_direction = torch.where(tir_mask.unsqueeze(-1), reflected, refracted)
            
        # Output
        next_direction = torch.where(hit_mask.unsqueeze(-1), next_direction, d)
        t_safe = torch.where(torch.isinf(t), torch.zeros_like(t), t)
        
        mat_id_tensor = torch.full((len(o), 1), self.material_id_val, dtype=torch.long, device=self.device)
        
        # Debug shapes
        # print(f"Prism DEBUG: next_direction={next_direction.shape}, normal={normal.shape}, t_safe={t_safe.shape}, hit_mask={hit_mask.shape}")
        
        return RoutingTensor3D(
            next_direction=next_direction,
            surface_normal=normal,
            geometric_depth=t_safe,
            hit_mask=hit_mask,
            delta_omega=torch.ones_like(t_safe), # Placeholder
            material_id=mat_id_tensor,
            angular_divergence=torch.ones_like(t_safe), # Placeholder
            phase_shift=torch.zeros_like(t_safe),
            optical_path_length=torch.zeros_like(t_safe),
            fresnel_coeff=torch.zeros_like(t_safe),
            next_polarization=None
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 2.0 # Placeholder

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
    
    def get_sdf(self, x: torch.Tensor) -> torch.Tensor:
        # Placeholder SDF
        return torch.zeros(len(x), device=self.device)
