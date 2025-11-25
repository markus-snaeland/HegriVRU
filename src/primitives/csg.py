"""
CSG Primitives for HegriVRU
===========================

Implements Constructive Solid Geometry (CSG) operations for optical primitives.
Focuses on "Sphere Subtraction" as requested, but designed for extensibility.

Physics:
    CSG operations modify the volume function Φ(x).
    Subtraction: Φ_{A-B}(x) = max(Φ_A(x), -Φ_B(x))
    
    Routing requires finding the first intersection with the composite boundary.
    Boundary(A - B) = (Boundary(A) \ B) U (Boundary(B) ∩ A)
    
    Normals:
    - On A's boundary: N_A
    - On B's boundary: -N_B (inverted because it's a hole)

References:
    TECHNICAL_SPEC.md §3.1: CSG Operations
"""

import torch
from typing import Tuple, Optional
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
from src.primitives.analytic_3d import AnalyticSphere3D

class CSGSphereSubtraction(IPrimitiveAnchor):
    """
    Explicit CSG Subtraction of two spheres: A - B.
    
    Material properties are inherited from A.
    B acts as a "void" or "air" cutter.
    """
    
    def __init__(
        self,
        sphere_a: AnalyticSphere3D,
        sphere_b: AnalyticSphere3D,
        device: Optional[torch.device] = None
    ):
        self.sphere_a = sphere_a
        self.sphere_b = sphere_b
        self.device = device or sphere_a.device
        
        # Inherit material from A
        self.ior = sphere_a.ior
        self.n_exterior = sphere_a.n_exterior
        self.n_interior = sphere_a.n_interior

    def get_spatial_bound(self) -> AABB:
        """
        Invariant I₁: Spatial Bound.
        A - B is a subset of A, so A's bound is conservative.
        """
        return self.sphere_a.get_spatial_bound()

    def get_frequency_bound(self) -> float:
        """Invariant I₂: Frequency Bound."""
        # Sharp features at intersection might increase frequency, 
        # but bounded by max curvature or material transition.
        return max(self.sphere_a.get_frequency_bound(), self.sphere_b.get_frequency_bound())

    def _intersect_sphere(self, ray_origins, ray_dirs, center, radius):
        """
        Helper: Ray-Sphere intersection returning t_in, t_out.
        Returns: t_in, t_out (shape [N, 1]). Inf if no hit.
        """
        oc = ray_origins - center
        a = torch.sum(ray_dirs**2, dim=1, keepdim=True)
        b = 2.0 * torch.sum(oc * ray_dirs, dim=1, keepdim=True)
        c = torch.sum(oc**2, dim=1, keepdim=True) - radius**2
        
        discriminant = b**2 - 4*a*c
        
        # Initialize with inf
        t1 = torch.full_like(discriminant, float('inf'))
        t2 = torch.full_like(discriminant, float('inf'))
        
        valid = (discriminant >= 0).squeeze()
        if valid.any():
            sqrt_disc = torch.sqrt(discriminant[valid])
            # t1 is entry (smaller), t2 is exit (larger)
            # Assuming a=1 (normalized dirs)
            t1[valid] = (-b[valid] - sqrt_disc) / (2*a[valid])
            t2[valid] = (-b[valid] + sqrt_disc) / (2*a[valid])
            
        return t1, t2

    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Invariant I₃: Exact CSG Routing.
        """
        x = local_rays.origins
        omega = local_rays.directions
        N = len(x)
        epsilon = 1e-5
        
        # 1. Get all intersections
        t_a_in, t_a_out = self._intersect_sphere(x, omega, self.sphere_a.center, self.sphere_a.radius)
        t_b_in, t_b_out = self._intersect_sphere(x, omega, self.sphere_b.center, self.sphere_b.radius)
        
        # 2. Determine intervals for A and B
        # Interval A: [t_a_in, t_a_out]
        # Interval B: [t_b_in, t_b_out]
        # We want A \ B.
        # This results in segments: [t_a_in, t_a_out] - [t_b_in, t_b_out]
        
        # Possible cases for A \ B along the ray:
        # 1. No overlap: [t_a_in, t_a_out]
        # 2. B cuts middle: [t_a_in, t_b_in] U [t_b_out, t_a_out]
        # 3. B cuts start: [t_b_out, t_a_out]
        # 4. B cuts end: [t_a_in, t_b_in]
        # 5. B covers A: Empty
        
        # We need the first t > epsilon that is a boundary of A \ B.
        # Candidates are: t_a_in, t_a_out, t_b_in, t_b_out.
        
        # Let's classify the candidates.
        # A candidate t is a valid hit if:
        # - It is > epsilon
        # - It transitions from "Outside A-B" to "Inside A-B" (Entry)
        # - OR "Inside A-B" to "Outside A-B" (Exit)
        
        # Logic:
        # Sort all 4 t-values.
        # Traverse and check "Inside A AND Outside B" status.
        
        # Vectorized approach is hard with sorting variable numbers of hits.
        # But we only have max 4 hits.
        
        # Stack all t's: [N, 4]
        # We need to know which surface generated which t to get normals.
        # 0: A_in, 1: A_out, 2: B_in, 3: B_out
        
        t_vals = torch.cat([t_a_in, t_a_out, t_b_in, t_b_out], dim=1) # [N, 4]
        
        # Identify source: 0=A, 1=A, 2=B, 3=B
        # We also need to know if it's entry or exit for the primitive
        # A_in: entering A. A_out: exiting A.
        # B_in: entering B. B_out: exiting B.
        
        # Sort t_vals
        t_sorted, indices = torch.sort(t_vals, dim=1) # [N, 4]
        
        # We need to find the first t > epsilon where state changes.
        # State is boolean: In_A and Not_In_B.
        
        # Initial state (at t=0):
        # Check if origin is inside A and outside B
        dist_a = torch.norm(x - self.sphere_a.center, dim=1, keepdim=True)
        dist_b = torch.norm(x - self.sphere_b.center, dim=1, keepdim=True)
        in_a = dist_a < self.sphere_a.radius
        in_b = dist_b < self.sphere_b.radius
        
        is_inside_csg = in_a & (~in_b) # [N, 1]
        
        # We iterate through the 4 sorted events.
        # But we can't easily iterate in vectorized python.
        # Alternative: Compute "validity" of each t.
        
        # A hit at t is valid if:
        # If it's on A's boundary: Point must be OUTSIDE B.
        # If it's on B's boundary: Point must be INSIDE A.
        
        # Let's check the 4 candidates directly.
        
        # Candidate 1: t_a_in
        # Valid if t_a_in > eps AND t_a_in is not inside B interval [t_b_in, t_b_out]
        # Actually, strictly: t_b_in < t_a_in < t_b_out means it's inside B.
        # So valid if NOT (t_b_in < t_a_in < t_b_out)
        
        # Candidate 2: t_a_out
        # Valid if t_a_out > eps AND NOT (t_b_in < t_a_out < t_b_out)
        
        # Candidate 3: t_b_in
        # This is entry to B. If we are inside A, this is an exit from A-B (entering the hole).
        # Valid if t_b_in > eps AND (t_a_in < t_b_in < t_a_out)
        
        # Candidate 4: t_b_out
        # This is exit from B. If we are inside A, this is an entry to A-B (leaving the hole).
        # Valid if t_b_out > eps AND (t_a_in < t_b_out < t_a_out)
        
        # We collect all valid hits, and pick the smallest one.
        
        def is_in_interval(t, t_start, t_end):
            return (t > t_start) & (t < t_end)
        
        # Check validity
        # Note: t values can be inf.
        
        valid_a_in = (t_a_in > epsilon) & (~is_in_interval(t_a_in, t_b_in, t_b_out))
        valid_a_out = (t_a_out > epsilon) & (~is_in_interval(t_a_out, t_b_in, t_b_out))
        valid_b_in = (t_b_in > epsilon) & (is_in_interval(t_b_in, t_a_in, t_a_out))
        valid_b_out = (t_b_out > epsilon) & (is_in_interval(t_b_out, t_a_in, t_a_out))
        
        # We need to select the min t among valid ones.
        # Set invalid t's to infinity
        inf = torch.tensor(float('inf'), device=self.device)
        
        t1 = torch.where(valid_a_in, t_a_in, inf)
        t2 = torch.where(valid_a_out, t_a_out, inf)
        t3 = torch.where(valid_b_in, t_b_in, inf)
        t4 = torch.where(valid_b_out, t_b_out, inf)
        
        # Stack and find min
        all_t = torch.cat([t1, t2, t3, t4], dim=1) # [N, 4]
        min_t, min_idx = torch.min(all_t, dim=1, keepdim=True) # [N, 1]
        
        hit_mask = torch.isfinite(min_t).squeeze(-1)
        
        # If no hit, return pass-through
        # We need to construct the result.
        
        # Calculate normal and refraction for the hit.
        # We need to know WHICH surface was hit.
        # 0: A_in (Normal A)
        # 1: A_out (Normal A, but we are inside, so -Normal A? No, sphere logic handles orientation)
        # 2: B_in (Normal B. We are entering B, so hitting B's outside. Normal B points out. We are leaving A-B. Interface is A-B -> B.)
        # 3: B_out (Normal B. We are exiting B. Normal B points out. We are entering A-B. Interface is B -> A-B.)
        
        # Let's compute hit point
        hit_point = x + min_t * omega
        
        # Compute normals for both spheres at hit point
        norm_a = (hit_point - self.sphere_a.center) / self.sphere_a.radius
        norm_a = norm_a / (torch.norm(norm_a, dim=1, keepdim=True) + 1e-8)
        
        norm_b = (hit_point - self.sphere_b.center) / self.sphere_b.radius
        norm_b = norm_b / (torch.norm(norm_b, dim=1, keepdim=True) + 1e-8)
        
        # Select normal based on min_idx
        # 0: A (A_in) -> Normal A
        # 1: A (A_out) -> Normal A
        # 2: B (B_in) -> Normal -B (We hit B's surface from outside B. B's normal points out. We want normal pointing OUT of A-B. Since B is a hole, "Out of A-B" is "Into B". So -Normal B.)
        # 3: B (B_out) -> Normal -B (We hit B's surface from inside B. B's normal points out. We want normal pointing OUT of A-B. "Out of A-B" is "Into B". So -Normal B.)
        
        # Wait, standard convention: Normal points OUT of the solid.
        # Solid is A - B.
        # Boundary A: Normal A points out of A (and out of A-B). Correct.
        # Boundary B: Normal B points out of B (into A). We want normal pointing OUT of A-B (into B). So -Normal B.
        
        # So for B hits (idx 2 and 3), we use -norm_b.
        
        is_b_hit = (min_idx == 2) | (min_idx == 3)
        final_normal = torch.where(is_b_hit, -norm_b, norm_a)
        
        # Now we have the surface normal pointing OUT of the CSG object.
        # We can use standard Snell's law logic.
        
        # Check if we are entering or exiting the CSG object.
        # cos_i = -dot(omega, normal)
        # If cos_i > 0, we are entering.
        # If cos_i < 0, we are exiting.
        
        cos_i = -torch.sum(omega * final_normal, dim=1, keepdim=True)
        entering = cos_i > 0
        
        n1 = torch.where(entering, self.n_exterior, self.n_interior)
        n2 = torch.where(entering, self.n_interior, self.n_exterior)
        
        # Snell's Law (copied from AnalyticSphere3D)
        normal_oriented = torch.where(entering, final_normal, -final_normal)
        cos_i = torch.abs(cos_i)
        
        eta = n1 / n2
        sin_i_sq = 1 - cos_i**2
        sin_t_sq = eta**2 * sin_i_sq
        
        tir_mask = (sin_t_sq > 1.0 - epsilon).squeeze()
        
        cos_t = torch.sqrt(torch.clamp(1 - sin_t_sq, min=0.0))
        refracted = eta * omega + (eta * cos_i - cos_t) * normal_oriented
        refracted = refracted / (torch.norm(refracted, dim=1, keepdim=True) + epsilon)
        
        reflected = omega - 2 * (omega * normal_oriented).sum(dim=1, keepdim=True) * normal_oriented
        
        # Handle TIR
        if tir_mask.dim() == 0:
             next_direction = reflected if tir_mask else refracted
        else:
             next_direction = torch.where(tir_mask.unsqueeze(-1), reflected, refracted)
             
        # Jacobian (Approximate for CSG)
        delta_omega = torch.abs((n1 * cos_i) / (n2 * cos_t + epsilon))
        if tir_mask.dim() == 0:
             if tir_mask: delta_omega = torch.ones_like(delta_omega)
        else:
             delta_omega = torch.where(tir_mask.unsqueeze(-1), torch.ones_like(delta_omega), delta_omega)

        # Mask non-hits
        # Ensure hit_mask is [N]
        if hit_mask.dim() == 0: hit_mask = hit_mask.unsqueeze(0)
        
        # Expand for broadcasting
        hit_mask_broad = hit_mask.unsqueeze(-1)
        
        # Ensure normal is valid for non-hits (arbitrary unit vector)
        safe_normal = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand_as(final_normal)
        final_normal = torch.where(hit_mask_broad, final_normal, safe_normal)

        next_direction = torch.where(hit_mask_broad, next_direction, omega)
        min_t = torch.where(hit_mask_broad, min_t, torch.zeros_like(min_t))
        delta_omega = torch.where(hit_mask_broad, delta_omega, torch.zeros_like(delta_omega))
        
        return RoutingTensor3D(
            next_direction=next_direction,
            surface_normal=final_normal,
            geometric_depth=min_t,
            hit_mask=hit_mask,
            delta_omega=delta_omega,
            material_id=torch.zeros_like(min_t, dtype=torch.long),
            angular_divergence=torch.zeros_like(min_t) # TODO: Compute properly
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return max(
            self.sphere_a.get_conservative_divergence_bound(region),
            self.sphere_b.get_conservative_divergence_bound(region)
        )

    def get_material_lipschitz(self) -> float:
        return self.sphere_a.get_material_lipschitz()

    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
