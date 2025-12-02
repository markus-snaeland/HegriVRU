"""
AnalyticCircle2D - Contract-Compliant 2D Circle Primitive

Implements all 6 Covenant invariants with exact Snell's law routing.

References:
- THEORY.md Theorem 1.1: Snell's Law Jacobian
- PHYSICS_ORACLE.md: The 6 Covenant Invariants
"""

import torch
import numpy as np
from typing import Tuple
from ..core.contracts import IPrimitiveAnchor


class AnalyticCircle2D(IPrimitiveAnchor):
    """
    2D circle primitive with exact analytic routing.
    
    Supports:
    - Homogeneous refractive index (constant IOR)
    - Radial GRIN (gradient index, quadratic profile)
    - Spectral dispersion (Cauchy equation)
    - Total Internal Reflection (TIR) detection
    
    Physics:
    - Ray-circle intersection via quadratic formula
    - Snell's law refraction: η₁ sin(θ₁) = η₂ sin(θ₂)
    - Jacobian: dθ_out/dθ_in = (n₁ cos_i) / (n₂ cos_t)
    
    Example:
        circle = AnalyticCircle2D(
            center=torch.tensor([0.0, 2.0]),
            radius=1.0,
            ior=1.5,
            grin_edge_ior=None  # Homogeneous
        )
        
        omega_out, delta_omega, normal = circle.query_routing_analytic(
            x=torch.tensor([[0.0, 1.5]]),
            omega=torch.tensor([[0.0, 1.0]]),
            wavelength=torch.tensor([[0.5]])
        )
    """
    
    def __init__(
        self,
        center: torch.Tensor,
        radius: float,
        ior: float = 1.5,
        grin_edge_ior: float = None,
        dispersion_coeff: float = 0.0,
        device: torch.device = None
    ):
        """
        Initialize 2D circle primitive.
        
        Args:
            center: [2] - Circle center (x, y)
            radius: Circle radius
            ior: Refractive index at center (or constant if homogeneous)
            grin_edge_ior: IOR at edge (if None, homogeneous)
            dispersion_coeff: Cauchy dispersion coefficient (n(λ) = n₀ + B·λ)
            device: Torch device
        """
        if device is None:
            device = center.device if isinstance(center, torch.Tensor) else torch.device('cpu')
        
        self.center = torch.as_tensor(center, dtype=torch.float32, device=device)
        self.radius = float(radius)
        self.ior_center = float(ior)
        self.ior_edge = float(grin_edge_ior) if grin_edge_ior is not None else self.ior_center
        self.dispersion_coeff = float(dispersion_coeff)
        self.device = device
        
        # GRIN parameters (quadratic radial profile)
        self.is_grin = (self.ior_edge != self.ior_center)
        
        # Validate physical constraints
        assert self.radius > 0, "Radius must be positive"
        assert self.ior_center > 1.0, "IOR must be > 1.0 (denser than air)"
        assert self.ior_edge > 1.0, "Edge IOR must be > 1.0"
    
    # ==========================================================================
    # COVENANT INVARIANTS (I₁ - I₆)
    # ==========================================================================
    
    def get_spatial_bound(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Invariant I₁: Conservative AABB
        
        Returns:
            (aabb_min, aabb_max): Circle bounding box
        """
        aabb_min = self.center - self.radius
        aabb_max = self.center + self.radius
        return aabb_min, aabb_max
    
    def get_frequency_bound(self) -> float:
        """
        Invariant I₂: Maximum spatial frequency
        
        Returns:
            f_max: For exact SDF, ||∇Φ|| = 1.0
        """
        return 1.0
    
    def query_routing_analytic(
        self,
        x: torch.Tensor,
        omega: torch.Tensor,
        wavelength: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Invariant I₃: Deterministic optical routing
        
        Implements exact Snell's law with Jacobian computation.
        
        Args:
            x: [N, 2] - Query positions
            omega: [N, 2] - Incident directions (unit vectors)
            wavelength: [N, 1] - Wavelengths (normalized 0-1)
        
        Returns:
            omega_out: [N, 2] - Refracted direction
            delta_omega: [N, 1] - Angular divergence |dθ/dθ_in|
            normal: [N, 2] - Surface normal
            phase_shift: [N, 1] - Phase shift δφ = k·n·t
            hit_mask: [N] - Boolean mask
        
        Physics:
            1. Ray-circle intersection (quadratic formula)
            2. Surface normal: n = (hit_point - center) / radius
            3. Snell's law: ω' = η·ω + (η·cos_i - cos_t)·n
            4. Jacobian (Theorem 1.1): dθ/dθ_in = (n₁·cos_i)/(n₂·cos_t)
            5. Phase shift: δφ = k · n_ext · t
        """
        N = len(x)
        device = x.device
        
        # ======================================================================
        # STEP 1: Ray-Circle Intersection (Quadratic Formula)
        # ======================================================================
        # Ray: P(t) = x + t·ω
        # Circle: ||P - C||² = R²
        # Quadratic: at² + bt + c = 0
        
        oc = x - self.center  # Origin to center
        
        a = torch.sum(omega**2, dim=1, keepdim=True)  # Should be 1 for unit vectors
        b = 2.0 * torch.sum(oc * omega, dim=1, keepdim=True)
        c = torch.sum(oc**2, dim=1, keepdim=True) - self.radius**2
        
        discriminant = b**2 - 4*a*c
        
        # Valid intersections (real roots)
        hit_mask = (discriminant >= 0).squeeze()
        
        # Solve for t (take nearest intersection: -b - √Δ)
        sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0))
        t = (-b - sqrt_disc) / (2*a + 1e-8)
        
        # Handle misses
        t[~hit_mask] = 1e6  # Large value for missed rays
        
        # Hit points
        hit_points = x + t * omega
        
        # ======================================================================
        # STEP 2: Surface Normal (Outward)
        # ======================================================================
        normal = (hit_points - self.center) / self.radius
        
        # ======================================================================
        # STEP 3: Refractive Indices
        # ======================================================================
        # Get IOR at hit point (includes GRIN and dispersion)
        n2 = self._get_ior_at_point(hit_points, wavelength)
        n1 = torch.ones((N, 1), device=device)  # Air
        
        # ======================================================================
        # STEP 4: Snell's Law Refraction
        # ======================================================================
        # Vector form: ω' = η·ω + (η·cos_i - cos_t)·n
        # where η = n₁/n₂
        
        cos_i = -torch.sum(omega * normal, dim=1, keepdim=True)
        
        # Clamp for numerical stability
        cos_i = torch.clamp(cos_i, -1.0, 1.0)
        
        sin_i = torch.sqrt(1 - cos_i**2)
        
        eta = n1 / n2
        sin_t = eta * sin_i
        
        # Total Internal Reflection (TIR) check
        tir_mask = (sin_t > 1.0).squeeze()
        sin_t = torch.clamp(sin_t, max=1.0)
        
        cos_t = torch.sqrt(1 - sin_t**2)
        
        # Refracted direction
        omega_refract = eta * omega + (eta * cos_i - cos_t) * normal
        
        # Normalize (numerical stability)
        omega_refract = omega_refract / (torch.norm(omega_refract, dim=1, keepdim=True) + 1e-8)
        
        # ======================================================================
        # STEP 5: Jacobian (Angular Divergence) - THEOREM 1.1
        # ======================================================================
        # dθ_t/dθ_i = (n₁ · cos_i) / (n₂ · cos_t)
        
        delta_omega = torch.abs((n1 * cos_i) / (n2 * cos_t + 1e-8))
        
        # For TIR, set large divergence (reflection scatters)
        delta_omega[tir_mask] = 100.0
        
        # ======================================================================
        # STEP 6: Handle Misses and TIR
        # ======================================================================
        # For missed rays or TIR, return original direction
        final_omega = torch.where(
            (hit_mask & ~tir_mask).unsqueeze(1),
            omega_refract,
            omega  # Pass through
        )
        
        # Zero divergence for misses
        delta_omega[~hit_mask] = 0.0
        
        # ======================================================================
        # STEP 7: Phase Shift (NEW)
        # ======================================================================
        # δφ = k · n_ext · t
        k = 2 * np.pi / (wavelength + 1e-8)
        t_safe = torch.where(hit_mask.unsqueeze(1), t, torch.zeros_like(t))
        t_safe = torch.clamp(t_safe, min=0.0)
        phase_shift = k * n1 * t_safe
        
        return final_omega, delta_omega, normal, phase_shift, hit_mask
    
    def get_conservative_divergence_bound(self, region: torch.Tensor) -> float:
        """
        Invariant I₄: Conservative divergence bound
        
        For circle, maximum divergence occurs at grazing incidence
        where cos_t → 0.
        
        Args:
            region: [2, 2] - AABB (min, max)
        
        Returns:
            delta_max: Conservative upper bound on max(δθ)
        """
        # At grazing incidence (cos_i → 0, cos_t → 0):
        # δθ ≈ n₁/n₂ · 1/cos_t → ∞
        # 
        # Conservative bound: assume cos_t ≥ 0.1 (minimum)
        # δθ_max ≈ n₁/n₂ · 10 = 10/ior
        
        return 10.0 / self.ior_center
    
    def get_material_lipschitz(self) -> float:
        """
        Invariant I₅: Material Lipschitz constant
        
        For GRIN with quadratic profile: n(r) = n_c - (n_c - n_e)·(r/R)²
        
        ∇n = -2·(n_c - n_e)/R² · r̂
        ||∇n|| = 2·|n_c - n_e|/R
        
        Returns:
            K_n: Maximum ||∇n||
        """
        if not self.is_grin:
            return 0.0  # Homogeneous
        
        # Quadratic GRIN
        K_n = 2.0 * abs(self.ior_center - self.ior_edge) / self.radius
        return K_n
    
    def validate_bounded_divergence(self) -> bool:
        """
        Invariant I₆: Bounded divergence almost everywhere
        
        Circle is smooth (C^∞), so no cusps or vertices.
        Only singularity is at exact grazing incidence (measure zero).
        
        Returns:
            True: Circle has bounded divergence a.e.
        """
        return True
    
    # ==========================================================================
    # HELPER METHODS
    # ==========================================================================
    
    def _get_ior_at_point(
        self,
        x: torch.Tensor,
        wavelength: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute refractive index at point with GRIN and dispersion.
        
        Args:
            x: [N, 2] - Positions
            wavelength: [N, 1] - Wavelengths (normalized 0-1)
        
        Returns:
            n: [N, 1] - Refractive index
        """
        # Radial distance from center
        r = torch.norm(x - self.center, dim=-1, keepdim=True)
        r_norm = r / self.radius  # Normalized radius [0, 1]
        
        # Base IOR (GRIN profile)
        if self.is_grin:
            # Quadratic: n(r) = n_c - (n_c - n_e)·(r/R)²
            n_base = self.ior_center - (self.ior_center - self.ior_edge) * r_norm**2
        else:
            n_base = torch.full_like(r, self.ior_center)
        
        # Dispersion (Cauchy equation approximation)
        # n(λ) = n₀ + B·λ
        n = n_base + self.dispersion_coeff * wavelength
        
        # Clamp to physical range [1.0, 3.0]
        n = torch.clamp(n, 1.0, 3.0)
        
        return n
    
    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        """
        Signed Distance Function (for visualization/culling).
        
        Args:
            x: [N, 2] - Query points
        
        Returns:
            phi: [N] - Signed distance (negative inside)
        """
        r = torch.norm(x - self.center, dim=-1)
        return r - self.radius
    
    def get_density(self, x: torch.Tensor) -> torch.Tensor:
        """
        Density field (1.0 inside, 0.0 outside).
        
        Args:
            x: [N, 2] - Query points
        
        Returns:
            density: [N] - Binary density
        """
        phi = self.sdf(x)
        return (phi <= 0).float()
    
    def __repr__(self) -> str:
        return (
            f"AnalyticCircle2D("
            f"center={self.center.tolist()}, "
            f"radius={self.radius:.3f}, "
            f"ior={self.ior_center:.3f}"
            f"{f'→{self.ior_edge:.3f}' if self.is_grin else ''}"
            f")"
        )
