"""
Photoreceptor Primitive
=======================

Represents a single sensing element (cone/pixel) in space.
Performs analytic integration of wave packet probability flux over its aperture.
"""

import torch
from typing import Tuple, Optional
import numpy as np
from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)
from src.alchemy.materials import SpectralCurve

class Photoreceptor(IPrimitiveAnchor):
    """
    A single sensor element with analytic flux integration.
    """
    
    def __init__(self, 
                 origin: torch.Tensor, 
                 normal: torch.Tensor, 
                 u_vec: torch.Tensor, 
                 v_vec: torch.Tensor,
                 size: Tuple[float, float],
                 sensitivity: Optional[SpectralCurve] = None,
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            origin: Center of the receptor [3]
            normal: Surface normal [3]
            u_vec: Local X axis (normalized) [3]
            v_vec: Local Y axis (normalized) [3]
            size: (width, height) of the aperture
            sensitivity: Spectral response function
        """
        self.device = device
        self.origin = origin.to(device)
        self.normal = normal.to(device)
        self.u_vec = u_vec.to(device)
        self.v_vec = v_vec.to(device)
        self.width = size[0]
        self.height = size[1]
        self.sensitivity = sensitivity
        
        # Precompute half-sizes
        self.hw = self.width / 2.0
        self.hh = self.height / 2.0
        
        # Bounds
        corners = [
            self.origin - self.u_vec*self.hw - self.v_vec*self.hh,
            self.origin + self.u_vec*self.hw - self.v_vec*self.hh,
            self.origin - self.u_vec*self.hw + self.v_vec*self.hh,
            self.origin + self.u_vec*self.hw + self.v_vec*self.hh,
        ]
        corners_t = torch.stack(corners)
        self.min_corner = corners_t.min(dim=0)[0]
        self.max_corner = corners_t.max(dim=0)[0]

    def get_spatial_bound(self) -> AABB:
        return AABB(self.min_corner, self.max_corner)
        
    def get_frequency_bound(self) -> float:
        return 1.0

    def integrate_flux(self, packet: WavePacket3D) -> torch.Tensor:
        """
        Compute analytic energy absorption.
        Integrates the Gaussian Beam profile over the rectangular aperture.
        
        Returns:
            [N, K] absorbed energy per packet per wavelength.
        """
        # 1. Intersect packet beam axis with receptor plane
        denom = torch.matmul(packet.directions, self.normal)
        
        # Check facing (ignore back-facing)
        valid_dir = denom < -1e-5
        
        t = torch.matmul(self.origin - packet.origins, self.normal) / denom
        
        # Check if packet actually reaches the plane (positive t)
        valid_t = t > 1e-5
        
        # Intersection point on plane
        hit_point = packet.origins + t.unsqueeze(-1) * packet.directions
        
        # Project to local 2D coordinates (u, v) relative to receptor center
        rel_pos = hit_point - self.origin
        u = torch.matmul(rel_pos, self.u_vec)
        v = torch.matmul(rel_pos, self.v_vec)
        
        # 2. Beam Parameters
        # Beam radius w(z) ~ z * sqrt(spread_omega)
        # This assumes far-field divergence.
        # w = sigma. 
        sigma = t * torch.sqrt(packet.spread_omega.squeeze())
        sigma = torch.clamp(sigma, min=1e-9) # Avoid singularity
        
        # 3. Analytic Integration (CDF difference)
        # Integral of Gaussian(x, mu, sigma) from -L to +L
        # = 0.5 * (erf((L - mu)/(sigma*sqrt(2))) - erf((-L - mu)/(sigma*sqrt(2))))
        
        def integrated_gaussian(coord, limit, sigma):
            sqrt2 = 1.41421356
            denom = sigma * sqrt2
            term1 = torch.erf((limit - coord) / denom)
            term2 = torch.erf((-limit - coord) / denom)
            return 0.5 * (term1 - term2)
            
        # Compute overlap factors (0.0 to 1.0)
        overlap_u = integrated_gaussian(u, self.hw, sigma)
        overlap_v = integrated_gaussian(v, self.hh, sigma)
        
        geometric_coupling = overlap_u * overlap_v
        
        # Mask invalid rays
        geometric_coupling = torch.where(valid_dir & valid_t, geometric_coupling, torch.zeros_like(geometric_coupling))
        
        # 4. Energy Calculation
        # Energy = Amplitude^2 * Coupling
        # If sensitivity is provided, apply spectral weighting
        
        incident_energy = packet.amplitude ** 2
        absorbed_energy = incident_energy * geometric_coupling.unsqueeze(-1)
        
        if self.sensitivity:
            # Apply spectral curve
            response = self.sensitivity(packet.wavelengths)
            absorbed_energy = absorbed_energy * response
            
        return absorbed_energy

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        # Photoreceptors are "sinks". They don't route.
        # But they need to conform to IPrimitiveAnchor.
        # They return "absorbed" state.
        
        # Calculate if we are "hit" for the purpose of the Oracle stopping the ray.
        # If coupling is non-negligible, we consider it a hit?
        # Or is the sensor "transparent" to the Oracle and we just measure?
        # Usually a sensor absorbs.
        
        flux = self.integrate_flux(local_rays)
        total_energy = flux.sum(dim=-1)
        hit_mask = total_energy > 1e-6
        
        # Return dummy routing
        return RoutingTensor3D(
            next_direction=local_rays.directions,
            surface_normal=self.normal.unsqueeze(0).expand(len(local_rays), 3),
            geometric_depth=torch.zeros((len(local_rays), 1), device=self.device), # Should be t?
            hit_mask=hit_mask,
            delta_omega=torch.ones((len(local_rays), 1), device=self.device),
            material_id=torch.zeros((len(local_rays), 1), device=self.device),
            angular_divergence=torch.zeros((len(local_rays), 1), device=self.device)
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1.0

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return True

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)



