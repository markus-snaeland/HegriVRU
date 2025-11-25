"""
Diffraction Edge Primitive
==========================

A special primitive representing a sharp edge or aperture.
It implements the Heisenberg Uncertainty Principle for wave packets.
When a packet hits the edge (within epsilon), it splits into a fan of secondary wavelets.
"""

import torch
import numpy as np
from typing import Tuple
from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

class DiffractionEdgePrimitive(IPrimitiveAnchor):
    """
    Represents a 1D edge in 3D space (e.g., slit boundary).
    Currently modeled as an infinite line segment or thin strip.
    """
    
    def __init__(self, start_point: Tuple[float, float, float], 
                 end_point: Tuple[float, float, float],
                 edge_radius: float = 0.01, # Interaction radius
                 device: torch.device = torch.device('cpu')):
        self.device = device
        self.p1 = torch.tensor(start_point, device=device, dtype=torch.float32)
        self.p2 = torch.tensor(end_point, device=device, dtype=torch.float32)
        self.edge_radius = edge_radius
        
        self.edge_vec = self.p2 - self.p1
        self.length = torch.norm(self.edge_vec)
        self.edge_dir = self.edge_vec / (self.length + 1e-8)
        
        # Bounds
        self.min_corner = torch.min(self.p1, self.p2) - edge_radius
        self.max_corner = torch.max(self.p1, self.p2) + edge_radius

    def get_spatial_bound(self) -> AABB:
        return AABB(self.min_corner, self.max_corner)
        
    def get_frequency_bound(self) -> float:
        return 1e6 # Infinite frequency (singularity)

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """
        Interaction logic:
        1. Find closest distance from ray to line segment.
        2. If distance < edge_radius + spread, trigger interaction.
        3. 'Hit' means diffraction.
        """
        # Line-Line distance (Ray vs Edge)
        # Ray: O + t*D
        # Edge: P1 + s*E
        
        # Simplified: Project Ray Origin onto Plane normal to D containing P1? No.
        # Standard skew line distance.
        
        u = local_rays.directions
        v = self.edge_dir.unsqueeze(0)
        w = local_rays.origins - self.p1.unsqueeze(0)
        
        # a = u.u = 1
        # b = u.v
        # c = v.v = 1
        # d = u.w
        # e = v.w
        
        b = torch.sum(u * v, dim=1)
        d = torch.sum(u * w, dim=1)
        e = torch.sum(v * w, dim=1)
        
        denom = 1.0 - b*b + 1e-8
        
        sc = (b*e - d) / denom # Ray param t
        tc = (e - b*d) / denom # Edge param s
        
        # Clamping edge param to segment [0, length]
        # Note: edge_dir is normalized, so tc is distance along edge
        tc_clamped = torch.clamp(tc, 0.0, self.length.item())
        
        # Closest points
        P_ray = local_rays.origins + sc.unsqueeze(-1) * u
        P_edge = self.p1.unsqueeze(0) + tc_clamped.unsqueeze(-1) * v
        
        dist = torch.norm(P_ray - P_edge, dim=1)
        
        # Interaction Threshold: packet radius at that distance
        # spread_radius = sqrt(spread_omega) * distance
        packet_radius = torch.sqrt(local_rays.spread_omega.squeeze()) * sc
        threshold = self.edge_radius + packet_radius
        
        hit_mask = (dist < threshold) & (sc > 0)
        
        # --- DIFFRACTION LOGIC ---
        # Ideally we split the packet here.
        # Since query_manifold returns ONE RoutingTensor, we cannot split here.
        # The Scheduler needs to handle splitting.
        # Or, we return a "Diffraction Marker" in the material_id or flags?
        
        # For this Phase 1 implementation:
        # We will bend the ray randomly to simulate diffraction spread (Monte Carlo Diffraction).
        # Uncertainty dX * dP >= hbar/2
        # dX = dist (how close we passed)
        # Spread angle theta ~ wavelength / dX
        
        # Calculate spread angle
        wavelength = local_rays.wavelengths.mean(dim=1)
        theta_diffract = wavelength / (dist + 1e-9)
        
        # Bend direction
        # Bend perpendicular to edge and ray
        # Axis of rotation = edge_dir
        
        # Random rotation around edge_dir by theta ~ Normal(0, theta_diffract)
        # Actually Huygens is cylindrical wave.
        
        # Let's apply a perturbation to next_direction for hits
        
        # Random perturbation
        rand_rot = (torch.rand_like(wavelength) - 0.5) * theta_diffract
        
        # Rotate U around V by rand_rot
        # Rodrigues formula
        # v is axis (edge_dir)
        # u is vector (direction)
        # u_rot = u cos + (v x u) sin + v(v.u)(1-cos)
        
        cos_t = torch.cos(rand_rot).unsqueeze(-1)
        sin_t = torch.sin(rand_rot).unsqueeze(-1)
        
        v_expanded = v.expand_as(u)
        cross = torch.cross(v_expanded, u, dim=1)
        dot = torch.sum(v_expanded * u, dim=1, keepdim=True)
        
        diffracted_dir = u * cos_t + cross * sin_t + v_expanded * dot * (1 - cos_t)
        diffracted_dir = diffracted_dir / torch.norm(diffracted_dir, dim=1, keepdim=True)
        
        # Pass-through if no hit
        next_direction = torch.where(hit_mask.unsqueeze(-1), diffracted_dir, u)
        
        # Update Omega: Uncertainty increases!
        # spread_omega += theta_diffract^2
        new_spread = local_rays.spread_omega + (theta_diffract**2).unsqueeze(-1)
        delta_omega = new_spread / (local_rays.spread_omega + 1e-12)
        
        # Material ID: -1 for diffraction event?
        
        # Return hit_mask=False implies we don't stop?
        # If we return hit_mask=True, the Oracle moves us to the edge.
        # Yes, we want to move to the edge point P_ray (approx).
        
        # geometric_depth = sc
        
        return RoutingTensor3D(
            next_direction=next_direction,
            surface_normal=-u, # Dummy normal
            geometric_depth=sc.unsqueeze(-1),
            hit_mask=hit_mask, # If hit, we diffract.
            delta_omega=delta_omega,
            material_id=torch.zeros((len(u), 1), device=self.device),
            angular_divergence=theta_diffract.unsqueeze(-1)
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1000.0

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return False # Singular

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device) * 100.0

