"""
Sensors (Physical Layer)
========================

Detectors that measure energy/amplitude.
Implements complex amplitude accumulation for wave interference.
"""

import torch
from typing import Tuple, Optional
from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

class PlanarDetector(IPrimitiveAnchor):
    """
    A rectangular sensor plane that accumulates complex amplitude (phasors).
    Acts as a primitive in the manifold (rays intersect it).
    """
    
    def __init__(self, origin: Tuple[float, float, float], 
                 normal: Tuple[float, float, float],
                 up: Tuple[float, float, float],
                 resolution: Tuple[int, int],
                 physical_size: Tuple[float, float],
                 device: torch.device):
                 
        self.device = device
        self.origin = torch.tensor(origin, device=device, dtype=torch.float32)
        self.normal = torch.tensor(normal, device=device, dtype=torch.float32)
        self.normal = self.normal / torch.norm(self.normal)
        self.up = torch.tensor(up, device=device, dtype=torch.float32)
        self.up = self.up / torch.norm(self.up)
        
        # Right vector
        self.right = torch.cross(self.normal, self.up, dim=-1)
        
        self.resolution = resolution
        self.physical_size = physical_size
        
        # Accumulation Buffer [H, W, K, 2] (Real, Imag)
        # K=5 spectral bands
        self.phasor_buffer = torch.zeros((resolution[1], resolution[0], 5, 2), device=device)
        
        # Legacy Energy Buffer (for incoherent comparison)
        self.energy_buffer = torch.zeros((resolution[1], resolution[0], 5), device=device)
        
        # Hit Counter
        self.counts = torch.zeros((resolution[1], resolution[0]), device=device)
        
        # Geometry for AABB
        w, h = physical_size
        corners = [
            self.origin - self.right*w/2 - self.up*h/2,
            self.origin + self.right*w/2 - self.up*h/2,
            self.origin - self.right*w/2 + self.up*h/2,
            self.origin + self.right*w/2 + self.up*h/2,
        ]
        corners_t = torch.stack(corners)
        self.min_corner = corners_t.min(dim=0)[0]
        self.max_corner = corners_t.max(dim=0)[0]

    def get_spatial_bound(self) -> AABB:
        """Invariant I₁."""
        return AABB(self.min_corner, self.max_corner)
        
    def get_frequency_bound(self) -> float:
        """Invariant I₂."""
        return 1.0

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """
        Invariant I₃: Intersect rays with the sensor plane.
        """
        cone = local_rays
        
        # Plane Intersection: t = (center - O) . N / (D . N)
        denom = torch.matmul(cone.directions, self.normal)
        
        # Only capture if ray opposes normal (denom < 0)
        valid_dir = denom < -1e-5
        
        t = torch.matmul(self.origin - cone.origins, self.normal) / denom
        
        # Check positive t
        valid_t = t > 1e-5
        
        # Hit points
        hit_points = cone.origins + t.unsqueeze(-1) * cone.directions
        
        # Project to 2D
        v = hit_points - self.origin
        x = torch.matmul(v, self.right)
        y = torch.matmul(v, self.up)
        
        w, h = self.physical_size
        
        # Check bounds
        in_bounds = (x.abs() <= w/2) & (y.abs() <= h/2)
        
        hit_mask = valid_dir & valid_t & in_bounds
        
        # Accumulate Complex Amplitude
        if hit_mask.any():
            # Map x,y to u,v [0,1]
            u = (x / w) + 0.5
            v = (y / h) + 0.5
            
            # Map to pixels
            px = (u * self.resolution[0]).long()
            py = (v * self.resolution[1]).long()
            
            # Clamp
            px = torch.clamp(px, 0, self.resolution[0]-1)
            py = torch.clamp(py, 0, self.resolution[1]-1)
            
            # Get indices of hits
            hit_indices = torch.nonzero(hit_mask, as_tuple=True)[0]
            
            h_px = px[hit_indices]
            h_py = py[hit_indices]
            
            # Amplitude and Phase
            amp = cone.amplitude[hit_indices]
            phase = cone.phase[hit_indices] # [N_hits, 1]
            
            # Complex Amplitude: A * exp(i * phi)
            # Real = A * cos(phi)
            # Imag = A * sin(phi)
            
            real_part = amp * torch.cos(phase)
            imag_part = amp * torch.sin(phase)
            
            indices = (h_py, h_px)
            
            # Accumulate Phasors
            # buffer[py, px, k, 0] += real
            # buffer[py, px, k, 1] += imag
            
            # Use advanced index_put_ with explicit dimension matching
            # indices defines [N] coordinates. buffer is [H, W, K, 2]
            # We want to add to buffer[h_py, h_px, :, 0]
            
            # Expand real_part from [N, K] to match
            # No need to expand, just broadcast? 
            # index_put_ expects values to match the indexed slice shape
            
            # Let's loop K or reshape? index_put_ supports broadcasting
            # But indices tuple length must match tensor dim or be broadcast
            
            # Correct usage: buffer.index_put_((h_py, h_px), values, accumulate=True)
            # values should be [N, K, 2] if we put into [H, W, K, 2]
            # But we are setting [:, 0] and [:, 1] separately.
            
            # Target: buffer[h_py, h_px, :, 0]
            # We can't easily index the last dim with slice(None) mixed with tensors in PyTorch consistently across versions
            # Better to reshape indices or values.
            
            # Let's construct the full complex tensor [N, K, 2] and add it?
            complex_val = torch.stack([real_part, imag_part], dim=-1)
            self.phasor_buffer.index_put_((h_py, h_px), complex_val, accumulate=True)
            
            # Accumulate Incoherent Energy (for comparison)
            energy = amp ** 2
            self.energy_buffer.index_put_((h_py, h_px), energy, accumulate=True)
            
            # Count hits
            self.counts.index_put_((h_py, h_px), torch.ones_like(h_px, dtype=torch.float), accumulate=True)
            
        B = cone.origins.shape[0]
        return RoutingTensor3D(
            next_direction=cone.directions,
            surface_normal=self.normal.unsqueeze(0).expand(B, 3),
            geometric_depth=t.unsqueeze(-1),
            hit_mask=hit_mask,
            delta_omega=torch.ones((B, 1), device=self.device),
            material_id=torch.zeros((B, 1), device=self.device),
            angular_divergence=torch.zeros((B, 1), device=self.device)
        )

    def get_image(self, mode: str = 'intensity') -> torch.Tensor:
        """
        Return the accumulated image.
        
        Args:
            mode: 'intensity' (incoherent sum) or 'interference' (coherent sum |Σψ|²)
        """
        if mode == 'interference':
            # I = |Re + iIm|^2 = Re^2 + Im^2
            real = self.phasor_buffer[..., 0]
            imag = self.phasor_buffer[..., 1]
            return real**2 + imag**2
        else:
            return self.energy_buffer

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1.0

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return True

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
