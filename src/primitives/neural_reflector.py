"""
Neural Reflector Primitive
==========================

A Neural Hologram that acts as a surface/volume interaction manifold.
Implements IHologram.transfer() via a trained SIREN network.

Learns the Transfer Function (BRDF/BSDF/Wigner Slice):
    T(x, w_in, w_out) -> Throughput (Attenuation/Gain)

Where:
    x: Surface point
    w_in: Incident light direction (from Emitter)
    w_out: View direction (to Camera or next bounce)
    
Output describes how much of the incident light is routed to the view direction.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any
from pathlib import Path

from src.core.contracts import IHologram, IPrimitiveAnchor
from src.manifold_engine.core.data_structures import IlluminationResult, AABB, WavePacket3D, RoutingTensor3D
from src.manifold_engine.distillery.neural_hologram import SirenLayer

class ReflectorNetwork(nn.Module):
    """
    SIREN network for spatially varying transfer function.
    Input: (x, y, z, view_x, view_y, view_z, inc_x, inc_y, inc_z, wavelength) [N, 10]
    Output: (Throughput_R, Throughput_G, Throughput_B) [N, 3]
    """
    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, omega_0: float = 30.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.omega_0 = omega_0
        
        layers = []
        # Input: 10 (Pos + View + Inc + Lambda)
        layers.append(SirenLayer(10, hidden_dim, omega_0=omega_0, is_first=True))
        
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))
            
        # Output: 3 (RGB Throughput)
        layers.append(SirenLayer(hidden_dim, 3, omega_0=omega_0, is_last=True))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class NeuralReflector(IHologram, IPrimitiveAnchor):
    """
    Runtime wrapper for a trained Reflector Network.
    """
    def __init__(
        self,
        network: ReflectorNetwork,
        bounds: AABB,
        metadata: Dict[str, Any] = None,
        device: torch.device = None
    ):
        self.network = network
        self.bounds = bounds
        self.metadata = metadata or {}
        self.device = device or torch.device('cpu')
        self.network.to(self.device)
        self.network.eval() # Inference mode by default
        
    def illuminate(self, target_points: torch.Tensor) -> IlluminationResult:
        """
        Reflectors are not light sources (usually).
        Return zero light.
        """
        N = target_points.shape[0]
        zeros = torch.zeros(N, 1, device=self.device)
        zeros_3 = torch.zeros(N, 3, device=self.device)
        
        return IlluminationResult(
            intensity=zeros,
            color=zeros_3,
            incident_direction=zeros_3 + torch.tensor([0., 0., 1.], device=self.device) # Dummy direction
        )

    def transfer(self, surface_points: torch.Tensor, incident_light: IlluminationResult, view_direction: torch.Tensor) -> torch.Tensor:
        """
        Compute throughput for given incident light and view direction.
        Returns: [N, 3] RGB radiance contribution.
        """
        if surface_points.device != self.device:
            surface_points = surface_points.to(self.device)
        if view_direction.device != self.device:
            view_direction = view_direction.to(self.device)
        
        # We need to pass inputs to SIREN:
        # (x, y, z, view_x, view_y, view_z, inc_x, inc_y, inc_z, lambda)
        # incident_light has incident_direction [N, 3]
        
        # What about wavelength? 
        # For RGB, we might query for 3 wavelengths or assume SIREN handles RGB directly.
        # ReflectorNetwork output is 3 (RGB).
        # Input assumes ONE wavelength?
        # "Input: (..., wavelength) [N, 10]"
        # But we want RGB output.
        # If we pass a single wavelength (e.g. green), we get RGB response?
        # That means fluorescence? Or just "Response to Green".
        # Usually BRDF is spectral.
        # If we want RGB, we should probably query for R, G, B wavelengths separately or have the network handle "White Light" input?
        
        # Let's assume the network is trained to output (Throughput_R, Throughput_G, Throughput_B) 
        # for a canonical "White" input or specific bands.
        # If the input is 10D with 1 lambda, it means "Response at lambda".
        # But we return 3 values.
        
        # Simplified MVP: We pass a dummy wavelength (0.55) and get RGB throughput.
        # Or the network learns RGB albedo modulation.
        
        N = surface_points.shape[0]
        lambda_in = torch.full((N, 1), 0.55, device=self.device) # Dummy Green
        
        # Incident direction
        inc_dir = incident_light.incident_direction
        if inc_dir.device != self.device:
            inc_dir = inc_dir.to(self.device)
            
        # Concatenate
        # x: [N, 3], view: [N, 3], inc: [N, 3], lam: [N, 1] -> [N, 10]
        net_input = torch.cat([surface_points, view_direction, inc_dir, lambda_in], dim=1)
        
        with torch.no_grad():
            throughput_rgb = self.network(net_input) # [N, 3]
            
        # Enforce physical validity (non-negative)
        throughput_rgb = torch.relu(throughput_rgb)
        
        # Output Radiance = Incident Radiance * Throughput
        # Incident Radiance is incident_light.intensity * incident_light.color
        # Intensity [N, 1], Color [N, 3]
        
        inc_radiance = incident_light.intensity * incident_light.color # [N, 3]
        if inc_radiance.device != self.device:
            inc_radiance = inc_radiance.to(self.device)
            
        # BRDF modulation
        # L_out = L_in * BRDF * cos(theta)
        # Is cos(theta) baked into throughput? "Transfer Function" usually implies the whole thing.
        # Let's assume SIREN learns the whole transfer T = BRDF * cos(theta).
        
        final_radiance = inc_radiance * throughput_rgb
        
        return final_radiance

    # --- IPrimitiveAnchor Implementation ---
    
    def get_spatial_bound(self) -> AABB:
        return self.bounds
        
    def get_frequency_bound(self) -> float:
        return 100.0 
        
    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """
        Ray-AABB Intersection.
        Updates geometric_depth and hit_mask.
        """
        origins = local_rays.origins
        dirs = local_rays.directions
        
        inv_dir = 1.0 / (dirs + 1e-10)
        t0 = (self.bounds.min_corner - origins) * inv_dir
        t1 = (self.bounds.max_corner - origins) * inv_dir
        t_min = torch.min(t0, t1)
        t_max = torch.max(t0, t1)
        
        t_enter = torch.max(t_min, dim=1)[0]
        t_exit = torch.min(t_max, dim=1)[0]
        
        # Hit if t_enter <= t_exit and t_exit > 0
        hit = (t_enter <= t_exit) & (t_exit > 1e-4)
        
        # Depth is t_enter (if outside) or 0 (if inside) or t_exit?
        # We want the first surface hit.
        # If we are inside, we hit the surface immediately? Or we exit?
        # For a solid reflector, we hit the "skin".
        # If inside, we assume we are at depth 0 (already there) or we hit exit?
        # Primary rays usually start outside.
        
        depth = torch.where(t_enter > 0, t_enter, torch.zeros_like(t_enter))
        # If t_enter < 0 and hit is true, we are inside. Depth = 0?
        # Let's say depth = t_enter if t_enter > 0 else 0.
        # But if t_enter < 0, we might want to exit.
        # For Reflector, we usually care about ENTRY.
        
        N = origins.shape[0]
        
        # Surface Normal at hit point
        # For AABB, normal is axis-aligned.
        # Hit point P = O + t*D
        P = origins + depth.unsqueeze(1) * dirs
        
        # Determine which face was hit
        # (approximate by distance to planes)
        # Dist to min_x: |x - min_x|
        center = self.bounds.center()
        half_size = self.bounds.size() / 2
        local_P = P - center
        
        # Normalize to [-1, 1] box
        norm_P = local_P / half_size
        
        # Max component determines face
        # We want soft normal or hard face normal? Hard.
        # Argmax of abs(norm_P)
        abs_norm_P = torch.abs(norm_P)
        max_val, max_idx = torch.max(abs_norm_P, dim=1) # [N]
        
        # Normal is sign(norm_P[max_idx]) along axis max_idx
        # Gather sign
        signs = torch.sign(torch.gather(norm_P, 1, max_idx.unsqueeze(1))).squeeze()
        
        normals = torch.zeros_like(P)
        normals.scatter_(1, max_idx.unsqueeze(1), signs.unsqueeze(1))
        
        return RoutingTensor3D(
            next_direction=dirs, # Unchanged until transfer
            surface_normal=normals,
            geometric_depth=depth.unsqueeze(1),
            hit_mask=hit.unsqueeze(1),
            delta_omega=torch.ones(N, 1, device=self.device),
            material_id=torch.zeros(N, 1, dtype=torch.long, device=self.device)
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1.0

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return True

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], device=self.device)

    # --- Serialization ---
    
    def save(self, path: str):
        data = {
            'state_dict': self.network.state_dict(),
            'config': {
                'hidden_dim': self.network.hidden_dim,
                'num_layers': self.network.num_layers,
                'omega_0': self.network.omega_0
            },
            'bounds': {
                'min': self.bounds.min_corner.cpu().tolist(),
                'max': self.bounds.max_corner.cpu().tolist()
            },
            'metadata': self.metadata
        }
        torch.save(data, path)
        
    @classmethod
    def load(cls, path: str, device: torch.device = None) -> 'NeuralReflector':
        data = torch.load(path, map_location=device)
        config = data['config']
        
        network = ReflectorNetwork(**config)
        network.load_state_dict(data['state_dict'])
        
        bounds = AABB(
            torch.tensor(data['bounds']['min'], device=device),
            torch.tensor(data['bounds']['max'], device=device)
        )
        
        return cls(network, bounds, data.get('metadata'), device)

