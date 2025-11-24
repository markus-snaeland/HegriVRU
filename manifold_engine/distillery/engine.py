"""
Holographic Distillation Engine
================================

Implements contribution-based volumetric distillation using the optics-first
approach defined in the theoretical framework.
"""

import torch
from torch import Tensor
from dataclasses import dataclass
from typing import Optional, Tuple, List, Callable
import numpy as np

from ..core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    MaterialTensor,
    AABB,
    dist_adapt_epsilon,
    spectral_to_rgb
)


@dataclass
class DistillationConfig:
    """Configuration for holographic distillation process."""
    
    # Resolution Parameters
    grid_resolution: Tuple[int, int, int] = (128, 128, 128)
    spectral_bands: int = 5  # K spectral channels
    
    # Lumen Tracking
    lumen_threshold: float = 1.0 / 255.0  # Termination threshold
    max_bounces: int = 8  # Maximum ray bounces
    
    # Distance-Adaptive Epsilon
    eps_base: float = 0.01  # Base angular precision (radians)
    theta_px: float = 1.0 / 1920.0  # Pixel angular size
    
    # Sampling
    samples_per_pixel: int = 64
    importance_sampling: bool = True
    
    # Optimization
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype: torch.dtype = torch.float32
    batch_size: int = 4096  # Rays per batch
    
    # Contribution Field
    contribution_decay: float = 0.95  # Temporal decay factor
    contribution_threshold: float = 0.01  # Minimum contribution to track


class HolographicDistiller:
    """
    Main engine for holographic distillation via contribution manifolds.
    
    This class implements the volumetric rendering pipeline with:
    - Distance-adaptive epsilon routing
    - Lumen contribution tracking
    - Spectral material handling
    - Hierarchical spatial acceleration
    """
    
    def __init__(self, config: DistillationConfig):
        """
        Initialize the distillation engine.
        
        Args:
            config: Configuration parameters
        """
        self.config = config
        self.device = config.device
        self.dtype = config.dtype
        
        # Initialize grids
        self._init_grids()
        
        # Acceleration structures
        self.scene_bounds = None
        self.spatial_grid = None
        
    def _init_grids(self):
        """Initialize volumetric grids for density, color, and contribution."""
        res = self.config.grid_resolution
        K = self.config.spectral_bands
        
        # Density grid [X, Y, Z]
        self.density_grid = torch.zeros(
            res, dtype=self.dtype, device=self.device
        )
        
        # Spectral color grid [X, Y, Z, K]
        self.color_grid = torch.zeros(
            (*res, K), dtype=self.dtype, device=self.device
        )
        
        # Contribution field [X, Y, Z]
        self.contribution_field = torch.zeros(
            res, dtype=self.dtype, device=self.device
        )
        
        # Emission grid (for light sources) [X, Y, Z, K]
        self.emission_grid = torch.zeros(
            (*res, K), dtype=self.dtype, device=self.device
        )
    
    def set_scene_bounds(self, min_corner: Tensor, max_corner: Tensor):
        """
        Set the spatial bounds for the scene.
        
        Args:
            min_corner: [3] minimum coordinates
            max_corner: [3] maximum coordinates
        """
        self.scene_bounds = AABB(min_corner, max_corner)
    
    def add_primitive(
        self,
        positions: Tensor,
        densities: Tensor,
        colors: Tensor,
        emissions: Optional[Tensor] = None
    ):
        """
        Add volumetric primitives to the grid using splatting.
        
        Args:
            positions: [N, 3] world space positions
            densities: [N] density values
            colors: [N, K] spectral colors
            emissions: [N, K] optional emission (for light sources)
        """
        N = positions.shape[0]
        K = self.config.spectral_bands
        
        assert colors.shape == (N, K), f"Colors shape mismatch: {colors.shape}"
        
        # Convert world positions to grid indices
        grid_indices = self._world_to_grid(positions)
        
        # Splat data into grids
        for i in range(N):
            idx = tuple(grid_indices[i].long().cpu().numpy())
            
            # Check bounds
            if not self._is_valid_index(idx):
                continue
            
            # Accumulate density
            self.density_grid[idx] += densities[i]
            
            # Accumulate weighted color
            self.color_grid[idx] += colors[i] * densities[i]
            
            # Accumulate emission if provided
            if emissions is not None:
                self.emission_grid[idx] += emissions[i]
    
    def normalize_grids(self):
        """Normalize color grid by density to get proper RGB values."""
        mask = self.density_grid > 0
        
        # Expand mask for spectral dimension
        mask_expanded = mask.unsqueeze(-1).expand_as(self.color_grid)
        
        # Normalize colors by density
        density_expanded = self.density_grid.unsqueeze(-1).expand_as(self.color_grid)
        self.color_grid[mask_expanded] /= density_expanded[mask_expanded]
    
    def render_view(
        self,
        camera_origin: Tensor,
        camera_directions: Tensor,
        near: float = 0.1,
        far: float = 10.0
    ) -> Tuple[Tensor, Tensor]:
        """
        Render a view from the camera using volumetric ray marching.
        
        Args:
            camera_origin: [3] camera position in world space
            camera_directions: [H, W, 3] ray directions for each pixel
            near: Near clipping plane
            far: Far clipping plane
        
        Returns:
            (rgb_image, depth_map): Rendered RGB image and depth
        """
        H, W = camera_directions.shape[:2]
        rays = camera_directions.reshape(-1, 3)
        N_rays = rays.shape[0]
        
        # Initialize output buffers
        rgb_output = torch.zeros((N_rays, 3), dtype=self.dtype, device=self.device)
        depth_output = torch.zeros((N_rays,), dtype=self.dtype, device=self.device)
        
        # Process rays in batches
        batch_size = self.config.batch_size
        
        for start_idx in range(0, N_rays, batch_size):
            end_idx = min(start_idx + batch_size, N_rays)
            batch_rays = rays[start_idx:end_idx]
            
            # Perform ray marching for this batch
            rgb_batch, depth_batch = self._ray_march_batch(
                camera_origin, batch_rays, near, far
            )
            
            rgb_output[start_idx:end_idx] = rgb_batch
            depth_output[start_idx:end_idx] = depth_batch
        
        # Reshape to image dimensions
        rgb_image = rgb_output.reshape(H, W, 3)
        depth_map = depth_output.reshape(H, W)
        
        return rgb_image, depth_map
    
    def _ray_march_batch(
        self,
        origin: Tensor,
        directions: Tensor,
        near: float,
        far: float
    ) -> Tuple[Tensor, Tensor]:
        """
        Perform volumetric ray marching for a batch of rays.
        
        Args:
            origin: [3] ray origin (shared across batch)
            directions: [B, 3] ray directions
            near: Near clipping distance
            far: Far clipping distance
        
        Returns:
            (colors, depths): [B, 3] RGB colors and [B] depths
        """
        B = directions.shape[0]
        K = self.config.spectral_bands
        num_samples = 64  # Samples per ray
        
        # Normalize directions
        directions = directions / torch.norm(directions, dim=-1, keepdim=True)
        
        # Sample points along rays
        t_vals = torch.linspace(near, far, num_samples, device=self.device)
        dt = (far - near) / num_samples
        
        # Initialize wave packets
        spread_omega = torch.full((B, 1), self.config.eps_base ** 2, device=self.device)
        wavelengths = torch.linspace(0.4, 0.7, K, device=self.device).unsqueeze(0).expand(B, K)
        lumen_accum = torch.ones((B, K), device=self.device)
        
        # Initialize Wave/Quantum properties (Feynman's Dream)
        phase = torch.zeros((B, 1), device=self.device)
        amplitude = torch.sqrt(lumen_accum)  # Amplitude is sqrt(Intensity)
        coherence_mask = torch.ones((B, 1), device=self.device)  # Assume coherent source
        optical_depth = torch.zeros((B, 1), device=self.device)
        
        wave_packets = WavePacket3D(
            origins=origin.unsqueeze(0).expand(B, 3),
            directions=directions,
            spread_omega=spread_omega,
            wavelengths=wavelengths,
            optical_depth=optical_depth,
            phase=phase,
            amplitude=amplitude,
            coherence_mask=coherence_mask,
            lumen_accum=lumen_accum,
            lumen_threshold=self.config.lumen_threshold,
            device=self.device,
            dtype=self.dtype
        )
        
        # Accumulated color and transmittance
        spectral_color = torch.zeros((B, K), device=self.device)
        transmittance = torch.ones((B, K), device=self.device)
        depth = torch.zeros((B,), device=self.device)
        weighted_depth = torch.zeros((B,), device=self.device)
        
        # Ray marching loop
        for t in t_vals:
            # Compute sample positions
            positions = wave_packets.origins + t * wave_packets.directions  # [B, 3]
            
            # Sample density and color from grids
            density = self._sample_grid(self.density_grid, positions)  # [B]
            color = self._sample_grid_spectral(self.color_grid, positions)  # [B, K]
            emission = self._sample_grid_spectral(self.emission_grid, positions)  # [B, K]
            
            # Volume rendering equation
            alpha = 1.0 - torch.exp(-density.unsqueeze(-1) * dt)  # [B, 1]
            weight = transmittance * alpha  # [B, K]
            
            # Accumulate color (emissive + transmitted)
            spectral_color += weight * (color + emission)
            
            # Accumulate depth
            weight_sum = weight.sum(dim=-1)  # [B]
            weighted_depth += weight_sum * t
            
            # Update transmittance
            transmittance *= (1.0 - alpha)
            
            # Update lumen accumulation
            wave_packets = wave_packets.attenuate(1.0 - alpha)
            
            # Early ray termination
            if not wave_packets.is_active().any():
                break
        
        # Convert spectral to RGB
        rgb_colors = spectral_to_rgb(spectral_color, wavelengths[0])
        
        # Normalize depth
        total_weight = 1.0 - transmittance.mean(dim=-1)
        depth = torch.where(
            total_weight > 0,
            weighted_depth / total_weight.clamp(min=1e-6),
            torch.full_like(weighted_depth, far)
        )
        
        return rgb_colors, depth
    
    def compute_contribution_field(
        self,
        camera_positions: List[Tensor],
        importance_threshold: float = 0.01
    ):
        """
        Compute contribution field by back-projecting importance from camera views.
        
        Args:
            camera_positions: List of [3] camera positions
            importance_threshold: Minimum contribution to consider
        """
        self.contribution_field.zero_()
        
        for cam_pos in camera_positions:
            # Generate rays from camera
            directions = self._generate_camera_rays(cam_pos)
            
            # Trace rays and accumulate contribution
            self._trace_contribution(cam_pos, directions, importance_threshold)
    
    def _generate_camera_rays(self, camera_pos: Tensor, resolution: int = 32) -> Tensor:
        """Generate hemispherical ray directions from camera."""
        # Simple Fibonacci sphere sampling for now
        num_rays = resolution * resolution
        directions = WavePacket3D.fibonacci_sphere_samples(num_rays, self.device)
        
        return directions
    
    def _trace_contribution(
        self,
        origin: Tensor,
        directions: Tensor,
        threshold: float
    ):
        """Trace rays and accumulate contribution to voxels."""
        N = directions.shape[0]
        
        # Similar to ray marching but accumulating contribution
        near, far = 0.1, 10.0
        num_samples = 64
        t_vals = torch.linspace(near, far, num_samples, device=self.device)
        
        for t in t_vals:
            positions = origin.unsqueeze(0) + t * directions  # [N, 3]
            
            # Convert to grid indices
            grid_indices = self._world_to_grid(positions)
            
            # Accumulate contribution
            for i in range(N):
                idx = tuple(grid_indices[i].long().cpu().numpy())
                if self._is_valid_index(idx):
                    # Contribution decreases with distance
                    contrib = 1.0 / (1.0 + t)
                    if contrib > threshold:
                        self.contribution_field[idx] += contrib
    
    def _world_to_grid(self, positions: Tensor) -> Tensor:
        """
        Convert world space positions to grid indices.
        
        Args:
            positions: [N, 3] world positions
        
        Returns:
            [N, 3] grid indices (continuous)
        """
        if self.scene_bounds is None:
            raise ValueError("Scene bounds not set. Call set_scene_bounds() first.")
        
        # Normalize to [0, 1]
        size = self.scene_bounds.size()
        normalized = (positions - self.scene_bounds.min_corner) / size
        
        # Scale to grid resolution
        res = torch.tensor(self.config.grid_resolution, device=self.device, dtype=self.dtype)
        grid_pos = normalized * (res - 1)
        
        return grid_pos
    
    def _is_valid_index(self, idx: Tuple[int, int, int]) -> bool:
        """Check if grid index is within bounds."""
        res = self.config.grid_resolution
        return all(0 <= idx[i] < res[i] for i in range(3))
    
    def _sample_grid(self, grid: Tensor, positions: Tensor) -> Tensor:
        """
        Sample scalar grid at world positions using trilinear interpolation.
        
        Args:
            grid: [X, Y, Z] scalar grid
            positions: [N, 3] world positions
        
        Returns:
            [N] sampled values
        """
        grid_pos = self._world_to_grid(positions)  # [N, 3]
        return self._trilinear_interpolate(grid, grid_pos)
    
    def _sample_grid_spectral(self, grid: Tensor, positions: Tensor) -> Tensor:
        """
        Sample spectral grid at world positions using trilinear interpolation.
        
        Args:
            grid: [X, Y, Z, K] spectral grid
            positions: [N, 3] world positions
        
        Returns:
            [N, K] sampled spectral values
        """
        grid_pos = self._world_to_grid(positions)  # [N, 3]
        K = grid.shape[-1]
        
        # Sample each spectral band
        result = torch.stack([
            self._trilinear_interpolate(grid[..., k], grid_pos)
            for k in range(K)
        ], dim=-1)
        
        return result
    
    def _trilinear_interpolate(self, grid: Tensor, positions: Tensor) -> Tensor:
        """
        Trilinear interpolation in 3D grid.
        
        Args:
            grid: [X, Y, Z] scalar grid
            positions: [N, 3] continuous grid positions
        
        Returns:
            [N] interpolated values
        """
        N = positions.shape[0]
        res = torch.tensor(self.config.grid_resolution, device=self.device)
        
        # Get integer and fractional parts
        i0 = torch.floor(positions).long()
        i1 = torch.clamp(i0 + 1, max=res - 1)
        i0 = torch.clamp(i0, min=0)
        
        t = positions - i0.float()
        
        # Sample 8 corners
        c000 = grid[i0[:, 0], i0[:, 1], i0[:, 2]]
        c001 = grid[i0[:, 0], i0[:, 1], i1[:, 2]]
        c010 = grid[i0[:, 0], i1[:, 1], i0[:, 2]]
        c011 = grid[i0[:, 0], i1[:, 1], i1[:, 2]]
        c100 = grid[i1[:, 0], i0[:, 1], i0[:, 2]]
        c101 = grid[i1[:, 0], i0[:, 1], i1[:, 2]]
        c110 = grid[i1[:, 0], i1[:, 1], i0[:, 2]]
        c111 = grid[i1[:, 0], i1[:, 1], i1[:, 2]]
        
        # Interpolate along x
        c00 = c000 * (1 - t[:, 0]) + c100 * t[:, 0]
        c01 = c001 * (1 - t[:, 0]) + c101 * t[:, 0]
        c10 = c010 * (1 - t[:, 0]) + c110 * t[:, 0]
        c11 = c011 * (1 - t[:, 0]) + c111 * t[:, 0]
        
        # Interpolate along y
        c0 = c00 * (1 - t[:, 1]) + c10 * t[:, 1]
        c1 = c01 * (1 - t[:, 1]) + c11 * t[:, 1]
        
        # Interpolate along z
        result = c0 * (1 - t[:, 2]) + c1 * t[:, 2]
        
        return result
    
    def export_density_grid(self) -> np.ndarray:
        """Export density grid as NumPy array."""
        return self.density_grid.cpu().numpy()
    
    def export_rgb_grid(self) -> np.ndarray:
        """Export RGB color grid as NumPy array."""
        # Convert spectral to RGB
        K = self.config.spectral_bands
        X, Y, Z = self.config.grid_resolution
        
        # Reshape for batch processing
        spectral_flat = self.color_grid.reshape(-1, K)
        wavelengths = torch.linspace(0.4, 0.7, K, device=self.device)
        
        # Convert to RGB
        rgb_flat = spectral_to_rgb(spectral_flat, wavelengths)
        rgb_grid = rgb_flat.reshape(X, Y, Z, 3)
        
        return rgb_grid.cpu().numpy()
    
    def export_contribution_field(self) -> np.ndarray:
        """Export contribution field as NumPy array."""
        return self.contribution_field.cpu().numpy()
