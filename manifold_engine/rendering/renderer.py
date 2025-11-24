"""
Volumetric Renderer
===================

High-level rendering interface for the HegriVRU engine.
"""

import torch
from torch import Tensor
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import math


@dataclass
class Camera:
    """Camera parameters for volumetric rendering."""
    
    position: Tensor  # [3] camera position in world space
    look_at: Tensor  # [3] point camera is looking at
    up: Tensor  # [3] up vector
    fov: float = 60.0  # Field of view in degrees
    aspect_ratio: float = 16.0 / 9.0  # Width / height
    near: float = 0.1  # Near clipping plane
    far: float = 100.0  # Far clipping plane
    
    def __post_init__(self):
        """Ensure tensors are on the same device."""
        device = self.position.device
        self.look_at = self.look_at.to(device)
        self.up = self.up.to(device)
    
    def get_ray_directions(self, width: int, height: int) -> Tensor:
        """
        Generate ray directions for each pixel.
        
        Args:
            width: Image width in pixels
            height: Image height in pixels
        
        Returns:
            [height, width, 3] ray directions in world space
        """
        device = self.position.device
        
        # Compute camera basis vectors
        forward = self.look_at - self.position
        forward = forward / torch.norm(forward)
        
        right = torch.cross(forward, self.up)
        right = right / torch.norm(right)
        
        up = torch.cross(right, forward)
        up = up / torch.norm(up)
        
        # Compute viewport dimensions
        fov_rad = math.radians(self.fov)
        viewport_height = 2.0 * math.tan(fov_rad / 2.0)
        viewport_width = viewport_height * self.aspect_ratio
        
        # Generate pixel coordinates
        i = torch.linspace(-viewport_width / 2, viewport_width / 2, width, device=device)
        j = torch.linspace(viewport_height / 2, -viewport_height / 2, height, device=device)
        
        ii, jj = torch.meshgrid(i, j, indexing='xy')
        
        # Compute ray directions
        directions = (
            forward.unsqueeze(0).unsqueeze(0) +
            ii.unsqueeze(-1) * right.unsqueeze(0).unsqueeze(0) +
            jj.unsqueeze(-1) * up.unsqueeze(0).unsqueeze(0)
        )
        
        # Normalize
        directions = directions / torch.norm(directions, dim=-1, keepdim=True)
        
        # Transpose to [height, width, 3]
        return directions.permute(1, 0, 2)
    
    def orbit(self, azimuth_deg: float, elevation_deg: float, distance: float):
        """
        Set camera position using orbital coordinates.
        
        Args:
            azimuth_deg: Azimuth angle in degrees
            elevation_deg: Elevation angle in degrees
            distance: Distance from look_at point
        """
        azimuth = math.radians(azimuth_deg)
        elevation = math.radians(elevation_deg)
        
        # Spherical to Cartesian
        x = distance * math.cos(elevation) * math.sin(azimuth)
        y = distance * math.sin(elevation)
        z = distance * math.cos(elevation) * math.cos(azimuth)
        
        device = self.look_at.device
        self.position = self.look_at + torch.tensor([x, y, z], device=device, dtype=self.look_at.dtype)


@dataclass
class RenderConfig:
    """Configuration for volumetric rendering."""
    
    # Image resolution
    width: int = 1920
    height: int = 1080
    
    # Sampling
    samples_per_ray: int = 128
    samples_per_pixel: int = 1  # For anti-aliasing
    
    # Ray marching
    near_clip: float = 0.1
    far_clip: float = 100.0
    step_size: float = 0.01
    
    # Optimization
    use_early_termination: bool = True
    transmittance_threshold: float = 0.01
    
    # Background
    background_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    
    # Device
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype: torch.dtype = torch.float32


class VolumetricRenderer:
    """
    High-level volumetric renderer using the HegriVRU engine.
    
    This class provides a simple interface for rendering volumetric scenes
    using the holographic distillation approach.
    """
    
    def __init__(self, config: RenderConfig):
        """
        Initialize the renderer.
        
        Args:
            config: Rendering configuration
        """
        self.config = config
        self.device = config.device
        self.dtype = config.dtype
        
        # Background color tensor
        self.background = torch.tensor(
            config.background_color,
            device=self.device,
            dtype=self.dtype
        )
    
    def render(
        self,
        distiller,  # HolographicDistiller instance
        camera: Camera,
        save_depth: bool = False
    ) -> Tensor:
        """
        Render a view from the given camera.
        
        Args:
            distiller: HolographicDistiller instance with scene data
            camera: Camera parameters
            save_depth: Whether to return depth map
        
        Returns:
            RGB image tensor [H, W, 3] (and optionally depth map [H, W])
        """
        # Generate ray directions
        ray_dirs = camera.get_ray_directions(self.config.width, self.config.height)
        
        # Render using distiller
        rgb_image, depth_map = distiller.render_view(
            camera.position,
            ray_dirs,
            near=camera.near,
            far=camera.far
        )
        
        # Apply background color where no geometry was hit
        alpha = (depth_map < camera.far).float().unsqueeze(-1)
        rgb_image = rgb_image * alpha + self.background * (1 - alpha)
        
        # Clamp to valid range
        rgb_image = torch.clamp(rgb_image, 0.0, 1.0)
        
        if save_depth:
            return rgb_image, depth_map
        return rgb_image
    
    def render_turntable(
        self,
        distiller,
        center: Tensor,
        distance: float = 5.0,
        num_frames: int = 360,
        elevation: float = 30.0
    ) -> Tensor:
        """
        Render a turntable animation around a center point.
        
        Args:
            distiller: HolographicDistiller instance
            center: [3] center point to orbit around
            distance: Camera distance from center
            num_frames: Number of frames to render
            elevation: Elevation angle in degrees
        
        Returns:
            [num_frames, H, W, 3] video tensor
        """
        frames = []
        
        # Create camera
        camera = Camera(
            position=torch.zeros(3, device=self.device, dtype=self.dtype),
            look_at=center,
            up=torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=self.dtype),
            fov=60.0,
            aspect_ratio=self.config.width / self.config.height
        )
        
        for i in range(num_frames):
            azimuth = (i / num_frames) * 360.0
            camera.orbit(azimuth, elevation, distance)
            
            # Render frame
            frame = self.render(distiller, camera)
            frames.append(frame)
        
        # Stack into video tensor
        video = torch.stack(frames, dim=0)
        return video
    
    def render_depth_map(self, distiller, camera: Camera) -> Tensor:
        """
        Render depth map from the given camera.
        
        Args:
            distiller: HolographicDistiller instance
            camera: Camera parameters
        
        Returns:
            Depth map [H, W]
        """
        _, depth_map = self.render(distiller, camera, save_depth=True)
        return depth_map
    
    def render_normal_map(self, distiller, camera: Camera) -> Tensor:
        """
        Render surface normal map from the given camera.
        
        Args:
            distiller: HolographicDistiller instance
            camera: Camera parameters
        
        Returns:
            Normal map [H, W, 3]
        """
        # Get depth map
        depth_map = self.render_depth_map(distiller, camera)
        
        # Compute gradients (simple finite differences)
        H, W = depth_map.shape
        
        # Sobel-like gradient computation
        dx = torch.zeros_like(depth_map)
        dy = torch.zeros_like(depth_map)
        
        dx[:, 1:-1] = (depth_map[:, 2:] - depth_map[:, :-2]) / 2.0
        dy[1:-1, :] = (depth_map[2:, :] - depth_map[:-2, :]) / 2.0
        
        # Compute normals from gradients
        normals = torch.stack([dx, dy, torch.ones_like(depth_map)], dim=-1)
        normals = normals / torch.norm(normals, dim=-1, keepdim=True)
        
        # Map to [0, 1] for visualization
        normals = (normals + 1.0) / 2.0
        
        return normals
    
    def to_numpy(self, tensor: Tensor) -> np.ndarray:
        """Convert tensor to NumPy array (H, W, C) format."""
        return tensor.cpu().numpy()
    
    def to_uint8(self, tensor: Tensor) -> np.ndarray:
        """Convert tensor to uint8 NumPy array for image saving."""
        array = self.to_numpy(tensor)
        return (array * 255).clip(0, 255).astype(np.uint8)
    
    def save_image(self, image: Tensor, path: str):
        """
        Save rendered image to file.
        
        Args:
            image: [H, W, 3] RGB image tensor
            path: Output file path
        """
        try:
            from PIL import Image
            array = self.to_uint8(image)
            img = Image.fromarray(array)
            img.save(path)
        except ImportError:
            # Fallback to imageio if PIL not available
            try:
                import imageio
                array = self.to_uint8(image)
                imageio.imwrite(path, array)
            except ImportError:
                raise ImportError("Please install PIL or imageio to save images")
    
    def save_video(self, frames: Tensor, path: str, fps: int = 30):
        """
        Save rendered frames as video.
        
        Args:
            frames: [T, H, W, 3] video tensor
            path: Output file path
            fps: Frames per second
        """
        try:
            import imageio
            frames_uint8 = [(frame.cpu().numpy() * 255).clip(0, 255).astype(np.uint8) 
                           for frame in frames]
            imageio.mimsave(path, frames_uint8, fps=fps)
        except ImportError:
            raise ImportError("Please install imageio to save videos")
