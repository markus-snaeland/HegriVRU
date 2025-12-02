import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D

@dataclass
class LightQuanta:
    """
    Represents a batch of light packets (photons/rays).
    
    All tensors are [N, ...].
    """
    positions: torch.Tensor      # [N, 3] World space
    directions: torch.Tensor     # [N, 3] Normalized
    wavelengths: torch.Tensor    # [N, 1]
    polarizations: torch.Tensor  # [N, 3] Normalized
    intensities: torch.Tensor    # [N, 1] Energy/Brightness
    
    def to(self, device):
        return LightQuanta(
            self.positions.to(device),
            self.directions.to(device),
            self.wavelengths.to(device),
            self.polarizations.to(device),
            self.intensities.to(device)
        )
    
    def __len__(self):
        return self.positions.shape[0]

class HolographicMemory:
    """
    The 'Light Memory' on the input side of the hologram.
    Accumulates incoming light quanta for the current frame.
    """
    def __init__(self, capacity: int = 1000000, device='cpu'):
        self.capacity = capacity
        self.device = device
        self.buffer: List[LightQuanta] = []
        self.total_quanta = 0
        
    def accumulate(self, quanta: LightQuanta):
        """Paint the hologram with a wavemap (store incoming light)."""
        self.buffer.append(quanta.to(self.device))
        self.total_quanta += len(quanta)
        
    def clear(self):
        self.buffer = []
        self.total_quanta = 0
        
    def get_batch(self) -> Optional[LightQuanta]:
        """Merge all buffered quanta into a single batch for processing."""
        if not self.buffer:
            return None
            
        return LightQuanta(
            torch.cat([q.positions for q in self.buffer]),
            torch.cat([q.directions for q in self.buffer]),
            torch.cat([q.wavelengths for q in self.buffer]),
            torch.cat([q.polarizations for q in self.buffer]),
            torch.cat([q.intensities for q in self.buffer])
        )

class HolographicInstance:
    """
    A specific instance of a Neural Hologram in the world.
    """
    def __init__(
        self, 
        model: HopfieldRayTransfer3D, 
        position: Tuple[float, float, float] = (0,0,0),
        radius: float = 1.0,
        device='cuda'
    ):
        self.model = model
        self.position = torch.tensor(position, device=device).view(1, 3)
        self.radius = radius
        self.device = device
        self.memory = HolographicMemory(device=device)
        
    def world_to_local(self, quanta: LightQuanta) -> LightQuanta:
        """Transform world space rays to local unit sphere space."""
        # Translate
        local_pos = (quanta.positions - self.position) / self.radius
        # Direction and Polarization are vectors, just rotate (identity for now)
        # Wavelength/Intensity are invariant
        return LightQuanta(
            local_pos,
            quanta.directions,
            quanta.wavelengths,
            quanta.polarizations,
            quanta.intensities
        )
        
    def local_to_world(self, pos: torch.Tensor, dir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform local output back to world space."""
        world_pos = (pos * self.radius) + self.position
        world_dir = dir # Assuming no rotation for now
        return world_pos, world_dir

class ForwardRenderer:
    """
    Simulates the 'Lightworm' effect:
    1. Light Sources -> Hologram Memory (Paint)
    2. Hologram Memory -> Neural Model -> Exit Rays (Glow)
    3. Exit Rays -> Camera (Slide)
    """
    def __init__(self, width=800, height=600, fov=60.0, device='cuda'):
        self.width = width
        self.height = height
        self.fov = fov
        self.device = device
        self.image_buffer = torch.zeros((height, width, 3), device=device)
        
    def clear_image(self):
        self.image_buffer.zero_()
        
    def process_hologram(self, instance: HolographicInstance):
        """
        The 'Siren on the other end of the rainbow' picks up the input signal.
        """
        input_quanta = instance.memory.get_batch()
        if input_quanta is None:
            return None
            
        # 1. Transform to Local Space
        local_quanta = instance.world_to_local(input_quanta)
        
        # 2. Run the Hopfield Hybrid Model
        # The model takes (pos, dir, wave, pol)
        with torch.no_grad():
            out_pos, out_dir, out_omega, out_pol, out_opl, out_amp = instance.model(
                local_quanta.positions,
                local_quanta.directions,
                local_quanta.wavelengths,
                local_quanta.polarizations
            )
            
        # 3. Transform back to World Space
        world_pos, world_dir = instance.local_to_world(out_pos, out_dir)
        
        # 4. Return Exit Quanta (The "Glow")
        # Intensity is modulated by the model's amplitude prediction
        out_intensity = local_quanta.intensities * out_amp
        
        return LightQuanta(
            world_pos,
            world_dir,
            local_quanta.wavelengths,
            out_pol,
            out_intensity
        )
        
    def splat_to_camera(self, quanta: LightQuanta, camera_pos: torch.Tensor, camera_lookat: torch.Tensor):
        """
        Project exit rays onto the camera sensor.
        This is a simplified 'Splatting' or 'Point Rendering'.
        We treat the exit points as emissive particles.
        """
        # Simple Pinhole Camera Model
        cam_forward = torch.nn.functional.normalize(camera_lookat - camera_pos, dim=0)
        
        up = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        cam_right = torch.nn.functional.normalize(torch.cross(cam_forward, up), dim=0)
        cam_up = torch.nn.functional.normalize(torch.cross(cam_right, cam_forward), dim=0)
        
        # Vector from camera to particle
        rel_pos = quanta.positions - camera_pos
        
        # Project onto camera basis
        z = (rel_pos * cam_forward).sum(dim=1)
        x = (rel_pos * cam_right).sum(dim=1)
        y = (rel_pos * cam_up).sum(dim=1)
        
        # Filter points behind camera
        mask = z > 0.1
        if not mask.any():
            return
            
        x = x[mask]
        y = y[mask]
        z = z[mask]
        intensities = quanta.intensities[mask]
        wavelengths = quanta.wavelengths[mask]
        
        # Perspective Divide
        aspect = self.width / self.height
        fov_rad = self.fov * 3.14159 / 180.0
        scale = 1.0 / torch.tan(torch.tensor(fov_rad / 2.0))
        
        u = (x / z) * scale / aspect
        v = (y / z) * scale
        
        # Map to Screen Coordinates [-1, 1] -> [0, W/H]
        u_px = ((u + 1.0) * 0.5 * self.width).long()
        v_px = ((1.0 - v) * 0.5 * self.height).long() # Flip Y
        
        # Bounds Check
        valid = (u_px >= 0) & (u_px < self.width) & (v_px >= 0) & (v_px < self.height)
        
        u_px = u_px[valid]
        v_px = v_px[valid]
        intensities = intensities[valid]
        wavelengths = wavelengths[valid]
        
        # Accumulate (Additive Blending)
        # Convert Wavelength to RGB (Simplified)
        # Red: 650nm, Green: 530nm, Blue: 450nm
        r = torch.exp(-0.5 * ((wavelengths - 0.650) / 0.05)**2)
        g = torch.exp(-0.5 * ((wavelengths - 0.530) / 0.05)**2)
        b = torch.exp(-0.5 * ((wavelengths - 0.450) / 0.05)**2)
        
        colors = torch.cat([r, g, b], dim=1) * intensities
        
        # Scatter Add (This can be slow in Python, but fine for demo)
        # We use index_put_ for accumulation
        indices = v_px * self.width + u_px
        
        # Flatten image buffer for scatter
        flat_img = self.image_buffer.view(-1, 3)
        flat_img.index_add_(0, indices, colors)
        
    def save_image(self, filename: str):
        # Tone mapping (Reinhard)
        img = self.image_buffer / (1.0 + self.image_buffer)
        # Gamma correction
        img = torch.pow(img, 1.0/2.2)
        
        img_np = (img.cpu().numpy() * 255).astype(np.uint8)
        
        from PIL import Image
        Image.fromarray(img_np).save(filename)
