"""
Visualize Sensor Image (Single Sphere)
======================================

Renders a single sphere from a sensor's perspective, converting the 
physics tensors (Surface Normal) directly into a visible colorspace.

This demonstrates the "Holographic" nature: we query the manifold 
at the sensor plane and visualize the returned field.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path

# Add path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D
from src.oracles.analytic import AnalyticSnellOracle3D
from src.manifold_engine.core.data_structures import WavePacket3D

def generate_pinhole_wave_packets(
    width: int, 
    height: int, 
    fov_deg: float, 
    origin: torch.Tensor, 
    look_at: torch.Tensor, 
    up: torch.Tensor,
    device: torch.device
):
    """
    Generate wave packet directions for a pinhole sensor (training data generation).
    """
    aspect_ratio = width / height
    fov_rad = np.deg2rad(fov_deg)
    
    # Camera coordinate system
    w = (look_at - origin)
    w = w / torch.norm(w)
    u = torch.cross(up, w)
    u = u / torch.norm(u)
    v = torch.cross(w, u)
    
    # Screen dimensions
    viewport_height = 2.0 * np.tan(fov_rad / 2)
    viewport_width = aspect_ratio * viewport_height
    
    # Pixel grid
    x = torch.linspace(-viewport_width/2, viewport_width/2, width, device=device)
    y = torch.linspace(viewport_height/2, -viewport_height/2, height, device=device) # Top-down
    
    grid_x, grid_y = torch.meshgrid(x, y, indexing='xy')
    
    # Ray directions (local)
    # dir = u*x + v*y + w*1 (focal length = 1)
    directions = (
        u.view(1, 1, 3) * grid_x.unsqueeze(-1) + 
        v.view(1, 1, 3) * grid_y.unsqueeze(-1) + 
        w.view(1, 1, 3)
    )
    
    # Normalize
    directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    
    # Flatten
    flat_dirs = directions.reshape(-1, 3)
    flat_origins = origin.view(1, 3).expand(flat_dirs.shape[0], 3)
    
    return flat_origins, flat_dirs

def render_sensor():
    print("Initializing Sensor Render...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # 1. Setup Scene
    # Sphere at (0, 0, 0)
    sphere = AnalyticSphere3D(center=[0.0, 0.0, 0.0], radius=1.0, ior=1.5, device=device)
    oracle = AnalyticSnellOracle3D(sphere, device=device)
    
    # 2. Setup Sensor (Camera)
    width, height = 512, 512
    origin = torch.tensor([0.0, 0.0, -3.0], dtype=torch.float32, device=device)
    look_at = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    
    print(f"Generating {width}x{height} rays...")
    ray_origins, ray_dirs = generate_pinhole_wave_packets(width, height, 45.0, origin, look_at, up, device)
    
    query = WavePacket3D(
        origins=ray_origins,
        directions=ray_dirs,
        spread_omega=torch.zeros(len(ray_origins), 1, device=device),
        wavelengths=torch.ones(len(ray_origins), 1, device=device),
        optical_depth=torch.zeros(len(ray_origins), 1, device=device),
        phase=torch.zeros(len(ray_origins), 1, device=device),
        amplitude=torch.ones(len(ray_origins), 1, device=device),
        coherence_mask=torch.ones(len(ray_origins), 1, device=device),
        lumen_accum=torch.ones(len(ray_origins), 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    # 3. Query Oracle
    print("Querying Manifold...")
    routing = oracle.query_flow(query)
    
    # 4. Convert to Colorspace (Visualization)
    # We map Surface Normal (x, y, z) -> RGB
    # Normal is in [-1, 1], map to [0, 1]
    
    hits = routing.hit_mask.cpu() # [N]
    normals = routing.surface_normal.cpu() # [N, 3]
    
    # Create image buffer (Black background)
    image = torch.zeros((height * width, 3), dtype=torch.float32)
    
    # Map normals to RGB: 0.5 * (n + 1)
    rgb_normals = 0.5 * (normals + 1.0)
    
    # Apply hit mask
    # Where hit is false, keep black (0,0,0)
    # Note: hit_mask might be [N] or [N, 1] depending on previous fixes
    if hits.dim() == 1:
        hits = hits.unsqueeze(-1)
        
    image = torch.where(hits, rgb_normals, image)
    
    # Reshape to H, W, C
    image = image.reshape(height, width, 3)
    
    # 5. Plot
    print("Saving Image...")
    plt.figure(figsize=(8, 8))
    plt.imshow(image.numpy())
    plt.title("Sensor View: Analytic Sphere (Normal Map)")
    plt.axis('off')
    
    output_path = "sensor_sphere_normal.png"
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    render_sensor()
