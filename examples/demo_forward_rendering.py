import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D
from src.manifold_engine.distillery.forward_renderer import (
    ForwardRenderer, HolographicInstance, LightQuanta
)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Model (The "Potato" Logic)
    print("Loading Hopfield Hybrid Model...")
    model = HopfieldRayTransfer3D(hidden_dim=256, num_patterns=1024).to(device)
    
    model_path = "universal_sphere_nrtf_fullwave.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Loaded trained weights.")
    else:
        print("Warning: Trained weights not found, using random initialization.")
        
    model.eval()
    
    # 2. Create Scene Objects
    # The "Potato" is at origin
    potato = HolographicInstance(model, position=(0, 0, 0), radius=1.0, device=device)
    
    # The "Dwarf with a Lamp"
    # Positioned at (-2, 0, 2), shining towards the potato
    lamp_pos = torch.tensor([-2.0, 0.0, 2.0], device=device)
    
    # 3. Emit Light (The "Paint" Phase)
    print("Painting the hologram with light...")
    num_rays = 100000
    
    # Generate rays from lamp towards the sphere
    # We target the sphere to ensure we hit it (simulating efficient sampling)
    # Random points on sphere surface
    target_points = torch.randn(num_rays, 3, device=device)
    target_points = target_points / target_points.norm(dim=1, keepdim=True) * potato.radius
    target_points = target_points + potato.position
    
    # Ray directions from lamp to target
    directions = target_points - lamp_pos
    directions = directions / directions.norm(dim=1, keepdim=True)
    
    # Ray positions (start at lamp, but for the hologram input we need the intersection point)
    # In this simplified model, we assume the rays arrive at the surface 'target_points'
    # with direction 'directions'.
    
    # Wavelengths (White light: mix of R, G, B)
    wavelengths = torch.rand(num_rays, 1, device=device) * 0.3 + 0.4 # 400-700nm
    
    # Polarizations (Random)
    polarizations = torch.randn(num_rays, 3, device=device)
    polarizations = polarizations / polarizations.norm(dim=1, keepdim=True)
    
    # Intensities
    intensities = torch.ones(num_rays, 1, device=device)
    
    quanta = LightQuanta(
        positions=target_points, # The light hits the surface here
        directions=directions,   # Coming from this direction
        wavelengths=wavelengths,
        polarizations=polarizations,
        intensities=intensities
    )
    
    # Store in Memory
    potato.memory.accumulate(quanta)
    print(f"Accumulated {potato.memory.total_quanta} light quanta.")
    
    # 4. Render (The "Glow" Phase)
    print("Processing hologram and rendering...")
    renderer = ForwardRenderer(width=800, height=800, device=device)
    
    # Camera looking at the potato
    camera_pos = torch.tensor([0.0, 0.0, -3.0], device=device)
    camera_lookat = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    # Process
    exit_quanta = renderer.process_hologram(potato)
    
    if exit_quanta:
        print(f"Generated {len(exit_quanta)} exit rays.")
        renderer.splat_to_camera(exit_quanta, camera_pos, camera_lookat)
        
        # Save
        output_file = "forward_render_demo.png"
        renderer.save_image(output_file)
        print(f"Saved render to {output_file}")
    else:
        print("No light exited the hologram.")

if __name__ == "__main__":
    main()
