"""
Holographic Renderer Demo
=========================

Validates the production `HolographicRenderer` class by rendering the
Snowman scene using saved/loaded Neural Holograms.

Pipeline:
1. Train Holograms (using TeacherOracle from targeted_rendering_demo)
2. Save to disk (.hegri)
3. Load into HolographicRenderer
4. Render Frame
"""

import torch
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.manifold_engine.rendering.holographic_renderer import HolographicRenderer
from src.manifold_engine.core.data_structures import AABB
from examples.targeted_rendering_demo import TeacherOracle, distill_hologram

def run_renderer_validation():
    print("="*70)
    print("Holographic Renderer Validation Demo")
    print("="*70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    # --- Phase 1: Train & Save Holograms ---
    print("\n[Phase 1] Training Holograms...")
    
    # Lens
    lens_pos = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    lens_bounds = AABB(
        torch.tensor([-0.5, -0.5, 0.9], device=device),
        torch.tensor([0.5, 0.5, 1.1], device=device)
    )
    teacher_lens = TeacherOracle(lens_pos, 0.5, 'coherent')
    lens_hologram = distill_hologram("Lens", teacher_lens, lens_bounds, steps=300, device=device)
    
    # Snowman Body
    body_pos = torch.tensor([[0.0, -0.2, 3.0]], device=device)
    body_bounds = AABB(
        torch.tensor([-0.4, -0.6, 2.6], device=device),
        torch.tensor([0.4, 0.2, 3.4], device=device)
    )
    teacher_body = TeacherOracle(body_pos, 0.4, 'diffuse')
    body_hologram = distill_hologram("SnowBody", teacher_body, body_bounds, steps=300, device=device)
    
    # Save to disk
    print("\n[Phase 2] Saving to Disk...")
    lens_hologram.save("lens.hegri")
    body_hologram.save("body.hegri")
    print("Saved lens.hegri, body.hegri")
    
    # --- Phase 3: Runtime Rendering ---
    print("\n[Phase 3] Initializing HolographicRenderer...")
    
    renderer = HolographicRenderer(device=device)
    
    # Load Scene
    renderer.load_hologram("lens.hegri")
    renderer.load_hologram("body.hegri")
    print(f"Loaded {len(renderer.scene_objects)} objects into renderer.")
    
    # Setup Light (Sun)
    # Direction: Top-Right-Front (same as demo)
    sun_dir = [0.5, 1.0, -0.5]
    renderer.add_light(direction=sun_dir, intensity=1.5)
    print("Added Sun light.")
    
    # Setup Camera
    pose = {
        'origin': torch.tensor([0.0, 0.0, 0.0], device=device),
        'forward': torch.tensor([0.0, 0.0, 1.0], device=device),
        'up': torch.tensor([0.0, 1.0, 0.0], device=device),
        'right': torch.tensor([1.0, 0.0, 0.0], device=device)
    }
    
    # Render
    H, W = 256, 256
    print(f"Rendering {W}x{H} frame...")
    image_tensor = renderer.render(W, H, pose)
    
    # Convert to numpy
    img_np = image_tensor.cpu().numpy()
    
    # --- Visualization ---
    plt.figure(figsize=(8, 8))
    plt.imshow(img_np, origin='lower') # origin lower to match standard coordinate systems usually
    # However, pytorch image buffer is [H, W], so index 0 is top or bottom depending on generating code.
    # Renderer uses grid_y from linspace(-1, 1).
    # If y=-1 is bottom, then origin='lower' is correct.
    
    plt.title("HolographicRenderer Output")
    plt.axis('off')
    plt.savefig('renderer_output.png')
    print(f"\nSaved result to 'renderer_output.png'")
    
    # Cleanup
    # if os.path.exists("lens.hegri"): os.remove("lens.hegri")
    # if os.path.exists("body.hegri"): os.remove("body.hegri")

if __name__ == "__main__":
    run_renderer_validation()

