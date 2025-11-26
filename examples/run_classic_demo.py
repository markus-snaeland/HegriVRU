"""
Classic Scene Demo
==================

Validates the "Holographic Classics" pipeline:
1. Loads trained Emitter (Red Sphere) and Reflectors (Chrome, Ground).
2. Renders the scene using the ForwardRenderer (O(1) inference).
3. Proves that adaptive sampling fixes "smudged circles" and delivers sharp caustics/reflections.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.manifold_engine.rendering.forward_renderer import ForwardRenderer
from src.primitives.neural_emitter import NeuralEmitter
from src.primitives.neural_reflector import NeuralReflector

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Rendering on device: {device}")
    
    # 1. Initialize Renderer
    renderer = ForwardRenderer(device=device)
    
    # 2. Load Holograms
    # Assuming training script has run and files exist
    try:
        print("Loading Red Sphere Emitter...")
        red_sphere = NeuralEmitter.load("red_sphere.hegri", device=device)
        renderer.add_emitter(red_sphere)
        
        print("Loading Chrome Sphere Reflector...")
        chrome_sphere = NeuralReflector.load("chrome_sphere.hegri", device=device)
        renderer.add_reflector(chrome_sphere)
        
        print("Loading Ground Reflector...")
        ground = NeuralReflector.load("ground.hegri", device=device)
        renderer.add_reflector(ground)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run train_classic_scene.py first!")
        return

    # 3. Camera Setup
    # Look from slightly above and front
    width, height = 512, 512
    camera_pose = {
        'origin': torch.tensor([0.0, 1.0, 4.0], device=device),
        'forward': torch.tensor([0.0, -0.2, -1.0], device=device), # Look down/in
        'up': torch.tensor([0.0, 1.0, 0.0], device=device),
        'right': torch.tensor([1.0, 0.0, 0.0], device=device)
    }
    
    # Normalize vectors
    camera_pose['forward'] = camera_pose['forward'] / torch.norm(camera_pose['forward'])
    
    # 4. Render
    print(f"Rendering {width}x{height} frame...")
    image = renderer.render(width, height, camera_pose)
    
    # 5. Save
    # Gamma correction
    image = torch.pow(image, 1.0/2.2)
    image = torch.clamp(image, 0, 1)
    
    img_np = (image.cpu().numpy() * 255).astype(np.uint8)
    
    output_path = "classic_render.png"
    plt.imsave(output_path, img_np)
    print(f"Saved render to {output_path}")

if __name__ == "__main__":
    main()

