import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D
from src.manifold_engine.distillery.forward_renderer import HolographicInstance, LightQuanta

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Model
    print("Loading Hopfield Hybrid Model...")
    model = HopfieldRayTransfer3D(hidden_dim=256, num_patterns=1024).to(device)
    
    model_path = "universal_sphere_nrtf_fullwave.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Loaded trained weights.")
    else:
        print("Warning: Trained weights not found, using random initialization.")
        
    model.eval()
    
    # 2. Setup Scene (Dwarf with Lamp)
    potato = HolographicInstance(model, position=(0, 0, 0), radius=1.0, device=device)
    lamp_pos = torch.tensor([-2.0, 0.0, 2.0], device=device)
    
    # 3. Generate Rays (Probe the Wormhole)
    num_rays = 1000
    
    # Target points on sphere surface (Input side)
    # We scan across the surface to see how activation changes
    theta = torch.linspace(0, np.pi, 50)
    phi = torch.linspace(0, 2*np.pi, 20)
    grid_theta, grid_phi = torch.meshgrid(theta, phi, indexing='ij')
    
    x = torch.sin(grid_theta) * torch.cos(grid_phi)
    y = torch.sin(grid_theta) * torch.sin(grid_phi)
    z = torch.cos(grid_theta)
    
    target_points = torch.stack([x, y, z], dim=-1).reshape(-1, 3).to(device)
    target_points = target_points * potato.radius + potato.position
    
    # Directions from lamp
    directions = target_points - lamp_pos
    directions = directions / directions.norm(dim=1, keepdim=True)
    
    # Dummy wave properties
    wavelengths = torch.ones(target_points.shape[0], 1, device=device) * 0.550
    polarizations = torch.zeros_like(target_points)
    polarizations[:, 1] = 1.0 # Vertical polarization
    
    # 4. Query Model with Attention
    print("Probing wormhole activations...")
    with torch.no_grad():
        # Transform to local
        local_pos = (target_points - potato.position) / potato.radius
        
        # Forward pass with attention
        *_, attn = model(
            local_pos,
            directions,
            wavelengths,
            polarizations,
            return_attn=True
        )
        
    # attn is [N, NumPatterns]
    # We want to visualize which patterns are active
    
    # 5. Visualization
    print("Generating visualization...")
    attn_cpu = attn.cpu().numpy()
    
    # Plot 1: Average Activation Pattern
    # Which wormholes are most used by this light source?
    mean_activation = attn_cpu.mean(axis=0)
    top_k_indices = np.argsort(mean_activation)[-50:] # Top 50 patterns
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(50), mean_activation[top_k_indices])
    plt.title("Top 50 Active Wormholes (Hopfield Patterns) for Dwarf's Lamp")
    plt.xlabel("Pattern Index (Sorted)")
    plt.ylabel("Mean Attention Weight")
    plt.savefig("wormhole_activation_spectrum.png")
    print("Saved wormhole_activation_spectrum.png")
    
    # Plot 2: Spatial Activation Map
    # Map the entropy of the attention distribution to the sphere surface
    # High entropy = diffuse routing (uncertain/complex)
    # Low entropy = sharp routing (specific wormhole)
    
    entropy = -np.sum(attn_cpu * np.log(attn_cpu + 1e-10), axis=1)
    entropy = entropy.reshape(50, 20) # Reshape back to grid
    
    plt.figure(figsize=(10, 8))
    plt.imshow(entropy, extent=[0, 2*np.pi, 0, np.pi], cmap='inferno', aspect='auto')
    plt.colorbar(label="Routing Entropy (Complexity)")
    plt.title("Wormhole Routing Complexity on Sphere Surface")
    plt.xlabel("Phi (Azimuth)")
    plt.ylabel("Theta (Elevation)")
    plt.savefig("wormhole_entropy_map.png")
    print("Saved wormhole_entropy_map.png")

if __name__ == "__main__":
    main()
