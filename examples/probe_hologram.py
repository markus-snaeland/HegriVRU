
import torch
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive
from src.manifold_engine.core.data_structures import WavePacket3D

def probe_hologram(filename):
    print(f"--- Probing Hologram: {filename} ---")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    if not os.path.exists(filename):
        print(f"Error: File {filename} not found.")
        return

    # 1. Load Hologram
    try:
        hologram = NeuralHologramPrimitive.load(filename, device=device)
        print("Hologram loaded successfully.")
    except Exception as e:
        print(f"Failed to load hologram: {e}")
        return

    # 2. Inspect Metadata
    print(f"Bounds Min: {hologram.bounds.min_corner.cpu().numpy()}")
    print(f"Bounds Max: {hologram.bounds.max_corner.cpu().numpy()}")
    
    # 3. Generate Rays
    # Create a grid of rays covering the AABB face
    min_c = hologram.bounds.min_corner
    max_c = hologram.bounds.max_corner
    center = (min_c + max_c) / 2
    size = max_c - min_c
    
    # Use a slightly larger area to test hits and misses
    w = size[0] * 1.2
    h = size[1] * 1.2
    
    N = 1000
    # Random points on XY plane at min Z
    x = (torch.rand(N, device=device) - 0.5) * w + center[0]
    y = (torch.rand(N, device=device) - 0.5) * h + center[1]
    z = torch.full((N,), min_c[2] - 0.01, device=device) # Start slightly outside
    
    origins = torch.stack([x, y, z], dim=1)
    
    # Directions: Straight +Z
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(N, -1)
    
    # Wavelengths: 550nm
    wavelengths = torch.full((N, 1), 0.55, device=device)
    
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(N, 1, device=device),
        wavelengths=wavelengths,
        optical_depth=torch.zeros(N, 1, device=device),
        phase=torch.zeros(N, 1, device=device),
        amplitude=torch.ones(N, 1, device=device),
        coherence_mask=torch.ones(N, 1, device=device),
        lumen_accum=torch.zeros(N, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    print(f"\nProbing with {N} rays...")
    
    # 4. Query Manifold
    lod_budget = torch.ones(N, device=device)
    with torch.no_grad():
        routing = hologram.query_manifold(packet, lod_budget)
        
    # 5. Analyze Results
    hit_mask = routing.hit_mask
    print(f"Hit Mask Shape: {hit_mask.shape}")
    
    # Check for the shape bug (should be [N] or [N,1] but consistent)
    # The OracleScheduler expects [N] usually for boolean indexing, or [N,1] for multiplication.
    # Let's see what we got.
    
    num_hits = hit_mask.sum().item()
    print(f"Rays Hit: {num_hits} / {N} ({num_hits/N*100:.1f}%)")
    
    if num_hits > 0:
        # Filter to hits
        if hit_mask.dim() > 1 and hit_mask.shape[1] > 1:
             # If it's [N, N] or something weird, we have a problem
             print("WARNING: Hit mask has unexpected dimensions!")
             
        # Flatten mask for indexing if needed
        mask_flat = hit_mask.squeeze() > 0
        
        d_in = packet.directions[mask_flat]
        d_out = routing.next_direction[mask_flat]
        delta_omega = routing.delta_omega[mask_flat]
        
        # Compute deviation
        dot = torch.sum(d_in * d_out, dim=1)
        # Clamp for safety
        dot = torch.clamp(dot, -1.0, 1.0)
        angle = torch.acos(dot) * (180.0 / np.pi)
        
        print(f"\n--- Hit Statistics ---")
        print(f"Deflection Angle (deg): Mean={angle.mean().item():.4f}, Max={angle.max().item():.4f}")
        print(f"Delta Omega: Mean={delta_omega.mean().item():.4f}, Min={delta_omega.min().item():.4f}, Max={delta_omega.max().item():.4f}")
        
        print(f"\nSample Output (First 5 hits):")
        for i in range(min(5, len(d_out))):
            print(f"  In: {d_in[i].cpu().numpy()} -> Out: {d_out[i].cpu().numpy()} | dOmega: {delta_omega[i].item():.4f}")
            
    else:
        print("No rays hit the hologram AABB.")

if __name__ == "__main__":
    probe_hologram("body.hegri")
