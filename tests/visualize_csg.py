"""
Visualize CSG Subtraction
=========================

Visualizes Sphere A - Sphere B.
Sphere A: (0,0,0), R=1
Sphere B: (0,1,0), R=1

Expected result: A sphere with a spherical bite taken out of the top.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path

# Add path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D
from src.primitives.csg import CSGSphereSubtraction
from src.oracles.analytic import AnalyticSnellOracle3D
from src.manifold_engine.core.data_structures import WavePacket3D

def visualize_csg():
    device = torch.device("cpu")
    
    # 1. Setup Primitives
    sphere_a = AnalyticSphere3D(center=[0.0, 0.0, 0.0], radius=1.0, ior=1.5, device=device)
    sphere_b = AnalyticSphere3D(center=[0.0, 1.0, 0.0], radius=1.0, ior=1.5, device=device)
    
    csg = CSGSphereSubtraction(sphere_a, sphere_b, device=device)
    oracle = AnalyticSnellOracle3D(csg, device=device)
    
    print("CSG Primitive Initialized: Sphere(0,0,0) - Sphere(0,1,0)")
    
    # 2. Generate Rays (Slice at Z=0)
    # Grid of rays firing from -Y to +Y (looking up) and +Y to -Y (looking down)
    # Actually, let's fire rays from a circle around the object to see the surface.
    # Or just a dense grid of parallel rays from -Z to +Z to get a depth map?
    # Let's do a 2D slice visualization: Rays starting at (x, y, -2) firing (0, 0, 1).
    
    res = 100
    x = torch.linspace(-1.5, 1.5, res)
    y = torch.linspace(-1.5, 1.5, res)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
    
    origins = torch.stack([
        grid_x.flatten(),
        grid_y.flatten(),
        torch.full_like(grid_x.flatten(), -5.0) # Start at Z=-5
    ], dim=1).to(device)
    
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand_as(origins)
    
    query = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(len(origins), 1),
        wavelengths=torch.ones(len(origins), 1),
        optical_depth=torch.zeros(len(origins), 1),
        phase=torch.zeros(len(origins), 1),
        amplitude=torch.ones(len(origins), 1),
        coherence_mask=torch.ones(len(origins), 1),
        lumen_accum=torch.ones(len(origins), 1),
        lumen_threshold=0.01,
        device=device
    )
    
    # 3. Query
    print("Querying Oracle...")
    routing = oracle.query_flow(query)
    
    hits = routing.hit_mask.cpu().numpy()
    depth = routing.geometric_depth.cpu().numpy().flatten()
    normals = routing.surface_normal.cpu().numpy()
    
    print(f"Hit Count: {hits.sum()}/{len(hits)}")
    
    # 4. Visualize
    # Filter hits
    hit_x = origins[hits, 0].cpu().numpy()
    hit_y = origins[hits, 1].cpu().numpy()
    hit_n = normals[hits]
    
    # Color by normal (map [-1, 1] to [0, 1])
    colors = (hit_n * 0.5 + 0.5)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(hit_x, hit_y, c=colors, s=10)
    plt.title("CSG Subtraction: Sphere A - Sphere B (Z-Projection)")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis('equal')
    plt.grid(True)
    
    # Draw circles for reference
    circle_a = plt.Circle((0, 0), 1.0, color='r', fill=False, linestyle='--', label='Sphere A')
    circle_b = plt.Circle((0, 1), 1.0, color='b', fill=False, linestyle='--', label='Sphere B')
    plt.gca().add_patch(circle_a)
    plt.gca().add_patch(circle_b)
    plt.legend()
    
    output_path = "csg_subtraction_test.png"
    plt.savefig(output_path)
    print(f"Visualization saved to {output_path}")
    
    # 5. Verify Logic (Spot Checks)
    # Point (0, -0.5, 0) should be hit (Inside A, Outside B)
    # Point (0, 0.8, 0) should NOT be hit (Inside A, Inside B -> Removed)
    
    # Let's do specific ray tests
    print("\nSpot Checks:")
    
    test_origins = torch.tensor([
        [0.0, -0.5, -5.0], # Bottom (Should hit A)
        [0.0, 0.8, -5.0],  # Top (Should miss, hole)
        [0.0, 0.5, -5.0]   # Boundary (Should hit?)
    ], device=device)
    
    test_dirs = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand_as(test_origins)
    
    test_query = WavePacket3D(
        origins=test_origins,
        directions=test_dirs,
        spread_omega=torch.zeros(3, 1),
        wavelengths=torch.ones(3, 1),
        optical_depth=torch.zeros(3, 1),
        phase=torch.zeros(3, 1),
        amplitude=torch.ones(3, 1),
        coherence_mask=torch.ones(3, 1),
        lumen_accum=torch.ones(3, 1),
        lumen_threshold=0.01,
        device=device
    )
    
    res = oracle.query_flow(test_query)
    
    print(f"  (0, -0.5): Hit={res.hit_mask[0].item()} (Expected True)")
    print(f"  (0,  0.8): Hit={res.hit_mask[1].item()} (Expected False)")
    print(f"  (0,  0.5): Hit={res.hit_mask[2].item()} (Boundary)")

if __name__ == "__main__":
    visualize_csg()
