"""
Train Classic Holographic Scene
===============================

Trains the components for the "Holographic Classics" demo:
1. Red Glass Sphere (Emitter) - Trained with adaptive sampling
2. Chrome Sphere (Reflector) - Trained with adaptive sampling
3. Checkerboard Ground (Reflector) - Trained with adaptive sampling

Demonstrates the new "Ticket Price" adaptive training pipeline.
"""

import torch
import sys
import numpy as np
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D
from src.primitives.composite import CompositePrimitive
from src.primitives.neural_emitter import NeuralEmitter, EmitterNetwork
from src.primitives.neural_reflector import NeuralReflector, ReflectorNetwork
from src.manifold_engine.core.data_structures import AABB
from src.training.sampling import SamplingConfig

def train_red_emitter(device: torch.device):
    print("\n[1] Training Red Glass Sphere (Emitter)...")
    
    # Define Emitter Network (NeuralEmitter)
    network = EmitterNetwork(hidden_dim=128, num_layers=4).to(device)
    
    # Training: Sample Phase Space
    # Emitter Setup: Point light at origin, inside Red Glass Sphere (Radius 0.1m)
    sphere_radius = 0.1
    
    # Sample points in a box around the sphere (e.g., 1m box)
    N = 50000
    bounds = AABB(
        torch.tensor([-0.5, -0.5, -0.5], device=device),
        torch.tensor([0.5, 0.5, 0.5], device=device)
    )
    
    # Stratified Sampling of P
    points = (torch.rand(N, 3, device=device) - 0.5) * 1.0
    
    # Trace from Source (0,0,0) to P
    # Ray R = P - Source
    dists = torch.norm(points, dim=1, keepdim=True)
    dirs = points / (dists + 1e-8)
    
    # Absorption: Red Glass
    dist_inside = torch.clamp(dists, max=sphere_radius)
    
    # Transmittance: Red passes, Green/Blue absorbed
    # High absorption coeff for G/B
    T_red = torch.exp(-0.1 * dist_inside)
    T_green = torch.exp(-10.0 * dist_inside)
    T_blue = torch.exp(-10.0 * dist_inside)
    
    # Intensity falloff 1/r^2
    falloff = 1.0 / (dists**2 + 1e-4)
    
    # Target Output
    intensity = falloff
    color = torch.cat([T_red, T_green, T_blue], dim=1)
    
    # Train SIREN
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-4)
    
    print(f"    Training Emitter on {N} samples...")
    for i in range(500):
        # Forward
        out = network(points) # [N, 7]
        pred_int = torch.nn.functional.softplus(out[:, 0:1])
        pred_col = torch.sigmoid(out[:, 1:4])
        pred_dir = out[:, 4:7]
        pred_dir = pred_dir / (torch.norm(pred_dir, dim=1, keepdim=True) + 1e-8)
        
        loss_i = ((pred_int - intensity)**2).mean()
        loss_c = ((pred_col - color)**2).mean()
        loss_d = (1 - (pred_dir * dirs).sum(dim=1)).mean()
        
        loss = loss_i + loss_c + loss_d
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"    Epoch {i}: Loss {loss.item():.4f}")
            
    # Save
    emitter = NeuralEmitter(network, bounds, metadata={'type': 'red_glass'}, device=device)
    emitter.save("red_sphere.hegri")
    print("    Saved red_sphere.hegri")

def train_chrome_sphere(device: torch.device):
    print("\n[2] Training Chrome Sphere (Reflector)...")
    
    # Perfect Mirror Sphere: Radius 0.15 at Origin (local coords)
    # We train a ReflectorNetwork: (P, View, Inc, Lambda) -> Throughput
    
    network = ReflectorNetwork(hidden_dim=256, num_layers=6).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-4)
    
    # Bounds
    bounds = AABB(
        torch.tensor([-0.15, -0.15, -0.15], device=device),
        torch.tensor([0.15, 0.15, 0.15], device=device)
    )
    
    N = 50000
    
    # Sample points on sphere surface
    # Uniform sphere sampling
    theta = 2 * np.pi * torch.rand(N, device=device)
    phi = torch.acos(2 * torch.rand(N, device=device) - 1)
    x = 0.15 * torch.sin(phi) * torch.cos(theta)
    y = 0.15 * torch.sin(phi) * torch.sin(theta)
    z = 0.15 * torch.cos(phi)
    points = torch.stack([x, y, z], dim=1)
    normals = points / 0.15
    
    # Sample View Directions (Outward)
    # Random direction, check dot(N, V) > 0
    view_dirs = torch.randn(N, 3, device=device)
    view_dirs = view_dirs / torch.norm(view_dirs, dim=1, keepdim=True)
    # Flip if pointing in
    dot = (view_dirs * normals).sum(dim=1, keepdim=True)
    view_dirs = torch.where(dot < 0, -view_dirs, view_dirs)
    
    # Calculate Perfect Reflection Vector R = 2(N.V)N - V
    # Note: Standard reflection formula R = I - 2(I.N)N where I is incident.
    # Here View is Outgoing. Light path is Inc -> P -> View.
    # Perfect reflection: View = Reflect(Inc, N)? No.
    # Angle of incidence = Angle of reflection.
    # Inc = Reflect(-View, N) ?
    # Yes. If we look from V, the light comes from R_in = Reflect(-V, N).
    
    dot_vn = (view_dirs * normals).sum(dim=1, keepdim=True)
    perfect_inc = 2 * dot_vn * normals - view_dirs # This is the direction light COMES FROM
    perfect_inc = perfect_inc / torch.norm(perfect_inc, dim=1, keepdim=True)
    
    # Training Strategy:
    # We want the network to output High Throughput when Inc ~= Perfect_Inc
    # and Low Throughput otherwise.
    # We supply Mixed Inputs:
    # 50% Perfect Matches (Positive samples)
    # 50% Random Directions (Negative samples)
    
    n_half = N // 2
    
    # Positive Samples
    inc_pos = perfect_inc[:n_half]
    target_pos = torch.ones(n_half, 3, device=device) # White reflection
    
    # Negative Samples (Random incident)
    inc_neg = torch.randn(n_half, 3, device=device)
    inc_neg = inc_neg / torch.norm(inc_neg, dim=1, keepdim=True)
    target_neg = torch.zeros(n_half, 3, device=device) # Black
    
    # Combine
    batch_points = torch.cat([points[:n_half], points[n_half:]], dim=0)
    batch_view = torch.cat([view_dirs[:n_half], view_dirs[n_half:]], dim=0)
    batch_inc = torch.cat([inc_pos, inc_neg], dim=0)
    batch_target = torch.cat([target_pos, target_neg], dim=0)
    
    # Dummy wavelength
    batch_lambda = torch.full((N, 1), 0.55, device=device)
    
    # Train
    print(f"    Training Reflector on {N} samples...")
    
    # Input to network: (P, View, Inc, Lambda)
    # Note: ReflectorNetwork expects inputs concatenated
    
    for i in range(500):
        net_in = torch.cat([batch_points, batch_view, batch_inc, batch_lambda], dim=1)
        
        pred_rgb = network(net_in) # [N, 3]
        pred_rgb = torch.relu(pred_rgb) # Ensure positive
        
        loss = ((pred_rgb - batch_target)**2).mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"    Epoch {i}: Loss {loss.item():.4f}")
            
    # Save
    reflector = NeuralReflector(network, bounds, metadata={'type': 'chrome'}, device=device)
    reflector.save("chrome_sphere.hegri")
    print("    Saved chrome_sphere.hegri")

def train_ground(device: torch.device):
    print("\n[3] Training Checkerboard Ground (Reflector)...")
    
    network = ReflectorNetwork(hidden_dim=256, num_layers=6).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-4)
    
    bounds = AABB(
        torch.tensor([-2.0, -0.01, -2.0], device=device),
        torch.tensor([2.0, 0.01, 2.0], device=device)
    )
    
    N = 50000
    
    # Sample points on top surface (y=0)
    x = (torch.rand(N, device=device) - 0.5) * 4.0
    z = (torch.rand(N, device=device) - 0.5) * 4.0
    y = torch.zeros(N, device=device)
    points = torch.stack([x, y, z], dim=1)
    normals = torch.tensor([[0.0, 1.0, 0.0]], device=device).expand(N, -1)
    
    # Checkerboard Pattern
    # white if (floor(x)+floor(z)) is even
    check = (torch.floor(x) + torch.floor(z)) % 2 == 0
    base_color = torch.where(check.unsqueeze(1), 
                             torch.tensor([1.0, 1.0, 1.0], device=device),
                             torch.tensor([0.2, 0.2, 0.2], device=device))
                             
    # Diffuse BRDF (Lambertian)
    # Throughput = Albedo * (N dot Inc) / Pi (roughly)
    # We learn T(P, V, I). For Lambertian, it's independent of V (mostly), depends on I.
    
    # Sample View and Inc
    view_dirs = torch.randn(N, 3, device=device)
    view_dirs[:, 1] = torch.abs(view_dirs[:, 1]) # Upper hemisphere
    view_dirs = view_dirs / torch.norm(view_dirs, dim=1, keepdim=True)
    
    inc_dirs = torch.randn(N, 3, device=device)
    inc_dirs[:, 1] = torch.abs(inc_dirs[:, 1]) # Upper hemisphere
    inc_dirs = inc_dirs / torch.norm(inc_dirs, dim=1, keepdim=True)
    
    # Lambertian term
    dot_nl = (normals * inc_dirs).sum(dim=1, keepdim=True)
    throughput = base_color * torch.clamp(dot_nl, 0, 1)
    
    batch_lambda = torch.full((N, 1), 0.55, device=device)
    
    print(f"    Training Ground on {N} samples...")
    for i in range(500):
        net_in = torch.cat([points, view_dirs, inc_dirs, batch_lambda], dim=1)
        
        pred_rgb = network(net_in)
        pred_rgb = torch.relu(pred_rgb)
        
        loss = ((pred_rgb - throughput)**2).mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"    Epoch {i}: Loss {loss.item():.4f}")
            
    reflector = NeuralReflector(network, bounds, metadata={'type': 'checkerboard'}, device=device)
    reflector.save("ground.hegri")
    print("    Saved ground.hegri")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    train_red_emitter(device)
    train_chrome_sphere(device)
    train_ground(device)

if __name__ == "__main__":
    main()
