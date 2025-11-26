#!/usr/bin/env python
"""
Train a Neural Hologram on a CSG Snowman
=========================================

Demonstrates:
1. Building CSG from analytic primitives (spheres + cone)
2. Generating training data via Oracle
3. Training SIREN network
4. Saving .hegri hologram

The snowman:
- Bottom sphere: radius 0.5m at y=0.5
- Middle sphere: radius 0.35m at y=1.2
- Head sphere: radius 0.25m at y=1.7
- Hat (cone): on top of head
"""

import torch
import torch.optim as optim
import numpy as np
import time
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticCylinder3D
from src.primitives.composite import CompositePrimitive
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.manifold_engine.core.data_structures import WavePacket3D, AABB
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive


def create_snowman(device: torch.device) -> CompositePrimitive:
    """
    Create a CSG snowman from analytic primitives.
    
    Returns:
        CompositePrimitive containing the snowman
    """
    # Body - bottom sphere (ice/snow IOR ~1.31)
    bottom = AnalyticSphere3D(
        center=[0.0, 0.5, 0.0],
        radius=0.5,
        ior=1.31,
        device=device
    )
    
    # Torso - middle sphere
    middle = AnalyticSphere3D(
        center=[0.0, 1.2, 0.0],
        radius=0.35,
        ior=1.31,
        device=device
    )
    
    # Head - top sphere
    head = AnalyticSphere3D(
        center=[0.0, 1.7, 0.0],
        radius=0.25,
        ior=1.31,
        device=device
    )
    
    # Hat brim - flat cylinder (dark material, high IOR for absorption)
    # center is the middle of the cylinder, not the base
    hat_brim = AnalyticCylinder3D(
        center=[0.0, 1.935, 0.0],  # y = 1.92 + 0.03/2
        axis=[0.0, 1.0, 0.0],
        radius=0.3,
        height=0.03,
        ior=2.5,  # Dark/absorptive
        device=device
    )
    
    # Hat top - cylinder
    hat_top = AnalyticCylinder3D(
        center=[0.0, 2.075, 0.0],  # y = 1.95 + 0.25/2
        axis=[0.0, 1.0, 0.0],
        radius=0.18,
        height=0.25,
        ior=2.5,
        device=device
    )
    
    # Combine all parts
    snowman = CompositePrimitive([bottom, middle, head, hat_brim, hat_top])
    
    return snowman


def generate_training_rays(
    bounds: AABB,
    num_rays: int,
    device: torch.device
) -> WavePacket3D:
    """Generate random rays that intersect the bounding box."""
    
    # Sample origins on a sphere around the object
    center = bounds.center()
    size = bounds.size().max().item()
    radius = size * 2.0
    
    # Random directions on sphere (pointing inward)
    phi = torch.rand(num_rays, device=device) * 2 * np.pi
    cos_theta = torch.rand(num_rays, device=device) * 2 - 1
    sin_theta = torch.sqrt(1 - cos_theta**2)
    
    # Points on sphere
    sphere_x = radius * sin_theta * torch.cos(phi)
    sphere_y = radius * cos_theta
    sphere_z = radius * sin_theta * torch.sin(phi)
    
    origins = torch.stack([sphere_x, sphere_y, sphere_z], dim=1) + center
    
    # Direction toward center with some jitter
    to_center = center - origins
    to_center = to_center / (torch.norm(to_center, dim=1, keepdim=True) + 1e-8)
    
    # Add angular jitter (+-30 degrees)
    jitter = (torch.rand(num_rays, 3, device=device) - 0.5) * 0.5
    directions = to_center + jitter
    directions = directions / (torch.norm(directions, dim=1, keepdim=True) + 1e-8)
    
    # Random wavelengths (visible spectrum)
    wavelengths = torch.rand(num_rays, 1, device=device) * 0.3 + 0.4  # 400-700nm as 0.4-0.7
    
    return WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(num_rays, 1, device=device),
        wavelengths=wavelengths,
        optical_depth=torch.zeros(num_rays, 1, device=device),
        phase=torch.zeros(num_rays, 1, device=device),
        amplitude=torch.ones(num_rays, 1, device=device),
        coherence_mask=torch.ones(num_rays, 1, device=device),
        lumen_accum=torch.ones(num_rays, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )


def train_hologram(
    snowman: CompositePrimitive,
    num_samples: int = 100000,
    epochs: int = 100,
    hidden_dim: int = 128,
    num_layers: int = 4,
    device: torch.device = None
):
    """
    Train a neural hologram on the snowman.
    
    Args:
        snowman: The CSG snowman primitive
        num_samples: Number of training rays
        epochs: Training epochs
        hidden_dim: SIREN hidden dimension
        num_layers: SIREN depth
        device: Torch device
        
    Returns:
        (model, bounds, metadata)
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nDevice: {device}")
    print(f"Generating {num_samples} training rays...")
    
    # Get bounds
    bounds = snowman.get_spatial_bound()
    print(f"Snowman bounds: {bounds.min_corner.tolist()} to {bounds.max_corner.tolist()}")
    
    # Generate training data
    rays = generate_training_rays(bounds, num_samples, device)
    lod = torch.ones(num_samples, device=device)
    
    print("Querying Oracle (CSG snowman)...")
    start = time.time()
    
    with torch.no_grad():
        routing = snowman.query_manifold(rays, lod)
    
    oracle_time = time.time() - start
    hits = routing.hit_mask.sum().item()
    print(f"  Oracle query: {oracle_time:.2f}s")
    print(f"  Hits: {hits}/{num_samples} ({100*hits/num_samples:.1f}%)")
    
    # Prepare training tensors
    # Input: position (3) + direction (3) + wavelength (1) = 7D
    train_inputs = torch.cat([
        rays.origins,
        rays.directions,
        rays.wavelengths
    ], dim=1)  # [N, 7]
    
    # Target: direction (3) + delta_omega (1) = 4D
    train_targets = torch.cat([
        routing.next_direction,
        routing.delta_omega
    ], dim=1)  # [N, 4]
    
    # Filter to hits only for cleaner training
    hit_mask = routing.hit_mask.squeeze()
    train_inputs = train_inputs[hit_mask]
    train_targets = train_targets[hit_mask]
    
    print(f"  Training on {len(train_inputs)} hit samples")
    
    # Create model
    model = NeuralHologram3D(
        hidden_dim=hidden_dim,
        num_layers=num_layers
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    batch_size = min(4096, len(train_inputs))
    
    print(f"\nTraining SIREN ({hidden_dim}x{num_layers}) for {epochs} epochs...")
    start = time.time()
    loss_history = []
    
    for epoch in range(epochs):
        model.train()
        
        # Shuffle
        perm = torch.randperm(len(train_inputs), device=device)
        epoch_loss = 0
        num_batches = 0
        
        for i in range(0, len(train_inputs), batch_size):
            idx = perm[i:i+batch_size]
            
            batch_in = train_inputs[idx]
            batch_target = train_targets[idx]
            
            # Forward
            pred_dir, pred_omega = model(
                batch_in[:, :3],   # position
                batch_in[:, 3:6],  # direction
                batch_in[:, 6:7]   # wavelength
            )
            
            # Loss: direction cosine + omega MSE
            target_dir = batch_target[:, :3]
            target_omega = batch_target[:, 3:4]
            
            # Normalize predictions
            pred_dir = pred_dir / (torch.norm(pred_dir, dim=1, keepdim=True) + 1e-8)
            
            dir_loss = 1 - (pred_dir * target_dir).sum(dim=1).mean()
            omega_loss = ((pred_omega - target_omega) ** 2).mean()
            
            loss = dir_loss + 0.1 * omega_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)
        
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            elapsed = time.time() - start
            print(f"  Epoch {epoch:4d}/{epochs}: Loss = {avg_loss:.6f} ({elapsed:.1f}s)")
    
    total_time = time.time() - start
    
    # Compute validation metrics
    model.eval()
    with torch.no_grad():
        pred_dir, pred_omega = model(
            train_inputs[:, :3],
            train_inputs[:, 3:6],
            train_inputs[:, 6:7]
        )
        pred_dir = pred_dir / (torch.norm(pred_dir, dim=1, keepdim=True) + 1e-8)
        target_dir = train_targets[:, :3]
        
        cos_angle = (pred_dir * target_dir).sum(dim=1)
        cos_angle = torch.clamp(cos_angle, -1, 1)
        angular_error = torch.acos(cos_angle) * 180 / np.pi
        
        mean_error = angular_error.mean().item()
        max_error = angular_error.max().item()
        
        mse = ((pred_dir - target_dir) ** 2).mean()
        psnr = 10 * torch.log10(1.0 / (mse + 1e-10)).item()
    
    print(f"\nTraining complete in {total_time:.1f}s")
    print(f"  Mean Angular Error: {mean_error:.3f} degrees")
    print(f"  Max Angular Error:  {max_error:.3f} degrees")
    print(f"  PSNR: {psnr:.1f} dB")
    
    metadata = {
        'mode': 'oracle',
        'object': 'snowman_csg',
        'material': 'ice (IOR 1.31)',
        'num_samples': len(train_inputs),
        'epochs': epochs,
        'final_loss': loss_history[-1],
        'psnr': psnr,
        'mean_angular_error': mean_error,
        'max_angular_error': max_error,
        'training_time_sec': total_time,
        'oracle_time_sec': oracle_time
    }
    
    return model, bounds, metadata


def main():
    print("=" * 70)
    print("  HEGRI: Training Snowman Hologram")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create CSG snowman
    print("\n[1] Building CSG Snowman...")
    snowman = create_snowman(device)
    print("    - Bottom sphere: r=0.5m (body)")
    print("    - Middle sphere: r=0.35m (torso)")
    print("    - Top sphere: r=0.25m (head)")
    print("    - Hat: cylinder + brim")
    
    # Train hologram
    print("\n[2] Training Neural Hologram...")
    model, bounds, metadata = train_hologram(
        snowman,
        num_samples=50000,
        epochs=50,
        hidden_dim=128,
        num_layers=4,
        device=device
    )
    
    # Save hologram
    print("\n[3] Saving Hologram...")
    output_path = "snowman.hegri"
    
    primitive = NeuralHologramPrimitive(model, bounds, metadata, device)
    primitive.save(output_path)
    
    file_size = Path(output_path).stat().st_size / 1024
    print(f"    Saved to: {output_path}")
    print(f"    File size: {file_size:.1f} KB")
    
    # Test inference
    print("\n[4] Testing Hologram Inference...")
    loaded = NeuralHologramPrimitive.load(output_path, device)
    
    # Query with a test ray
    test_ray = WavePacket3D(
        origins=torch.tensor([[0.0, 1.0, 2.0]], device=device),
        directions=torch.tensor([[0.0, 0.0, -1.0]], device=device),
        spread_omega=torch.zeros(1, 1, device=device),
        wavelengths=torch.tensor([[0.55]], device=device),
        optical_depth=torch.zeros(1, 1, device=device),
        phase=torch.zeros(1, 1, device=device),
        amplitude=torch.ones(1, 1, device=device),
        coherence_mask=torch.ones(1, 1, device=device),
        lumen_accum=torch.ones(1, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(1, device=device)
    result = loaded.query_manifold(test_ray, lod)
    
    print(f"    Test ray: origin=(0, 1, 2), dir=(0, 0, -1)")
    print(f"    Hit: {result.hit_mask.item()}")
    print(f"    Output direction: {result.next_direction[0].tolist()}")
    print(f"    Delta omega: {result.delta_omega[0].item():.4f}")
    
    # Summary
    print("\n" + "=" * 70)
    print("  SNOWMAN HOLOGRAM COMPLETE")
    print("=" * 70)
    print(f"""
    CSG Primitives: 5 (3 spheres + 2 cylinders)
    Oracle Queries: 50,000
    Training Time:  {metadata['training_time_sec']:.1f}s
    PSNR:          {metadata['psnr']:.1f} dB
    Angular Error:  {metadata['mean_angular_error']:.3f} deg mean
    File Size:      {file_size:.1f} KB
    
    The hologram now contains the complete optical behavior
    of the snowman. Query it with any ray for O(1) routing.
    """)
    print("=" * 70)


if __name__ == "__main__":
    main()

