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
import math
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticCylinder3D
from src.primitives.composite import CompositePrimitive
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.manifold_engine.core.data_structures import WavePacket3D, AABB
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive
from src.manifold_engine.rendering.renderer import Camera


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


def render_hologram(
    hologram: NeuralHologramPrimitive,
    output_path: str = "snowman_render.png",
    width: int = 256,
    height: int = 256,
    device: torch.device = None
) -> dict:
    """
    Render the hologram to an image.
    
    Creates a composite visualization with:
    - Hit mask (top-left)
    - Depth map (top-right)
    - Normal map (bottom-left)
    - Direction map (bottom-right)
    
    Args:
        hologram: Trained NeuralHologramPrimitive
        output_path: Output PNG path
        width: Image width
        height: Image height
        device: Torch device
        
    Returns:
        dict with render metrics
    """
    device = device or torch.device('cpu')
    
    print(f"\nRendering {width}x{height} image...")
    start_time = time.time()
    
    # Get hologram bounds for camera positioning
    bounds = hologram.get_spatial_bound()
    center = bounds.center()
    size = bounds.size().max().item()
    
    # Create camera looking at snowman
    camera = Camera(
        position=torch.tensor([0.0, 1.2, 4.0], device=device),  # Front view
        look_at=torch.tensor([0.0, 1.0, 0.0], device=device),   # Look at middle
        up=torch.tensor([0.0, 1.0, 0.0], device=device),
        fov=45.0,
        aspect_ratio=width / height
    )
    
    # Generate ray directions for each pixel
    ray_dirs = camera.get_ray_directions(width, height)  # [H, W, 3]
    
    # Flatten for batch processing
    H, W = ray_dirs.shape[:2]
    ray_dirs_flat = ray_dirs.reshape(-1, 3)  # [H*W, 3]
    num_rays = ray_dirs_flat.shape[0]
    
    # Create ray origins (all from camera position)
    ray_origins = camera.position.unsqueeze(0).expand(num_rays, 3)
    
    # Create WavePacket3D for querying
    wavelength = 0.55  # Green light
    rays = WavePacket3D(
        origins=ray_origins,
        directions=ray_dirs_flat,
        spread_omega=torch.zeros(num_rays, 1, device=device),
        wavelengths=torch.full((num_rays, 1), wavelength, device=device),
        optical_depth=torch.zeros(num_rays, 1, device=device),
        phase=torch.zeros(num_rays, 1, device=device),
        amplitude=torch.ones(num_rays, 1, device=device),
        coherence_mask=torch.ones(num_rays, 1, device=device),
        lumen_accum=torch.ones(num_rays, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    # Query hologram
    lod = torch.ones(num_rays, device=device)
    
    query_start = time.time()
    with torch.no_grad():
        routing = hologram.query_manifold(rays, lod)
    query_time = time.time() - query_start
    
    # Extract results
    hit_mask = routing.hit_mask.squeeze().reshape(H, W)
    depth = routing.geometric_depth.squeeze().reshape(H, W)
    normals = routing.surface_normal.reshape(H, W, 3)
    directions = routing.next_direction.reshape(H, W, 3)
    
    # === Create Visualizations ===
    
    # 1. Hit mask (white = hit, black = miss)
    hit_img = hit_mask.float()
    
    # 2. Depth map (normalize to 0-1, invert so closer is brighter)
    depth_valid = torch.where(hit_mask, depth, torch.zeros_like(depth))
    depth_max = depth_valid.max()
    if depth_max > 0:
        depth_img = 1.0 - (depth_valid / depth_max)
    else:
        depth_img = torch.zeros_like(depth)
    depth_img = torch.where(hit_mask, depth_img, torch.zeros_like(depth_img))
    
    # 3. Normal map (map [-1,1] to [0,1] for RGB)
    normal_img = (normals + 1) / 2
    normal_img = torch.where(hit_mask.unsqueeze(-1), normal_img, torch.zeros_like(normal_img))
    
    # 4. Direction map (output direction as color)
    dir_img = (directions + 1) / 2
    dir_img = torch.where(hit_mask.unsqueeze(-1), dir_img, torch.zeros_like(dir_img))
    
    # === Compose into 2x2 grid ===
    # Top row: hit mask (grayscale) | depth (grayscale)
    # Bottom row: normals (RGB) | directions (RGB)
    
    # Convert grayscale to RGB
    hit_rgb = hit_img.unsqueeze(-1).expand(-1, -1, 3)
    depth_rgb = depth_img.unsqueeze(-1).expand(-1, -1, 3)
    
    # Stack into grid
    top_row = torch.cat([hit_rgb, depth_rgb], dim=1)      # [H, 2W, 3]
    bottom_row = torch.cat([normal_img, dir_img], dim=1)  # [H, 2W, 3]
    full_image = torch.cat([top_row, bottom_row], dim=0)  # [2H, 2W, 3]
    
    # Convert to numpy uint8
    img_np = (full_image.cpu().numpy() * 255).astype(np.uint8)
    
    # Save using PIL or cv2 (try PIL first)
    try:
        from PIL import Image
        img = Image.fromarray(img_np)
        img.save(output_path)
    except ImportError:
        # Fallback to matplotlib
        import matplotlib.pyplot as plt
        plt.imsave(output_path, img_np)
    
    total_time = time.time() - start_time
    
    # Compute stats
    hit_count = hit_mask.sum().item()
    hit_percent = 100 * hit_count / num_rays
    rays_per_sec = num_rays / query_time
    
    print(f"  Render complete in {total_time:.2f}s")
    print(f"  Query time: {query_time:.3f}s ({rays_per_sec:.0f} rays/sec)")
    print(f"  Hits: {hit_count}/{num_rays} ({hit_percent:.1f}%)")
    print(f"  Saved to: {output_path}")
    
    return {
        'total_time': total_time,
        'query_time': query_time,
        'rays_per_sec': rays_per_sec,
        'hit_percent': hit_percent,
        'resolution': (width * 2, height * 2)  # 2x2 grid
    }


def train_with_snapshots(
    snowman: CompositePrimitive,
    total_epochs: int = 1000,
    snapshot_interval: int = 100,
    num_samples: int = 100000,
    hidden_dim: int = 128,
    num_layers: int = 4,
    device: torch.device = None
):
    """
    Train hologram with periodic snapshots for progress report.
    
    Args:
        snowman: CSG snowman primitive
        total_epochs: Total training epochs
        snapshot_interval: Save snapshot every N epochs
        num_samples: Number of training samples
        hidden_dim: SIREN hidden dimension
        num_layers: SIREN depth
        device: Torch device
        
    Returns:
        List of snapshot dictionaries with metrics
    """
    device = device or torch.device('cpu')
    
    print(f"\nDevice: {device}")
    print(f"Training for {total_epochs} epochs with snapshots every {snapshot_interval}")
    
    # Get bounds and generate training data
    bounds = snowman.get_spatial_bound()
    print(f"Snowman bounds: {bounds.min_corner.tolist()} to {bounds.max_corner.tolist()}")
    
    print(f"\nGenerating {num_samples} training rays...")
    rays = generate_training_rays(bounds, num_samples, device)
    lod = torch.ones(num_samples, device=device)
    
    print("Querying Oracle...")
    oracle_start = time.time()
    with torch.no_grad():
        routing = snowman.query_manifold(rays, lod)
    oracle_time = time.time() - oracle_start
    
    hits = routing.hit_mask.sum().item()
    print(f"  Oracle query: {oracle_time:.2f}s")
    print(f"  Hits: {hits}/{num_samples} ({100*hits/num_samples:.1f}%)")
    
    # Prepare training tensors
    train_inputs = torch.cat([
        rays.origins,
        rays.directions,
        rays.wavelengths
    ], dim=1)
    
    train_targets = torch.cat([
        routing.next_direction,
        routing.delta_omega
    ], dim=1)
    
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
    
    # Snapshot storage
    snapshots = []
    
    print(f"\n{'='*70}")
    print(f"  TRAINING WITH SNAPSHOTS")
    print(f"{'='*70}")
    
    total_start = time.time()
    
    for epoch in range(total_epochs):
        model.train()
        
        # Training step
        perm = torch.randperm(len(train_inputs), device=device)
        epoch_loss = 0
        num_batches = 0
        
        for i in range(0, len(train_inputs), batch_size):
            idx = perm[i:i+batch_size]
            
            batch_in = train_inputs[idx]
            batch_target = train_targets[idx]
            
            pred_dir, pred_omega = model(
                batch_in[:, :3],
                batch_in[:, 3:6],
                batch_in[:, 6:7]
            )
            
            target_dir = batch_target[:, :3]
            target_omega = batch_target[:, 3:4]
            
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
        
        # Take snapshot at intervals
        if (epoch + 1) % snapshot_interval == 0 or epoch == 0:
            model.eval()
            
            with torch.no_grad():
                # Compute validation metrics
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
            
            # Create primitive for rendering
            metadata = {
                'epochs': epoch + 1,
                'psnr': psnr,
                'mean_angular_error': mean_error,
                'max_angular_error': max_error,
                'loss': avg_loss
            }
            
            primitive = NeuralHologramPrimitive(model, bounds, metadata, device)
            
            # Save hologram
            hologram_path = f"snapshots/snowman_epoch_{epoch+1:04d}.hegri"
            Path("snapshots").mkdir(exist_ok=True)
            primitive.save(hologram_path)
            
            # Render
            render_path = f"snapshots/render_epoch_{epoch+1:04d}.png"
            render_metrics = render_hologram(
                primitive,
                output_path=render_path,
                width=256,
                height=256,
                device=device
            )
            
            elapsed = time.time() - total_start
            
            snapshot = {
                'epoch': epoch + 1,
                'loss': avg_loss,
                'psnr': psnr,
                'mean_angular_error': mean_error,
                'max_angular_error': max_error,
                'query_time': render_metrics['query_time'],
                'rays_per_sec': render_metrics['rays_per_sec'],
                'elapsed_time': elapsed,
                'hologram_path': hologram_path,
                'render_path': render_path
            }
            
            snapshots.append(snapshot)
            
            print(f"\n  [Epoch {epoch+1:4d}] Snapshot saved")
            print(f"    Loss: {avg_loss:.6f}")
            print(f"    PSNR: {psnr:.1f} dB")
            print(f"    Angular Error: {mean_error:.3f} deg (mean)")
            print(f"    Query Time: {render_metrics['query_time']*1000:.1f}ms")
            print(f"    Rays/sec: {render_metrics['rays_per_sec']:,.0f}")
            print(f"    Elapsed: {elapsed:.1f}s")
        
        elif epoch % 50 == 0:
            # Brief progress update
            elapsed = time.time() - total_start
            print(f"  Epoch {epoch+1:4d}: Loss = {avg_loss:.6f} ({elapsed:.1f}s)")
    
    return snapshots, model, bounds


def main():
    print("=" * 70)
    print("  HEGRI: Snowman Training with Snapshots (CPU)")
    print("=" * 70)
    
    # Force CPU for baseline test
    device = torch.device('cpu')
    print(f"\nDevice: {device}")
    
    total_start = time.time()
    
    # Create CSG snowman
    print("\n[1] Building CSG Snowman...")
    snowman = create_snowman(device)
    print("    - Bottom sphere: r=0.5m (body)")
    print("    - Middle sphere: r=0.35m (torso)")
    print("    - Top sphere: r=0.25m (head)")
    print("    - Hat: cylinder + brim")
    
    # Train with snapshots
    print("\n[2] Training with Snapshots...")
    snapshots, model, bounds = train_with_snapshots(
        snowman,
        total_epochs=1000,
        snapshot_interval=100,
        num_samples=100000,
        hidden_dim=128,
        num_layers=4,
        device=device
    )
    
    # Save final model
    print("\n[3] Saving Final Model...")
    final_path = "snowman_final.hegri"
    final_metadata = {
        'epochs': 1000,
        'psnr': snapshots[-1]['psnr'],
        'mean_angular_error': snapshots[-1]['mean_angular_error']
    }
    primitive = NeuralHologramPrimitive(model, bounds, final_metadata, device)
    primitive.save(final_path)
    
    file_size = Path(final_path).stat().st_size / 1024
    print(f"    Saved to: {final_path} ({file_size:.1f} KB)")
    
    total_time = time.time() - total_start
    
    # === TRAINING REPORT ===
    print("\n" + "=" * 70)
    print("  TRAINING PROGRESS REPORT")
    print("=" * 70)
    print(f"\n  {'Epoch':>6} | {'Loss':>10} | {'PSNR':>8} | {'Ang.Err':>8} | {'Query':>8} | {'Rays/s':>12}")
    print("  " + "-" * 70)
    
    for s in snapshots:
        print(f"  {s['epoch']:6d} | {s['loss']:10.6f} | {s['psnr']:6.1f}dB | {s['mean_angular_error']:6.3f}deg | {s['query_time']*1000:6.1f}ms | {s['rays_per_sec']:12,.0f}")
    
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    
    first = snapshots[0]
    last = snapshots[-1]
    
    print(f"""
    Training Progress (Epoch 1 -> 1000):
    ------------------------------------
    PSNR:           {first['psnr']:.1f} dB  ->  {last['psnr']:.1f} dB  (+{last['psnr']-first['psnr']:.1f} dB)
    Angular Error:  {first['mean_angular_error']:.3f} deg  ->  {last['mean_angular_error']:.3f} deg
    Loss:           {first['loss']:.6f}  ->  {last['loss']:.6f}
    
    Inference Speed (consistent across training):
    ----------------------------------------------
    Query Time:     ~{np.mean([s['query_time'] for s in snapshots])*1000:.1f}ms (65K rays)
    Rays/Second:    ~{np.mean([s['rays_per_sec'] for s in snapshots]):,.0f}
    
    Total Training Time: {total_time:.1f}s
    
    Output Files:
    -------------
    snapshots/snowman_epoch_XXXX.hegri  (checkpoints)
    snapshots/render_epoch_XXXX.png     (visualizations)
    snowman_final.hegri                 (final model)
    """)
    print("=" * 70)


if __name__ == "__main__":
    main()

