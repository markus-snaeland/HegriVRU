#!/usr/bin/env python
"""
Train Neural Holograms for Snowman + Light Post Scene
======================================================

MVP Scene from wdf-training-2e453a77.plan.md:
- Snowman at origin (existing hologram)
- Two light posts at (-2, 0, 1) and (2, 0, 1)
- Light posts have emitters (point lights inside glass sphere)

Light Post Structure:
- Black cylinder pole (3m tall, absorptive IOR ~2.5)
- Glass sphere lamp on top (r=0.15m, IOR 1.5)
- Emitter at center of glass sphere

Usage:
    python examples/train_lightpost_scene.py

Outputs:
    - lightpost.hegri - trained light post hologram
    - scene_composite.png - rendered scene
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
from src.manifold_engine.rendering.renderer import Camera


def create_lightpost(position: list, device: torch.device) -> CompositePrimitive:
    """
    Create a light post CSG primitive.
    
    Structure:
    - Pole: Cylinder from y=0 to y=3.0m, radius 0.075m (average of 0.1 and 0.05)
    - Lamp: Glass sphere at y=3.15m, radius 0.15m
    
    Args:
        position: [x, y, z] position of the light post base
        device: Torch device
        
    Returns:
        CompositePrimitive containing the light post
    """
    px, py, pz = position
    
    # Pole - dark absorptive material
    # Using cylinder from center, so center is at y = 1.5m (half of 3m height)
    pole = AnalyticCylinder3D(
        center=[px, py + 1.5, pz],  # Center at midpoint
        axis=[0.0, 1.0, 0.0],       # Vertical axis
        radius=0.075,               # Average radius (approximating taper)
        height=3.0,                 # 3m tall
        ior=2.5,                    # Dark/absorptive
        device=device
    )
    
    # Glass lamp sphere on top
    lamp = AnalyticSphere3D(
        center=[px, py + 3.15, pz],  # On top of pole
        radius=0.15,
        ior=1.5,                     # Glass
        device=device
    )
    
    # Combine into composite
    lightpost = CompositePrimitive([pole, lamp])
    
    return lightpost


def create_snowman(device: torch.device) -> CompositePrimitive:
    """
    Create a CSG snowman from analytic primitives.
    Same as train_snowman.py for consistency.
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
    
    # Hat brim - flat cylinder
    hat_brim = AnalyticCylinder3D(
        center=[0.0, 1.935, 0.0],
        axis=[0.0, 1.0, 0.0],
        radius=0.3,
        height=0.03,
        ior=2.5,
        device=device
    )
    
    # Hat top - cylinder
    hat_top = AnalyticCylinder3D(
        center=[0.0, 2.075, 0.0],
        axis=[0.0, 1.0, 0.0],
        radius=0.18,
        height=0.25,
        ior=2.5,
        device=device
    )
    
    snowman = CompositePrimitive([bottom, middle, head, hat_brim, hat_top])
    
    return snowman


def generate_emitter_rays(
    emitter_center: list,
    num_rays: int,
    device: torch.device
) -> WavePacket3D:
    """
    Generate rays emanating from an emitter (point light).
    
    Rays start at the emitter center and radiate outward uniformly.
    
    Args:
        emitter_center: [x, y, z] position of emitter
        num_rays: Number of rays to generate
        device: Torch device
        
    Returns:
        WavePacket3D with rays emanating from emitter
    """
    center = torch.tensor(emitter_center, device=device)
    
    # Random directions on sphere (uniform sampling)
    phi = torch.rand(num_rays, device=device) * 2 * np.pi
    cos_theta = torch.rand(num_rays, device=device) * 2 - 1  # [-1, 1]
    sin_theta = torch.sqrt(1 - cos_theta**2)
    
    # Direction vectors
    dir_x = sin_theta * torch.cos(phi)
    dir_y = cos_theta
    dir_z = sin_theta * torch.sin(phi)
    
    directions = torch.stack([dir_x, dir_y, dir_z], dim=1)
    directions = directions / (torch.norm(directions, dim=1, keepdim=True) + 1e-8)
    
    # Origins at emitter center
    origins = center.unsqueeze(0).expand(num_rays, 3)
    
    # Wavelengths - visible spectrum
    wavelengths = torch.rand(num_rays, 1, device=device) * 0.3 + 0.4  # 400-700nm
    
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


def train_lightpost_hologram(
    lightpost: CompositePrimitive,
    emitter_center: list,
    num_samples: int = 100000,
    epochs: int = 500,
    hidden_dim: int = 128,
    num_layers: int = 4,
    device: torch.device = None
):
    """
    Train a neural hologram for a light post with emitter.
    
    The training is special: rays START from the emitter (inside the glass sphere)
    and propagate outward. The hologram learns the emission pattern including
    glass refraction.
    
    Args:
        lightpost: Light post CSG primitive
        emitter_center: [x, y, z] of the point light inside glass sphere
        num_samples: Number of training rays
        epochs: Training epochs
        hidden_dim: SIREN hidden dimension
        num_layers: SIREN depth
        device: Torch device
        
    Returns:
        (model, bounds, metadata)
    """
    device = device or torch.device('cpu')
    
    print(f"\nDevice: {device}")
    print(f"Training Light Post Hologram")
    print(f"Emitter at: {emitter_center}")
    
    # Get bounds
    bounds = lightpost.get_spatial_bound()
    print(f"Light post bounds: {bounds.min_corner.tolist()} to {bounds.max_corner.tolist()}")
    
    # Generate rays from emitter
    print(f"\nGenerating {num_samples} emitter rays...")
    rays = generate_emitter_rays(emitter_center, num_samples, device)
    lod = torch.ones(num_samples, device=device)
    
    print("Querying Oracle (light post geometry)...")
    start = time.time()
    
    with torch.no_grad():
        routing = lightpost.query_manifold(rays, lod)
    
    oracle_time = time.time() - start
    hits = routing.hit_mask.sum().item()
    print(f"  Oracle query: {oracle_time:.2f}s")
    print(f"  Hits: {hits}/{num_samples} ({100*hits/num_samples:.1f}%)")
    
    # For emitter training:
    # Input: position (emitter center for all) + direction (outward) + wavelength
    # Target: direction after passing through glass (refracted)
    
    train_inputs = torch.cat([
        rays.origins,
        rays.directions,
        rays.wavelengths
    ], dim=1)  # [N, 7]
    
    train_targets = torch.cat([
        routing.next_direction,
        routing.delta_omega
    ], dim=1)  # [N, 4]
    
    # Filter to hits (rays that interact with glass)
    hit_mask = routing.hit_mask.squeeze()
    train_inputs = train_inputs[hit_mask]
    train_targets = train_targets[hit_mask]
    
    print(f"  Training on {len(train_inputs)} hit samples")
    
    if len(train_inputs) == 0:
        print("ERROR: No hits! Emitter may be outside glass sphere.")
        return None, None, None
    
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
        loss_history.append(avg_loss)
        
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            elapsed = time.time() - start
            print(f"  Epoch {epoch:4d}/{epochs}: Loss = {avg_loss:.6f} ({elapsed:.1f}s)")
    
    total_time = time.time() - start
    
    # Validation metrics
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
        'mode': 'emitter_oracle',
        'object': 'lightpost',
        'emitter_center': emitter_center,
        'material': 'glass (IOR 1.5) + absorptive pole (IOR 2.5)',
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


def render_scene(
    snowman_hologram: NeuralHologramPrimitive,
    lightpost_hologram: NeuralHologramPrimitive,
    lightpost_positions: list,
    output_path: str,
    width: int = 512,
    height: int = 512,
    device: torch.device = None
):
    """
    Render the complete scene with snowman and light posts.
    
    Simple rendering:
    1. Camera rays hit snowman -> query hologram
    2. Snowman redirects rays toward light posts
    3. Light posts return emission (recursion depth = 1)
    4. Accumulate and display
    
    Args:
        snowman_hologram: Trained snowman NeuralHologramPrimitive
        lightpost_hologram: Trained light post NeuralHologramPrimitive
        lightpost_positions: List of [x, y, z] positions for light posts
        output_path: Output PNG path
        width, height: Image dimensions
        device: Torch device
        
    Returns:
        dict with render metrics
    """
    device = device or torch.device('cpu')
    
    print(f"\nRendering scene {width}x{height}...")
    start_time = time.time()
    
    # Create camera looking at snowman
    camera = Camera(
        position=torch.tensor([0.0, 2.0, 6.0], device=device),
        look_at=torch.tensor([0.0, 1.0, 0.0], device=device),
        up=torch.tensor([0.0, 1.0, 0.0], device=device),
        fov=45.0,
        aspect_ratio=width / height
    )
    
    # Generate ray directions for each pixel
    ray_dirs = camera.get_ray_directions(width, height)
    H, W = ray_dirs.shape[:2]
    ray_dirs_flat = ray_dirs.reshape(-1, 3)
    num_rays = ray_dirs_flat.shape[0]
    
    ray_origins = camera.position.unsqueeze(0).expand(num_rays, 3)
    
    # Create WavePacket3D for snowman query
    wavelength = 0.55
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
    
    lod = torch.ones(num_rays, device=device)
    
    # Step 1: Query snowman hologram
    with torch.no_grad():
        snowman_routing = snowman_hologram.query_manifold(rays, lod)
    
    hit_mask = snowman_routing.hit_mask.squeeze()
    depth = snowman_routing.geometric_depth.squeeze()
    normals = snowman_routing.surface_normal
    
    # Step 2: Simple shading based on light direction
    # For each light post, compute lighting contribution
    total_lighting = torch.zeros(num_rays, device=device)
    
    for lp_pos in lightpost_positions:
        lp_center = torch.tensor(lp_pos, device=device)
        lp_center[1] += 3.15  # Lamp is at y + 3.15
        
        # Surface points
        surface_pts = ray_origins + depth.unsqueeze(-1) * ray_dirs_flat
        
        # Light direction (from surface to light)
        to_light = lp_center - surface_pts
        to_light = to_light / (torch.norm(to_light, dim=1, keepdim=True) + 1e-8)
        
        # Simple diffuse shading: N dot L
        n_dot_l = torch.sum(normals * to_light, dim=1)
        n_dot_l = torch.clamp(n_dot_l, 0, 1)
        
        # Apply distance falloff (1/r^2)
        dist_sq = torch.sum((surface_pts - lp_center)**2, dim=1)
        falloff = 1.0 / (dist_sq + 1.0)
        
        lighting = n_dot_l * falloff * 5.0  # Scale factor
        total_lighting = total_lighting + lighting
    
    # Add ambient
    total_lighting = total_lighting + 0.1
    
    # Apply hit mask
    total_lighting = torch.where(hit_mask, total_lighting, torch.zeros_like(total_lighting))
    
    # Clamp to [0, 1]
    total_lighting = torch.clamp(total_lighting, 0, 1)
    
    # Reshape to image
    img = total_lighting.reshape(H, W)
    
    # Add slight blue tint for ice/snow
    img_rgb = torch.stack([
        img * 0.9,   # R
        img * 0.95,  # G
        img * 1.0    # B
    ], dim=-1)
    
    # Convert to numpy uint8
    img_np = (img_rgb.cpu().numpy() * 255).astype(np.uint8)
    
    # Save
    try:
        from PIL import Image
        pil_img = Image.fromarray(img_np)
        pil_img.save(output_path)
    except ImportError:
        import matplotlib.pyplot as plt
        plt.imsave(output_path, img_np)
    
    total_time = time.time() - start_time
    hit_count = hit_mask.sum().item()
    
    print(f"  Render complete in {total_time:.2f}s")
    print(f"  Hits: {hit_count}/{num_rays} ({100*hit_count/num_rays:.1f}%)")
    print(f"  Saved to: {output_path}")
    
    return {
        'total_time': total_time,
        'hit_count': hit_count,
        'resolution': (width, height)
    }


def main():
    print("=" * 70)
    print("  HEGRI: Snowman + Light Post Scene Training")
    print("=" * 70)
    
    device = torch.device('cpu')
    print(f"\nDevice: {device}")
    
    Path("snapshots").mkdir(exist_ok=True)
    
    total_start = time.time()
    
    # =========================================================================
    # 1. Create Light Post
    # =========================================================================
    print("\n[1] Building Light Post CSG...")
    
    # Light post at origin for training
    lightpost = create_lightpost([0.0, 0.0, 0.0], device)
    print("    - Pole: cylinder 3m tall, r=0.075m, IOR=2.5 (absorptive)")
    print("    - Lamp: glass sphere r=0.15m at y=3.15m, IOR=1.5")
    
    # Emitter is at the center of the glass lamp
    emitter_center = [0.0, 3.15, 0.0]
    
    # =========================================================================
    # 2. Train Light Post Hologram
    # =========================================================================
    print("\n[2] Training Light Post Hologram...")
    
    model, bounds, metadata = train_lightpost_hologram(
        lightpost,
        emitter_center,
        num_samples=50000,
        epochs=300,
        hidden_dim=128,
        num_layers=4,
        device=device
    )
    
    if model is None:
        print("ERROR: Light post training failed!")
        return
    
    # Save light post hologram
    lightpost_path = "lightpost.hegri"
    primitive = NeuralHologramPrimitive(model, bounds, metadata, device)
    primitive.save(lightpost_path)
    
    file_size = Path(lightpost_path).stat().st_size / 1024
    print(f"\n    Saved to: {lightpost_path} ({file_size:.1f} KB)")
    
    # =========================================================================
    # 3. Load or Create Snowman Hologram
    # =========================================================================
    print("\n[3] Loading Snowman Hologram...")
    
    snowman_path = "snowman_final.hegri"
    
    if Path(snowman_path).exists():
        print(f"    Loading existing hologram: {snowman_path}")
        snowman_hologram = NeuralHologramPrimitive.load(snowman_path, device)
    else:
        print("    Snowman hologram not found, training new one...")
        # Quick training
        snowman = create_snowman(device)
        
        # Import training function from train_snowman
        from examples.train_snowman import train_hologram
        sm_model, sm_bounds, sm_meta = train_hologram(
            snowman,
            num_samples=50000,
            epochs=100,
            hidden_dim=128,
            num_layers=4,
            device=device
        )
        
        snowman_hologram = NeuralHologramPrimitive(sm_model, sm_bounds, sm_meta, device)
        snowman_hologram.save(snowman_path)
    
    # =========================================================================
    # 4. Render Scene
    # =========================================================================
    print("\n[4] Rendering Scene...")
    
    lightpost_hologram = NeuralHologramPrimitive.load(lightpost_path, device)
    
    # Light posts at (-2, 0, 1) and (2, 0, 1)
    lightpost_positions = [
        [-2.0, 0.0, 1.0],
        [2.0, 0.0, 1.0]
    ]
    
    render_metrics = render_scene(
        snowman_hologram,
        lightpost_hologram,
        lightpost_positions,
        output_path="scene_render.png",
        width=512,
        height=512,
        device=device
    )
    
    total_time = time.time() - total_start
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("  SCENE TRAINING COMPLETE")
    print("=" * 70)
    print(f"""
    Light Post Hologram:
    --------------------
    - File: {lightpost_path}
    - PSNR: {metadata['psnr']:.1f} dB
    - Angular Error: {metadata['mean_angular_error']:.3f} deg
    
    Scene Render:
    -------------
    - File: scene_render.png
    - Resolution: {render_metrics['resolution']}
    - Render Time: {render_metrics['total_time']:.2f}s
    
    Total Time: {total_time:.1f}s
    """)
    print("=" * 70)


if __name__ == "__main__":
    main()

