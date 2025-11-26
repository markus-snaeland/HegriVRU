"""
Winter Scene Training Script
============================

Phase 1 of the Animated Scene MVP.

Composes and trains the static winter scene:
1. Snowman (existing or retrain)
2. Fractal trees (pine and oak)
3. Snowy ground
4. Juggling balls (static arc)

Outputs:
- pine_tree.hegri
- oak_tree.hegri
- snow_ground.hegri
- juggling_balls.hegri
- snowman.hegri (if retrained)
- winter_scene_static.png (composite render)

Usage:
    python examples/train_winter_scene.py
"""

import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.procedural.fractal_trees import create_pine_tree, create_oak_tree, FractalTree
from src.procedural.terrain import create_snowy_ground, SnowyGround
from src.procedural.juggling import create_juggling_balls, JugglingBallsStatic
from src.primitives.analytic_3d import AnalyticSphere3D
from src.primitives.composite import CompositePrimitive
from src.manifold_engine.core.data_structures import WavePacket3D, AABB
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive


# =============================================================================
# Training Utilities
# =============================================================================

def sample_rays_for_primitive(
    primitive,
    num_samples: int,
    device: torch.device
) -> WavePacket3D:
    """
    Generate training rays that pass through a primitive's bounding box.
    """
    bounds = primitive.get_spatial_bound()
    
    # Sample points on the bounding box surface
    min_c = bounds.min_corner
    max_c = bounds.max_corner
    size = max_c - min_c
    center = (min_c + max_c) / 2
    
    # Random origins outside the box
    # Start from random directions at distance
    dirs = torch.randn(num_samples, 3, device=device)
    dirs = dirs / (torch.norm(dirs, dim=1, keepdim=True) + 1e-8)
    
    # Start outside the bounding sphere
    radius = torch.norm(size) / 2 + 1.0
    origins = center - dirs * radius
    
    # Directions point toward center with some variation
    target_points = center + (torch.rand(num_samples, 3, device=device) - 0.5) * size * 0.8
    directions = target_points - origins
    directions = directions / (torch.norm(directions, dim=1, keepdim=True) + 1e-8)
    
    return WavePacket3D(
        origins=origins,
        directions=directions,
        wavelengths=torch.full((num_samples, 1), 0.55, device=device),
        spread_omega=torch.zeros(num_samples, 1, device=device),
        optical_depth=torch.zeros(num_samples, 1, device=device),
        phase=torch.zeros(num_samples, 1, device=device),
        amplitude=torch.ones(num_samples, 1, device=device),
        coherence_mask=torch.ones(num_samples, 1, device=device),
        lumen_accum=torch.zeros(num_samples, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )


def distill_primitive_to_hologram(
    name: str,
    primitive: 'IPrimitiveAnchor',
    num_steps: int = 500,
    batch_size: int = 2048,
    hidden_dim: int = 128,
    num_layers: int = 4,
    device: torch.device = None
) -> NeuralHologramPrimitive:
    """
    Train a NeuralHologram3D to mimic a primitive's routing behavior.
    
    Args:
        name: Name for logging
        primitive: Source primitive to distill
        num_steps: Training iterations
        batch_size: Samples per batch
        hidden_dim: SIREN hidden dimension
        num_layers: SIREN depth
        device: Torch device
    
    Returns:
        Trained NeuralHologramPrimitive
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n[Distilling] {name}")
    print(f"    Primitive bounds: {primitive.get_spatial_bound()}")
    
    # Create student network
    model = NeuralHologram3D(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    bounds = primitive.get_spatial_bound()
    
    for step in range(num_steps):
        # Sample training rays
        rays = sample_rays_for_primitive(primitive, batch_size, device)
        lod = torch.ones(batch_size, device=device)
        
        # Get ground truth from primitive
        with torch.no_grad():
            gt_routing = primitive.query_manifold(rays, lod)
        
        # Forward pass through student
        pred_dir, pred_delta = model(
            rays.origins,
            rays.directions,
            rays.wavelengths
        )
        
        # Mask to valid hits only
        hit_mask = gt_routing.hit_mask.squeeze()
        
        if hit_mask.any():
            # Direction loss (cosine distance)
            gt_dir = gt_routing.next_direction[hit_mask]
            pred_dir_masked = pred_dir[hit_mask]
            
            dot = torch.sum(pred_dir_masked * gt_dir, dim=1)
            loss_dir = (1.0 - dot).mean()
            
            # Delta omega loss
            gt_delta = gt_routing.delta_omega[hit_mask]
            pred_delta_masked = pred_delta[hit_mask]
            loss_delta = ((pred_delta_masked - gt_delta) ** 2).mean()
            
            loss = loss_dir + 0.1 * loss_delta
        else:
            # No hits - just regularize
            loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 100 == 0:
            print(f"    Step {step}: Loss = {loss.item():.6f}")
    
    print(f"    Final Loss: {loss.item():.6f}")
    
    # Wrap in primitive
    metadata = {
        'name': name,
        'type': 'distilled',
        'steps': num_steps,
        'final_loss': loss.item()
    }
    
    return NeuralHologramPrimitive(model, bounds, metadata, device)


# =============================================================================
# Scene Composition
# =============================================================================

def create_snowman(position: torch.Tensor, device: torch.device) -> CompositePrimitive:
    """
    Create a simple snowman from spheres.
    """
    # Three stacked spheres
    body = AnalyticSphere3D(
        center=(position + torch.tensor([0.0, 0.5, 0.0], device=device)).tolist(),
        radius=0.5,
        ior=1.31,  # Ice
        material_id=1,
        device=device
    )
    
    middle = AnalyticSphere3D(
        center=(position + torch.tensor([0.0, 1.2, 0.0], device=device)).tolist(),
        radius=0.35,
        ior=1.31,
        material_id=1,
        device=device
    )
    
    head = AnalyticSphere3D(
        center=(position + torch.tensor([0.0, 1.7, 0.0], device=device)).tolist(),
        radius=0.25,
        ior=1.31,
        material_id=1,
        device=device
    )
    
    return CompositePrimitive([body, middle, head])


def render_scene(
    holograms: list,
    camera_origin: torch.Tensor,
    camera_target: torch.Tensor,
    width: int = 256,
    height: int = 256,
    device: torch.device = None
) -> torch.Tensor:
    """
    Simple ray-traced render of hologram scene.
    """
    device = device or torch.device('cpu')
    
    # Camera setup
    forward = camera_target - camera_origin
    forward = forward / (torch.norm(forward) + 1e-8)
    
    world_up = torch.tensor([0.0, 1.0, 0.0], device=device)
    right = torch.cross(forward, world_up)
    right = right / (torch.norm(right) + 1e-8)
    up = torch.cross(right, forward)
    
    # Generate rays
    fov = 60.0
    aspect = width / height
    scale = np.tan(np.radians(fov / 2))
    
    u = torch.linspace(-scale * aspect, scale * aspect, width, device=device)
    v = torch.linspace(-scale, scale, height, device=device)
    
    grid_v, grid_u = torch.meshgrid(v, u, indexing='ij')
    
    dirs = forward + grid_u.flatten().unsqueeze(1) * right + \
           grid_v.flatten().unsqueeze(1) * up
    dirs = dirs / (torch.norm(dirs, dim=1, keepdim=True) + 1e-8)
    
    origins = camera_origin.expand(width * height, -1)
    
    # Create wave packets
    N = width * height
    rays = WavePacket3D(
        origins=origins,
        directions=dirs,
        wavelengths=torch.full((N, 1), 0.55, device=device),
        spread_omega=torch.zeros(N, 1, device=device),
        optical_depth=torch.zeros(N, 1, device=device),
        phase=torch.zeros(N, 1, device=device),
        amplitude=torch.ones(N, 1, device=device),
        coherence_mask=torch.ones(N, 1, device=device),
        lumen_accum=torch.zeros(N, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(N, device=device)
    
    # Trace against all holograms
    closest_t = torch.full((N,), float('inf'), device=device)
    closest_normal = torch.zeros(N, 3, device=device)
    hit_any = torch.zeros(N, dtype=torch.bool, device=device)
    
    for hologram in holograms:
        routing = hologram.query_manifold(rays, lod)
        
        hit = routing.hit_mask.squeeze()
        t = routing.geometric_depth.squeeze()
        
        closer = hit & (t < closest_t) & (t > 0)
        
        closest_t = torch.where(closer, t, closest_t)
        closest_normal = torch.where(closer.unsqueeze(1), routing.surface_normal, closest_normal)
        hit_any = hit_any | hit
    
    # Simple shading
    sun_dir = torch.tensor([0.5, 0.8, -0.3], device=device)
    sun_dir = sun_dir / torch.norm(sun_dir)
    
    # Lambertian
    dot = torch.sum(closest_normal * sun_dir, dim=1)
    intensity = torch.clamp(dot, 0.0, 1.0)
    
    # Add ambient
    intensity = intensity * 0.7 + 0.3
    
    # Set background
    intensity = torch.where(hit_any, intensity, torch.full_like(intensity, 0.6))
    
    # Reshape
    image = intensity.view(height, width)
    
    return image


# =============================================================================
# Main Training Script
# =============================================================================

def main():
    print("=" * 70)
    print("Winter Scene Training - Phase 1 (Static)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    output_dir = Path(".")
    
    # =========================================================================
    # 1. Create Scene Primitives
    # =========================================================================
    print("\n" + "=" * 50)
    print("Creating Scene Primitives")
    print("=" * 50)
    
    # Snowman at origin
    print("\n[1] Creating Snowman...")
    snowman_pos = torch.tensor([0.0, 0.0, 0.0], device=device)
    snowman = create_snowman(snowman_pos, device)
    print(f"    Snowman bounds: {snowman.get_spatial_bound()}")
    
    # Pine tree to the left
    print("\n[2] Creating Pine Tree...")
    pine = create_pine_tree(
        position=torch.tensor([-3.0, 0.0, -2.0], device=device),
        age=25,
        seed=42,
        device=device
    )
    print(f"    Pine: {len(pine.branches)} branches, {len(pine.leaves)} leaf clusters")
    
    # Oak tree to the right  
    print("\n[3] Creating Oak Tree...")
    oak = create_oak_tree(
        position=torch.tensor([4.0, 0.0, -3.0], device=device),
        age=45,
        seed=123,
        device=device
    )
    print(f"    Oak: {len(oak.branches)} branches, {len(oak.leaves)} leaf clusters")
    
    # Snowy ground
    print("\n[4] Creating Snowy Ground...")
    ground = create_snowy_ground(
        center=torch.tensor([0.0, 0.0, 0.0], device=device),
        size=(15.0, 15.0),
        snow_depth=0.1,
        sparkle=0.7,
        device=device
    )
    print(f"    Ground bounds: {ground.get_spatial_bound()}")
    
    # Juggling balls
    print("\n[5] Creating Juggling Balls...")
    balls = create_juggling_balls(
        juggler_position=snowman_pos,
        ball_radius=0.06,
        hand_height=1.3,
        throw_height=0.6,
        device=device
    )
    print(f"    Balls: {len(balls.spheres)} balls")
    for i, pos in enumerate(balls.ball_positions):
        print(f"        Ball {i}: {pos.tolist()}")
    
    # =========================================================================
    # 2. Distill to Neural Holograms
    # =========================================================================
    print("\n" + "=" * 50)
    print("Distilling to Neural Holograms")
    print("=" * 50)
    
    # Distill each primitive
    # Note: For large primitives like trees, we use more steps
    
    snowman_hologram = distill_primitive_to_hologram(
        "Snowman", snowman,
        num_steps=300, batch_size=2048,
        hidden_dim=64, num_layers=3,
        device=device
    )
    
    pine_hologram = distill_primitive_to_hologram(
        "Pine Tree", pine,
        num_steps=500, batch_size=2048,
        hidden_dim=128, num_layers=4,
        device=device
    )
    
    oak_hologram = distill_primitive_to_hologram(
        "Oak Tree", oak,
        num_steps=500, batch_size=2048,
        hidden_dim=128, num_layers=4,
        device=device
    )
    
    ground_hologram = distill_primitive_to_hologram(
        "Snowy Ground", ground,
        num_steps=300, batch_size=2048,
        hidden_dim=64, num_layers=3,
        device=device
    )
    
    balls_hologram = distill_primitive_to_hologram(
        "Juggling Balls", balls,
        num_steps=300, batch_size=2048,
        hidden_dim=64, num_layers=3,
        device=device
    )
    
    # =========================================================================
    # 3. Save Holograms
    # =========================================================================
    print("\n" + "=" * 50)
    print("Saving Holograms")
    print("=" * 50)
    
    snowman_hologram.save(str(output_dir / "snowman.hegri"))
    print("    Saved snowman.hegri")
    
    pine_hologram.save(str(output_dir / "pine_tree.hegri"))
    print("    Saved pine_tree.hegri")
    
    oak_hologram.save(str(output_dir / "oak_tree.hegri"))
    print("    Saved oak_tree.hegri")
    
    ground_hologram.save(str(output_dir / "snow_ground.hegri"))
    print("    Saved snow_ground.hegri")
    
    balls_hologram.save(str(output_dir / "juggling_balls.hegri"))
    print("    Saved juggling_balls.hegri")
    
    # =========================================================================
    # 4. Render Preview
    # =========================================================================
    print("\n" + "=" * 50)
    print("Rendering Preview")
    print("=" * 50)
    
    # Camera looking at scene
    camera_origin = torch.tensor([0.0, 3.0, 8.0], device=device)
    camera_target = torch.tensor([0.0, 1.0, 0.0], device=device)
    
    # Use original primitives for faster preview
    all_primitives = [snowman, pine, oak, ground, balls]
    
    print("\n    Rendering 256x256 preview...")
    image = render_scene(
        all_primitives,
        camera_origin,
        camera_target,
        width=256,
        height=256,
        device=device
    )
    
    # Save
    img_np = image.cpu().numpy()
    plt.figure(figsize=(8, 8))
    plt.imshow(img_np, cmap='gray', origin='lower')
    plt.title("Winter Scene (Static) - Phase 1 MVP")
    plt.axis('off')
    
    output_path = str(output_dir / "winter_scene_static.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Saved {output_path}")
    
    plt.close()
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("Phase 1 Complete!")
    print("=" * 70)
    print("\nGenerated files:")
    print("    - snowman.hegri")
    print("    - pine_tree.hegri")
    print("    - oak_tree.hegri")
    print("    - snow_ground.hegri")
    print("    - juggling_balls.hegri")
    print("    - winter_scene_static.png")
    print("\nNext: Phase 2 - Temporal Animation")


if __name__ == "__main__":
    main()

