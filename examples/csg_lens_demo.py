"""
CSG Lens Training Data Demo
===========================

Demonstrates the complete CSG pipeline for training data generation:
1. Create CSG lens (Sphere - Box cutout)
2. Set up detector
3. Generate training data through the Oracle
4. Visualize ground truth results

NOTE: This is for TRAINING DATA GENERATION, not rendering.
Actual rendering is done by Neural Holograms after training.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.csg_demo")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.csg_builder import CSGSceneBuilder
from src.primitives.composite import CompositePrimitive
from src.primitives.retinal_sensor import RetinalSensor
from src.manifold_engine.oracle import OracleScheduler
from src.manifold_engine.core.data_structures import WavePacket3D


def create_csg_lens(device: torch.device):
    """
    Create a CSG lens: sphere with a box cutout.
    
    This creates a plano-convex lens shape.
    """
    builder = CSGSceneBuilder(device)
    
    # Create a sphere (the lens body)
    builder.add_sphere(
        name="sphere",
        center=[0.0, 0.0, 0.0],
        radius=1.0,
        ior=1.5,  # Glass
        material_id=1
    )
    
    # Create a box cutout (removes the back half)
    builder.add_box(
        name="cutout",
        min_corner=[-1.5, -1.5, -1.5],
        max_corner=[1.5, 1.5, -0.3],
        ior=1.0,  # Air (void)
        material_id=0
    )
    
    # Create the lens: sphere - cutout
    builder.difference("lens", "sphere", "cutout")
    
    return builder.build("lens")


def create_biconvex_lens(device: torch.device):
    """
    Create a biconvex lens using CSG intersection.
    
    Two overlapping spheres intersected create a lens shape.
    """
    builder = CSGSceneBuilder(device)
    
    # Front sphere (centered behind the lens)
    builder.add_sphere(
        name="front_sphere",
        center=[0.0, 0.0, 1.5],
        radius=2.0,
        ior=1.5,
        material_id=1
    )
    
    # Back sphere (centered in front of the lens)
    builder.add_sphere(
        name="back_sphere",
        center=[0.0, 0.0, -1.5],
        radius=2.0,
        ior=1.5,
        material_id=1
    )
    
    # Intersection creates biconvex lens
    builder.intersect("lens", "front_sphere", "back_sphere")
    
    return builder.build("lens")


def create_lens_with_hole(device: torch.device):
    """
    Create a lens with a cylindrical hole through the center.
    
    Demonstrates nested CSG: (Sphere - Box) - Cylinder
    """
    builder = CSGSceneBuilder(device)
    
    # Sphere body
    builder.add_sphere(
        name="sphere",
        center=[0.0, 0.0, 0.0],
        radius=1.0,
        ior=1.5,
        material_id=1
    )
    
    # Back cutout
    builder.add_box(
        name="back_cut",
        min_corner=[-1.5, -1.5, -1.5],
        max_corner=[1.5, 1.5, -0.3],
        ior=1.0,
        material_id=0
    )
    
    # Center hole
    builder.add_cylinder(
        name="hole",
        center=[0.0, 0.0, 0.0],
        axis=[0.0, 0.0, 1.0],
        radius=0.2,
        height=2.0,
        ior=1.0,
        material_id=0
    )
    
    # Build: (sphere - back_cut) - hole
    builder.difference("plano_convex", "sphere", "back_cut")
    builder.difference("lens_with_hole", "plano_convex", "hole")
    
    return builder.build("lens_with_hole")


def run_demo():
    """Run the CSG lens demo."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running on device: {device}")
    
    # 1. Create CSG Lens
    logger.info("Creating CSG lens...")
    lens = create_csg_lens(device)
    
    # Print lens info
    bounds = lens.get_spatial_bound()
    logger.info(f"Lens bounds: min={bounds.min_corner.tolist()}, max={bounds.max_corner.tolist()}")
    
    # 2. Create Detector
    logger.info("Creating detector...")
    detector = RetinalSensor(
        origin=(3.0, 0.0, 0.0),
        normal=(-1.0, 0.0, 0.0),  # Facing -X (looking at lens)
        up=(0.0, 1.0, 0.0),
        resolution=(256, 256),
        physical_size=(4.0, 4.0),
        device=device
    )
    
    # 3. Assemble Manifold
    manifold = CompositePrimitive([lens, detector])
    
    # 4. Create Light Source
    logger.info("Creating light source...")
    N = 10000  # Number of rays
    
    # Planar source at x=-3, pointing +X
    src_y = (torch.rand(N, device=device) - 0.5) * 1.5
    src_z = (torch.rand(N, device=device) - 0.5) * 1.5
    src_x = torch.full((N,), -3.0, device=device)
    
    origins = torch.stack([src_x, src_y, src_z], dim=-1)
    directions = torch.zeros(N, 3, device=device)
    directions[:, 0] = 1.0  # All point +X
    
    # Create wave packet
    K = 5  # Spectral bands
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros((N, 1), device=device),
        wavelengths=torch.linspace(0.4, 0.7, K, device=device).unsqueeze(0).expand(N, -1),
        optical_depth=torch.zeros((N, 1), device=device),
        phase=torch.zeros((N, 1), device=device),
        amplitude=torch.ones((N, K), device=device),
        coherence_mask=torch.ones((N, 1), device=device),
        lumen_accum=torch.ones((N, K), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    # 5. Run Oracle
    logger.info("Running Oracle propagation...")
    scheduler = OracleScheduler(manifold, device=device)
    final_packet = scheduler.propagate(packet)
    logger.info("Propagation complete.")
    
    # 6. Visualize
    logger.info("Generating visualization...")
    image = detector.get_image().cpu().numpy()
    
    # Sum spectral channels
    rgb = image.mean(axis=-1)
    
    # Normalize for display
    if rgb.max() > 0:
        rgb = rgb / rgb.max()
    
    # Create figure with multiple views
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Detector image
    axes[0].imshow(rgb, cmap='inferno', origin='lower')
    axes[0].set_title("Detector Output: CSG Lens")
    axes[0].set_xlabel("X (pixels)")
    axes[0].set_ylabel("Y (pixels)")
    
    # Cross-section intensity
    mid_y = rgb.shape[0] // 2
    axes[1].plot(rgb[mid_y, :], 'b-', linewidth=2)
    axes[1].set_title("Horizontal Cross-Section")
    axes[1].set_xlabel("X (pixels)")
    axes[1].set_ylabel("Intensity")
    axes[1].grid(True, alpha=0.3)
    
    # Lens diagram (schematic)
    ax = axes[2]
    theta = np.linspace(0, 2*np.pi, 100)
    
    # Draw sphere outline
    x_sphere = np.cos(theta)
    z_sphere = np.sin(theta)
    ax.plot(z_sphere, x_sphere, 'b-', linewidth=2, label='Sphere')
    
    # Draw cutout
    ax.axhline(y=-0.3, color='r', linestyle='--', label='Cutout plane')
    ax.fill_between([-1.5, 1.5], -1.5, -0.3, alpha=0.2, color='red')
    
    # Draw rays
    for i in range(0, N, N//20):
        o = origins[i].cpu().numpy()
        d = directions[i].cpu().numpy()
        ax.arrow(o[2], o[0], d[2]*2, d[0]*2, head_width=0.05, head_length=0.05, fc='green', ec='green', alpha=0.3)
    
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect('equal')
    ax.set_title("Lens Cross-Section (XZ plane)")
    ax.set_xlabel("Z")
    ax.set_ylabel("X")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = "csg_lens_demo_result.png"
    plt.savefig(output_file, dpi=150)
    logger.info(f"Saved result to {output_file}")
    
    # Also test the other lens types
    logger.info("\nTesting biconvex lens...")
    biconvex = create_biconvex_lens(device)
    bounds = biconvex.get_spatial_bound()
    logger.info(f"Biconvex lens bounds: min={bounds.min_corner.tolist()}, max={bounds.max_corner.tolist()}")
    
    logger.info("\nTesting lens with hole (nested CSG)...")
    holed_lens = create_lens_with_hole(device)
    bounds = holed_lens.get_spatial_bound()
    logger.info(f"Holed lens bounds: min={bounds.min_corner.tolist()}, max={bounds.max_corner.tolist()}")
    
    logger.info("\nDemo complete!")


if __name__ == "__main__":
    run_demo()

