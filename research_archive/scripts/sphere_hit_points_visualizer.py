#!/usr/bin/env python
"""
Sphere Hit Points Visualizer
============================

Shows the exact positions on the sphere surface where rays intersect.
This visualizes the training data points that the neural network learns from.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path.cwd()))

from src.physics.wigner import WignerTransformer
from src.primitives.analytic_3d import AnalyticSphere3D
from src.manifold_engine.core.data_structures import WavePacket3D


def create_gaussian_wave(N: int = 512, fov: float = 100e-6, sigma: float = 10e-6,
                         device: torch.device = None) -> tuple:
    """Create a 1D Gaussian wave profile."""
    if device is None:
        device = torch.device('cpu')

    dx = fov / N
    x = (torch.arange(N, device=device) - N//2) * dx
    U = torch.exp(-x**2 / (sigma**2)).to(dtype=torch.complex64)
    return U, x, dx


def sample_rays_and_propagate(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor,
                              num_rays: int = 500, wavelength: float = 0.47e-6,
                              device: torch.device = None) -> tuple:
    """Sample rays from WDF and construct 3D ray bundle."""
    if device is None:
        device = torch.device('cpu')

    transformer = WignerTransformer(device=device)
    origins_x, directions_k = transformer.sample_rays_from_wigner(W, x_axis, k_axis, num_rays)

    # Construct 3D rays
    ray_origins = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_origins[:, 0] = origins_x
    ray_origins[:, 2] = -2.0

    k0 = 2 * np.pi / wavelength
    sin_theta = torch.clamp(directions_k / k0, -0.99, 0.99)
    cos_theta = torch.sqrt(1 - sin_theta**2)

    ray_dirs = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_dirs[:, 0] = sin_theta
    ray_dirs[:, 2] = cos_theta

    norms = torch.norm(ray_dirs, dim=1, keepdim=True)
    ray_dirs = ray_dirs / (norms + 1e-8)

    wavelengths_tensor = torch.full((num_rays, 1), wavelength, device=device, dtype=torch.float32)
    return ray_origins, ray_dirs, wavelengths_tensor


def calculate_hit_points(ray_origins: torch.Tensor, ray_dirs: torch.Tensor,
                        sphere_center: np.ndarray, sphere_radius: float) -> np.ndarray:
    """Calculate exact ray-sphere intersection points."""
    ray_origins_np = ray_origins.cpu().numpy()
    ray_dirs_np = ray_dirs.cpu().numpy()

    hit_points = []

    for i in range(len(ray_origins_np)):
        o = ray_origins_np[i]
        d = ray_dirs_np[i]

        # Vector from ray origin to sphere center
        oc = sphere_center - o

        # Project onto ray direction
        proj = np.dot(oc, d)

        # Distance from ray to sphere center (perpendicular)
        dist_sq = np.dot(oc, oc) - proj**2

        if dist_sq <= sphere_radius**2:
            # Distance along ray to intersection
            half_chord = np.sqrt(sphere_radius**2 - dist_sq)
            t1 = proj - half_chord
            t2 = proj + half_chord

            # Take the first intersection (closest to ray origin)
            t = t1 if t1 > 0 else t2
            if t > 0:
                hit_point = o + t * d
                hit_points.append(hit_point)

    return np.array(hit_points)


def visualize_hit_points(hit_points: np.ndarray, output_file: str = 'sphere_hit_points.png'):
    """Visualize the hit points on the sphere surface."""
    print("[Hit Points Visualization] Creating sphere surface plot...")

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot sphere surface
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 30)
    x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v))
    y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v))
    z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v))

    # Plot wireframe sphere
    ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.3, linewidth=1)

    # Plot hit points
    if len(hit_points) > 0:
        ax.scatter(hit_points[:, 0], hit_points[:, 1], hit_points[:, 2],
                  c='red', s=50, alpha=0.8, marker='o', label=f'Hit Points ({len(hit_points)})')

        # Add coordinate system
        ax.quiver(0, 0, 0, 1.5, 0, 0, color='red', alpha=0.5, label='X axis')
        ax.quiver(0, 0, 0, 0, 1.5, 0, color='green', alpha=0.5, label='Y axis')
        ax.quiver(0, 0, 0, 0, 0, 1.5, color='blue', alpha=0.5, label='Z axis')

    # Labels and styling
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_zlabel('Z (m)', fontsize=11)
    ax.set_title('Training Hit Points on Blue Glass Sphere\n' +
                 'Exact Intersection Points Where Rays Meet the Surface',
                 fontsize=14, fontweight='bold')

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.view_init(elev=20, azim=45)
    ax.legend(loc='upper right')

    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close(fig)


def main():
    """Main entry point."""
    print("=" * 60)
    print("  SPHERE HIT POINTS VISUALIZER")
    print("=" * 60)
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Create input wave
    print("[Step 1] Creating Gaussian wave...")
    U, x_axis, dx = create_gaussian_wave(N=512, fov=100e-6, sigma=10e-6, device=device)
    print(f"  ✓ Wave shape: {U.shape}")

    # Compute WDF
    print("[Step 2] Computing Wigner Distribution...")
    wavelength = 0.47e-6
    transformer = WignerTransformer(device=device)
    dx_val = dx.item() if isinstance(dx, torch.Tensor) else dx
    W, x_axis_wdf, k_axis = transformer.compute_wigner_1d(U, dx_val)
    print(f"  ✓ WDF shape: {W.shape}")

    # Sample rays
    print("[Step 3] Sampling rays from WDF...")
    ray_origins, ray_dirs, wavelengths = sample_rays_and_propagate(
        W, x_axis_wdf, k_axis, num_rays=500, wavelength=wavelength, device=device
    )
    print(f"  ✓ Sampled {len(ray_origins)} rays")

    # Setup sphere
    print("[Step 4] Setting up sphere...")
    sphere_center = np.array([0.0, 0.0, 0.0])
    sphere_radius = 1.0
    print(f"  ✓ Sphere: center={sphere_center}, radius={sphere_radius}")

    # Calculate hit points
    print("[Step 5] Calculating exact hit points...")
    hit_points = calculate_hit_points(ray_origins, ray_dirs, sphere_center, sphere_radius)
    print(f"  ✓ Found {len(hit_points)} hit points")

    # Visualize
    print("[Step 6] Creating visualization...")
    visualize_hit_points(hit_points)

    print()
    print("=" * 60)
    print("  HIT POINTS VISUALIZATION COMPLETE")
    print("=" * 60)
    print()
    print("Output file:")
    print("  sphere_hit_points.png - Exact hit points on sphere surface")
    print()


if __name__ == "__main__":
    main()