#!/usr/bin/env python
"""
Enhanced Blue Glass Ball Trainer with Statistical Analysis
===========================================================

Extends the basic visualizer with:
  - WDF statistical metrics
  - Ray bundle coherence analysis
  - Training convergence plots
  - Optical efficiency metrics
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from src.physics.wigner import WignerTransformer
from src.primitives.analytic_3d import AnalyticSphere3D
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.manifold_engine.core.data_structures import WavePacket3D


def analyze_wdf_statistics(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor,
                           wavelength: float = 0.47e-6) -> dict:
    """
    Compute WDF statistics for analysis.
    
    Args:
        W: [N, N] Wigner distribution
        x_axis, k_axis: Coordinate axes
        wavelength: Optical wavelength
        
    Returns:
        Dictionary of statistics
    """
    W_np = W.cpu().numpy()
    
    # Positive part (classical energy)
    W_pos = np.clip(W_np, a_min=0, a_max=None)
    
    # Marginals
    I_x = W_pos.sum(axis=1)  # Spatial intensity
    I_k = W_pos.sum(axis=0)  # Angular spectrum
    
    # Metrics
    k0 = 2 * np.pi / wavelength
    theta_axis = np.arcsin(np.clip(k_axis.cpu().numpy() / k0, -1, 1)) * 180 / np.pi
    
    stats = {
        'total_energy': W_pos.sum(),
        'max_density': W_pos.max(),
        'spatial_width': x_axis.cpu().numpy().std().item(),
        'angular_width': theta_axis.std(),
        'principal_angle': theta_axis[I_k.argmax()],
        'principal_position': x_axis[I_x.argmax()].item(),
        'coherence_length': 1.0 / (I_k.std() + 1e-10) if I_k.std() > 0 else float('inf'),
        'quantum_fraction': (W_np < 0).sum() / W_np.size,  # Negative values
    }
    
    return stats


def plot_training_analysis(loss_history: list, model, 
                          ray_origins, ray_dirs, wavelengths, gt_routing,
                          output_file: str = 'training_analysis.png'):
    """
    Create comprehensive training analysis plots.
    """
    print("[Analysis] Computing convergence plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # --- Loss Curve ---
    ax = axes[0, 0]
    ax.semilogy(loss_history, 'b-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Training Loss Convergence')
    ax.grid(True, alpha=0.3)
    
    # Find convergence epoch (where loss < 1e-5)
    conv_epochs = [i for i, l in enumerate(loss_history) if l < 1e-5]
    if conv_epochs:
        conv_epoch = conv_epochs[0]
        ax.axvline(conv_epoch, color='r', linestyle='--', alpha=0.7, label=f'Converged @ {conv_epoch}')
        ax.legend()
    
    # --- Angular Error Distribution ---
    ax = axes[0, 1]
    model.eval()
    with torch.no_grad():
        pred_dir, _ = model(ray_origins, ray_dirs, wavelengths)
        
        cos_angle = torch.nn.functional.cosine_similarity(pred_dir, gt_routing.next_direction, dim=1)
        cos_angle = torch.clamp(cos_angle, -1, 1)
        angular_error = torch.acos(cos_angle) * 180 / np.pi
    
    ax.hist(angular_error.cpu().numpy(), bins=30, color='green', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Angular Error (degrees)')
    ax.set_ylabel('Count')
    ax.set_title(f'Angular Error Distribution (μ={angular_error.mean().item():.4f}°, σ={angular_error.std().item():.4f}°)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # --- Delta Omega Comparison ---
    ax = axes[1, 0]
    with torch.no_grad():
        _, pred_omega = model(ray_origins, ray_dirs, wavelengths)
    
    gt_omega = gt_routing.delta_omega.cpu().numpy().flatten()
    pred_omega = pred_omega.cpu().detach().numpy().flatten()
    
    ax.scatter(gt_omega, pred_omega, s=20, alpha=0.6, color='purple')
    ax.plot([gt_omega.min(), gt_omega.max()], [gt_omega.min(), gt_omega.max()], 
            'r--', linewidth=2, label='Perfect Match')
    ax.set_xlabel('Ground Truth δΩ')
    ax.set_ylabel('Predicted δΩ')
    ax.set_title('Solid Angle Jacobian Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # --- Directional Accuracy ---
    ax = axes[1, 1]
    cos_sim = torch.nn.functional.cosine_similarity(pred_dir, gt_routing.next_direction, dim=1)
    cos_sim_np = cos_sim.cpu().detach().numpy()
    
    ax.hist(cos_sim_np, bins=30, color='orange', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Cosine Similarity')
    ax.set_ylabel('Count')
    ax.set_title(f'Direction Match (mean={cos_sim.mean().item():.6f})')
    ax.set_xlim(0.99, 1.0)
    ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle('Neural Hologram Training Analysis', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}\n")
    plt.close(fig)


def print_wdf_analysis(stats: dict):
    """Print WDF statistics."""
    print("\n[WDF Statistics]")
    print(f"  Total Energy: {stats['total_energy']:.6f}")
    print(f"  Peak Density: {stats['max_density']:.6f}")
    print(f"  Spatial Width (σ): {stats['spatial_width']*1e6:.2f} µm")
    print(f"  Angular Width (σ): {stats['angular_width']:.4f}°")
    print(f"  Principal Angle: {stats['principal_angle']:.2f}°")
    print(f"  Principal Position: {stats['principal_position']*1e6:.2f} µm")
    print(f"  Quantum Fraction (W < 0): {stats['quantum_fraction']*100:.2f}%")
    print()


def main():
    """Enhanced main entry point."""
    print("=" * 70)
    print("  ENHANCED BLUE GLASS BALL TRAINING VISUALIZER")
    print("=" * 70)
    print()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # --- Wave Creation ---
    N = 512
    fov = 100e-6
    dx = fov / N
    x = (torch.arange(N, device=device) - N//2) * dx
    sigma = 10e-6
    wavelength = 0.47e-6
    
    U = torch.exp(-x**2 / (sigma**2)).to(dtype=torch.complex64)
    
    # --- WDF Computation ---
    print("[Step 1] Computing WDF...")
    transformer = WignerTransformer(device=device)
    dx_val = dx.item() if isinstance(dx, torch.Tensor) else dx
    W, x_axis_wdf, k_axis = transformer.compute_wigner_1d(U, dx_val)
    
    # WDF Statistics
    stats = analyze_wdf_statistics(W, x_axis_wdf, k_axis, wavelength)
    print_wdf_analysis(stats)
    
    # --- Ray Sampling ---
    print("[Step 2] Sampling rays...")
    num_rays = 500
    origins_x, directions_k = transformer.sample_rays_from_wigner(W, x_axis_wdf, k_axis, num_rays)
    
    ray_origins = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_origins[:, 0] = origins_x
    ray_origins[:, 2] = -2.0
    
    k0 = 2 * np.pi / wavelength
    sin_theta = torch.clamp(directions_k / k0, -0.99, 0.99)
    cos_theta = torch.sqrt(1 - sin_theta**2)
    
    ray_dirs = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_dirs[:, 0] = sin_theta
    ray_dirs[:, 2] = cos_theta
    ray_dirs = ray_dirs / (torch.norm(ray_dirs, dim=1, keepdim=True) + 1e-8)
    
    wavelengths = torch.full((num_rays, 1), wavelength, device=device, dtype=torch.float32)
    print(f"  ✓ Sampled {num_rays} rays\n")
    
    # --- Sphere & Oracle ---
    print("[Step 3] Querying oracle...")
    sphere = AnalyticSphere3D(center=[0.0, 0.0, 0.0], radius=1.0, ior=1.5, device=device)
    
    wp = WavePacket3D(
        origins=ray_origins, directions=ray_dirs,
        spread_omega=torch.zeros(num_rays, 1, device=device),
        wavelengths=wavelengths,
        optical_depth=torch.zeros(num_rays, 1, device=device),
        phase=torch.zeros(num_rays, 1, device=device),
        amplitude=torch.ones(num_rays, 1, device=device),
        coherence_mask=torch.ones(num_rays, 1, device=device),
        lumen_accum=torch.ones(num_rays, 1, device=device),
        lumen_threshold=0.01, device=device
    )
    
    gt_routing = sphere.query_manifold(wp, lod_budget=torch.ones(num_rays, device=device))
    print(f"  ✓ {gt_routing.hit_mask.sum().item()} / {num_rays} rays hit sphere\n")
    
    # --- Training ---
    print("[Step 4] Training neural hologram...")
    model = NeuralHologram3D(hidden_dim=128, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)
    
    loss_history = []
    for epoch in range(300):
        model.train()
        pred_dir, pred_omega = model(ray_origins, ray_dirs, wavelengths)
        
        cosine_sim = torch.nn.functional.cosine_similarity(pred_dir, gt_routing.next_direction, dim=1)
        dir_loss = (1 - cosine_sim).mean()
        omega_loss = ((pred_omega - gt_routing.delta_omega) ** 2).mean()
        total_loss = dir_loss + 0.1 * omega_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        
        loss_history.append(total_loss.item())
        
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d}/300: Loss = {total_loss.item():.6f}")
    
    print("  ✓ Training complete\n")
    
    # --- Analysis Plots ---
    plot_training_analysis(loss_history, model, ray_origins, ray_dirs, wavelengths, gt_routing)
    
    print("=" * 70)
    print("  COMPLETE")
    print("=" * 70)
    print("\nOutput files:")
    print("  - wdf_phase_space.png (from main visualizer)")
    print("  - training_3d_scene.png (from main visualizer)")
    print("  - training_analysis.png (NEW: convergence & error analysis)")


if __name__ == "__main__":
    main()
