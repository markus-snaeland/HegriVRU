#!/usr/bin/env python
"""
Blue Glass Ball Training Visualizer - VOLUME TRANSFER VERSION
=============================================================

Trains a Neural Ray Transfer Field (NRTF) that learns the full volume transmission:
Entry Ray (Pos, Dir) -> Exit Ray (Pos, Dir, Divergence)

This addresses the user's requirement:
"Train the actual output point somewhere else on the shape"

Key Features:
- Uses `NeuralRayTransfer3D` (7D output: Exit Pos + Exit Dir + Omega)
- Uses `sphere.trace_volume()` for ground truth (Entry -> Internal -> Exit)
- Visualizes the full light path through the glass
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path
import time

# Add project root to path
sys.path.insert(0, str(Path.cwd()))

from src.physics.wigner import WignerTransformer
from src.primitives.analytic_3d import AnalyticSphere3D
from src.manifold_engine.distillery.neural_hologram import NeuralRayTransfer3D
from src.manifold_engine.core.data_structures import WavePacket3D, AABB


def create_gaussian_wave(N: int = 512, fov: float = 100e-6, sigma: float = 10e-6,
                         device: torch.device = None) -> tuple:
    """Create a 1D Gaussian wave profile."""
    if device is None:
        device = torch.device('cpu')

    dx = fov / N
    x = (torch.arange(N, device=device) - N//2) * dx

    # Gaussian envelope: exp(-x^2 / sigma^2)
    U = torch.exp(-x**2 / (sigma**2)).to(dtype=torch.complex64)

    return U, x, dx


def sample_rays_and_propagate(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor,
                              num_rays: int = 500, wavelength: float = 0.47e-6,
                              device: torch.device = None, verbose: bool = True) -> tuple:
    """Sample rays from WDF and construct 3D ray bundle."""
    if verbose:
        print("[Ray Sampling] Extracting rays from WDF...")

    if device is None:
        device = torch.device('cpu')

    transformer = WignerTransformer(device=device)
    origins_x, directions_k = transformer.sample_rays_from_wigner(W, x_axis, k_axis, num_rays)

    # Construct 3D rays
    # Place rays at z = -2.0 (in front of sphere at origin)
    ray_origins = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_origins[:, 0] = origins_x
    ray_origins[:, 1] = torch.zeros_like(origins_x)  # y = 0
    ray_origins[:, 2] = -2.0  # z = -2.0

    # Convert k-space direction to 3D direction
    k0 = 2 * np.pi / wavelength
    sin_theta = torch.clamp(directions_k / k0, -0.99, 0.99)
    cos_theta = torch.sqrt(1 - sin_theta**2)

    ray_dirs = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_dirs[:, 0] = sin_theta
    ray_dirs[:, 1] = torch.zeros_like(sin_theta)
    ray_dirs[:, 2] = cos_theta

    # Normalize
    norms = torch.norm(ray_dirs, dim=1, keepdim=True)
    ray_dirs = ray_dirs / (norms + 1e-8)

    wavelengths_tensor = torch.full((num_rays, 1), wavelength, device=device, dtype=torch.float32)

    if verbose:
        print(f"  ✓ Sampled {num_rays} rays from WDF")

    return ray_origins, ray_dirs, wavelengths_tensor


def train_volume_transfer_live(W: torch.Tensor, x_axis_wdf: torch.Tensor, k_axis: torch.Tensor,
                              sphere: AnalyticSphere3D,
                              val_origins: torch.Tensor, val_dirs: torch.Tensor,
                              val_wavelengths: torch.Tensor, val_gt_exit_pos: torch.Tensor,
                              val_gt_exit_dir: torch.Tensor, val_gt_mask: torch.Tensor,
                              device: torch.device = None, epochs: int = 300) -> NeuralRayTransfer3D:
    """
    Train a Neural Ray Transfer Field (NRTF) with LIVE visualization.
    Learns: Entry Ray -> Exit Ray (Position, Direction, Divergence)
    """
    print("[Neural Training] Initializing Neural Ray Transfer Field (NRTF)...")

    if device is None:
        device = torch.device('cpu')

    # Initialize the new 7D output model
    model = NeuralRayTransfer3D(hidden_dim=128, num_layers=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print(f"  Model: {model}")
    print(f"  Optimizer: Adam (lr=1e-3)")
    print(f"  Training Mode: Volume Transfer (Entry -> Exit)")

    # Setup live visualization
    plt.ion()
    fig = plt.figure(figsize=(18, 10))
    
    # Grid layout
    gs = fig.add_gridspec(2, 3)
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_3d = fig.add_subplot(gs[0:, 1:], projection='3d')
    ax_vec = fig.add_subplot(gs[1, 0])

    loss_history = []
    pos_errors = []
    dir_errors = []

    print(f"\n[Training] {epochs} epochs with LIVE visualization...")
    start_time = time.time()

    # Visualization subset (fixed validation set)
    vis_subset = torch.arange(0, min(20, len(val_origins)), device=device)
    subset_origins = val_origins[vis_subset]
    subset_dirs = val_dirs[vis_subset]
    subset_wavelengths = val_wavelengths[vis_subset]
    
    # Filter validation subset to only include rays that actually hit/exit
    valid_vis_mask = val_gt_mask[vis_subset].bool()
    subset_origins = subset_origins[valid_vis_mask]
    subset_dirs = subset_dirs[valid_vis_mask]
    subset_wavelengths = subset_wavelengths[valid_vis_mask]
    subset_gt_exit_pos = val_gt_exit_pos[vis_subset][valid_vis_mask]
    subset_gt_exit_dir = val_gt_exit_dir[vis_subset][valid_vis_mask]

    for epoch in range(epochs):
        # --- DYNAMIC SAMPLING ---
        ray_origins, ray_dirs, wavelengths = sample_rays_and_propagate(
            W, x_axis_wdf, k_axis, num_rays=500, wavelength=0.47e-6, device=device, verbose=False
        )

        # --- ORACLE PHYSICS (VOLUME TRACE) ---
        wp = WavePacket3D(
            origins=ray_origins,
            directions=ray_dirs,
            spread_omega=torch.zeros(len(ray_origins), 1, device=device),
            wavelengths=wavelengths,
            optical_depth=torch.zeros(len(ray_origins), 1, device=device),
            phase=torch.zeros(len(ray_origins), 1, device=device),
            amplitude=torch.ones(len(ray_origins), 1, device=device),
            coherence_mask=torch.ones(len(ray_origins), 1, device=device),
            lumen_accum=torch.ones(len(ray_origins), 1, device=device),
            lumen_threshold=0.01,
            device=device
        )
        
        # Use trace_volume instead of query_manifold
        gt_exit_pos, gt_exit_dir, gt_mask = sphere.trace_volume(wp)
        
        # Filter for valid rays (those that hit and exited)
        valid_mask = gt_mask.bool()
        if valid_mask.sum() == 0:
            continue # Skip empty batches

        train_origins = ray_origins[valid_mask]
        train_dirs = ray_dirs[valid_mask]
        train_wavelengths = wavelengths[valid_mask]
        
        target_exit_pos = gt_exit_pos[valid_mask]
        target_exit_dir = gt_exit_dir[valid_mask]

        model.train()

        # Forward pass (predicts Exit Pos, Exit Dir, Omega)
        pred_exit_pos, pred_exit_dir, pred_omega = model(train_origins, train_dirs, train_wavelengths)

        # --- LOSS FUNCTION ---
        # 1. Position Loss (MSE)
        pos_loss = torch.nn.functional.mse_loss(pred_exit_pos, target_exit_pos)
        
        # 2. Direction Loss (Cosine Distance)
        cosine_sim = torch.nn.functional.cosine_similarity(pred_exit_dir, target_exit_dir, dim=1)
        dir_loss = (1 - cosine_sim).mean()
        
        # 3. Divergence Regularization (keep it small/positive for now)
        omega_loss = torch.mean(pred_omega**2) * 0.01

        # Combined loss
        # Scale position loss to be comparable to direction loss (meters vs unit vector)
        # Position errors are small (~0.1), direction errors are small (~0.1)
        total_loss = pos_loss * 10.0 + dir_loss + omega_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        loss_history.append(total_loss.item())

        # Validation Metrics
        with torch.no_grad():
            # Filter validation set
            val_valid_mask = val_gt_mask.bool()
            v_origins = val_origins[val_valid_mask]
            v_dirs = val_dirs[val_valid_mask]
            v_waves = val_wavelengths[val_valid_mask]
            v_target_pos = val_gt_exit_pos[val_valid_mask]
            v_target_dir = val_gt_exit_dir[val_valid_mask]
            
            v_pred_pos, v_pred_dir, _ = model(v_origins, v_dirs, v_waves)
            
            # Position Error (Euclidean distance)
            v_pos_err = torch.norm(v_pred_pos - v_target_pos, dim=1).mean().item()
            pos_errors.append(v_pos_err)
            
            # Direction Error (Degrees)
            v_cos = torch.nn.functional.cosine_similarity(v_pred_dir, v_target_dir, dim=1)
            v_ang_err = torch.acos(torch.clamp(v_cos, -1, 1)) * 180 / np.pi
            v_dir_err = v_ang_err.mean().item()
            dir_errors.append(v_dir_err)

        # Update live visualization every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - start_time

            # --- 1. Loss Curves ---
            ax_loss.clear()
            ax_loss.plot(loss_history, 'b-', label='Total Loss')
            ax_loss.set_xlabel('Epoch')
            ax_loss.set_ylabel('Loss')
            ax_loss.set_title(f'Training Progress (Epoch {epoch+1})')
            ax_loss.set_yscale('log')
            ax_loss.grid(True, alpha=0.3)
            
            # Twin axis for errors
            ax2 = ax_loss.twinx()
            ax2.plot(pos_errors, 'g--', label='Pos Error (m)')
            ax2.plot(dir_errors, 'r--', label='Dir Error (°)')
            ax2.set_ylabel('Error Metrics')
            ax2.legend(loc='upper right')

            # --- 2. 3D Scene Visualization ---
            ax_3d.clear()
            
            # Plot Sphere
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_s = np.outer(np.cos(u), np.sin(v))
            y_s = np.outer(np.sin(u), np.sin(v))
            z_s = np.outer(np.ones(np.size(u)), np.cos(v))
            ax_3d.plot_wireframe(x_s, y_s, z_s, color='cyan', alpha=0.1)
            
            # Plot Rays (Subset)
            if len(subset_origins) > 0:
                # Get predictions for subset
                with torch.no_grad():
                    sub_pred_pos, sub_pred_dir, _ = model(subset_origins, subset_dirs, subset_wavelengths)
                
                # Convert to numpy
                s_orig = subset_origins.cpu().numpy()
                s_dir = subset_dirs.cpu().numpy()
                s_gt_pos = subset_gt_exit_pos.cpu().numpy()
                s_gt_dir = subset_gt_exit_dir.cpu().numpy()
                s_pred_pos = sub_pred_pos.cpu().numpy()
                s_pred_dir = sub_pred_dir.cpu().numpy()
                
                # Plot rays
                for i in range(len(s_orig)):
                    # Entry Ray (Blue)
                    # We don't know exact entry point here without re-tracing, 
                    # but we can draw from origin to sphere surface approx
                    # Or just draw a segment
                    p_start = s_orig[i]
                    p_end_approx = p_start + s_dir[i] * 2.0 # Approx hit
                    
                    # Draw Input Ray
                    ax_3d.plot([p_start[0], p_end_approx[0]], 
                              [p_start[1], p_end_approx[1]], 
                              [p_start[2], p_end_approx[2]], 
                              color='blue', alpha=0.3, linewidth=1)
                    
                    # Draw GT Exit Ray (Green)
                    p_exit_gt = s_gt_pos[i]
                    p_exit_end_gt = p_exit_gt + s_gt_dir[i] * 1.0
                    ax_3d.scatter(*p_exit_gt, color='green', s=20, marker='o')
                    ax_3d.plot([p_exit_gt[0], p_exit_end_gt[0]],
                              [p_exit_gt[1], p_exit_end_gt[1]],
                              [p_exit_gt[2], p_exit_end_gt[2]],
                              color='green', alpha=0.6, linewidth=2)
                    
                    # Draw Predicted Exit Ray (Red Dashed)
                    p_exit_pred = s_pred_pos[i]
                    p_exit_end_pred = p_exit_pred + s_pred_dir[i] * 1.0
                    ax_3d.scatter(*p_exit_pred, color='red', s=20, marker='x')
                    ax_3d.plot([p_exit_pred[0], p_exit_end_pred[0]],
                              [p_exit_pred[1], p_exit_end_pred[1]],
                              [p_exit_pred[2], p_exit_end_pred[2]],
                              color='red', linestyle='--', alpha=0.6, linewidth=2)
                    
                    # Draw "Internal" Path (GT) - Connect approx entry to GT exit
                    # This is approximate visualization
                    ax_3d.plot([p_end_approx[0], p_exit_gt[0]],
                              [p_end_approx[1], p_exit_gt[1]],
                              [p_end_approx[2], p_exit_gt[2]],
                              color='green', linestyle=':', alpha=0.3)

            ax_3d.set_title(f'Volume Transfer (Epoch {epoch+1})\nGreen=Physics, Red=Neural')
            ax_3d.set_xlim(-2, 2)
            ax_3d.set_ylim(-2, 2)
            ax_3d.set_zlim(-2, 2)
            ax_3d.set_xlabel('X')
            ax_3d.set_ylabel('Y')
            ax_3d.set_zlabel('Z')
            ax_3d.view_init(elev=20, azim=45)

            # --- 3. Vector Error Text ---
            ax_vec.clear()
            ax_vec.axis('off')
            info_text = f"""
TRAINING METRICS (Epoch {epoch+1})
--------------------------------
Total Loss:      {total_loss.item():.6f}
Pos Error (Val): {v_pos_err:.4f} m
Dir Error (Val): {v_dir_err:.2f}°

MODEL OUTPUTS (Example Ray):
GT Exit Pos:   [{s_gt_pos[0][0]:.3f}, {s_gt_pos[0][1]:.3f}, {s_gt_pos[0][2]:.3f}]
Pred Exit Pos: [{s_pred_pos[0][0]:.3f}, {s_pred_pos[0][1]:.3f}, {s_pred_pos[0][2]:.3f}]

GT Exit Dir:   [{s_gt_dir[0][0]:.3f}, {s_gt_dir[0][1]:.3f}, {s_gt_dir[0][2]:.3f}]
Pred Exit Dir: [{s_pred_dir[0][0]:.3f}, {s_pred_dir[0][1]:.3f}, {s_pred_dir[0][2]:.3f}]
"""
            ax_vec.text(0.05, 0.95, info_text, transform=ax_vec.transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')

            plt.tight_layout()
            plt.pause(0.05)

            print(f"  Epoch {epoch+1:4d}/{epochs} | Loss: {total_loss.item():.6f} | "
                  f"Pos Err: {v_pos_err:.4f}m | Dir Err: {v_dir_err:.2f}°")

    plt.ioff()
    plt.close(fig)
    
    total_time = time.time() - start_time
    print(f"✓ Training complete in {total_time:.1f}s\n")
    
    return model


def main():
    """Main entry point."""
    print("=" * 80)
    print("  BLUE GLASS BALL - VOLUME TRANSFER TRAINING")
    print("=" * 80)
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # --- 1. Create Input Wave ---
    print("[Step 1] Creating Input Wave...")
    U, x_axis, dx = create_gaussian_wave(N=512, fov=100e-6, sigma=10e-6, device=device)
    
    # --- 2. Compute WDF ---
    print("[Step 2] Computing Wigner Distribution Function (WDF)...")
    wavelength = 0.47e-6
    transformer = WignerTransformer(device=device)
    dx_val = dx.item() if isinstance(dx, torch.Tensor) else dx
    W, x_axis_wdf, k_axis = transformer.compute_wigner_1d(U, dx_val)

    # --- 3. Setup Scene ---
    print("[Step 3] Setting up Blue Glass Sphere (IOR=1.5)...")
    sphere = AnalyticSphere3D(
        center=[0.0, 0.0, 0.0],
        radius=1.0,
        ior=1.5,
        device=device
    )

    # --- 4. Create Validation Set ---
    print("[Step 4] Creating Validation Set (Volume Trace)...")
    val_origins, val_dirs, val_wavelengths = sample_rays_and_propagate(
        W, x_axis_wdf, k_axis, num_rays=500, wavelength=wavelength, device=device
    )
    
    val_wp = WavePacket3D(
        origins=val_origins,
        directions=val_dirs,
        spread_omega=torch.zeros(len(val_origins), 1, device=device),
        wavelengths=val_wavelengths,
        optical_depth=torch.zeros(len(val_origins), 1, device=device),
        phase=torch.zeros(len(val_origins), 1, device=device),
        amplitude=torch.ones(len(val_origins), 1, device=device),
        coherence_mask=torch.ones(len(val_origins), 1, device=device),
        lumen_accum=torch.ones(len(val_origins), 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    # Use trace_volume for validation ground truth
    val_gt_exit_pos, val_gt_exit_dir, val_gt_mask = sphere.trace_volume(val_wp)
    
    print(f"  ✓ Validation Rays: {len(val_origins)}")
    print(f"  ✓ Successful Exits: {val_gt_mask.sum().item()}")
    print()

    # --- 5. Train Neural Ray Transfer Field ---
    model = train_volume_transfer_live(
        W, x_axis_wdf, k_axis, sphere,
        val_origins, val_dirs, val_wavelengths, 
        val_gt_exit_pos, val_gt_exit_dir, val_gt_mask,
        device=device, epochs=300
    )

    print("=" * 80)
    print("  TRAINING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
