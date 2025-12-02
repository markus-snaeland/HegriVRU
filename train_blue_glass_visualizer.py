#!/usr/bin/env python
"""
Blue Glass Ball Training Visualizer
====================================

Demonstrates the full pipeline:
  1. Wave Physics: Generate 1D Gaussian wave
  2. WDF: Compute Wigner Distribution (Phase Space)
  3. Ray Sampling: Extract discrete rays from WDF energy density (ASM bridge)
  4. Scene Setup: Light Blue Glass Sphere (IOR=1.5, λ=470nm)
  5. Training: Neural SIREN learns exact Snell refraction
  6. Visualization: 3D rays showing Input (Blue), Physics (Green), Neural Prediction (Red)

Output:
  - wdf_phase_space.png: WDF phase space and Angular Spectrum
  - training_3d_scene.png: 3D visualization of rays interacting with sphere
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
from src.primitives.csg_training_oracle import CSGTrainingOracle, RigidPose
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.manifold_engine.core.data_structures import WavePacket3D, AABB


def create_gaussian_wave(N: int = 512, fov: float = 100e-6, sigma: float = 10e-6, 
                         device: torch.device = None) -> tuple:
    """
    Create a 1D Gaussian wave profile.
    
    Args:
        N: Grid resolution
        fov: Field of view in meters
        sigma: Gaussian width
        device: Torch device
        
    Returns:
        (U, x_axis, dx): Complex field, spatial axis, grid spacing
    """
    if device is None:
        device = torch.device('cpu')
    
    dx = fov / N
    x = (torch.arange(N, device=device) - N//2) * dx
    
    # Gaussian envelope: exp(-x^2 / sigma^2)
    U = torch.exp(-x**2 / (sigma**2)).to(dtype=torch.complex64)
    
    return U, x, dx


def plot_wdf_phase_space(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor, 
                         wavelength: float = 0.47e-6, output_file: str = 'wdf_phase_space.png'):
    """
    Visualize WDF Phase Space and Angular Spectrum.
    
    Args:
        W: [N, N] Wigner distribution
        x_axis: [N] spatial coordinates
        k_axis: [N] momentum coordinates
        wavelength: Optical wavelength
        output_file: Output PNG path
    """
    print("[WDF Visualization] Plotting Phase Space...")
    
    W_cpu = W.cpu().numpy()
    x_cpu = x_axis.cpu().numpy() * 1e6  # Convert to microns
    k0 = 2 * np.pi / wavelength
    theta_cpu = np.arcsin(np.clip(k_axis.cpu().numpy() / k0, -1, 1)) * 180 / np.pi  # degrees
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- Left: Wigner Phase Space W(x, θ) ---
    ax = axes[0]
    extent = [x_cpu.min(), x_cpu.max(), theta_cpu.min(), theta_cpu.max()]
    
    # Use diverging colormap to show positive/negative interference
    limit = np.max(np.abs(W_cpu))
    im = ax.imshow(W_cpu.T, extent=extent, origin='lower', cmap='RdBu', 
                    vmin=-limit, vmax=limit, aspect='auto', interpolation='nearest')
    cbar = plt.colorbar(im, ax=ax, label='Wigner Density')
    
    ax.set_xlabel('Position (µm)', fontsize=11)
    ax.set_ylabel('Angle (degrees)', fontsize=11)
    ax.set_title('WDF Phase Space: W(x, θ)', fontsize=12, fontweight='bold')
    ax.set_ylim(-15, 15)
    ax.grid(True, alpha=0.3)
    
    # --- Right: Angular Spectrum (Far Field) ---
    ax = axes[1]
    I_theta = W.sum(dim=0).cpu().numpy()
    I_theta = np.clip(I_theta, a_min=0, a_max=None)  # Clamp negative (interference)
    I_theta_norm = I_theta / (I_theta.max() + 1e-10)
    
    ax.plot(theta_cpu, I_theta_norm, 'b-', linewidth=2, label='Angular Spectrum')
    ax.fill_between(theta_cpu, 0, I_theta_norm, alpha=0.3, color='blue')
    ax.set_xlabel('Angle (degrees)', fontsize=11)
    ax.set_ylabel('Normalized Intensity', fontsize=11)
    ax.set_title('Angular Spectrum (ASM Far Field)', fontsize=12, fontweight='bold')
    ax.set_xlim(-15, 15)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    fig.suptitle('Input Wave: Optical Physics Bridge (WDF → ASM)', 
                 fontsize=13, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close(fig)


def sample_rays_and_propagate(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor,
                              num_rays: int = 500, wavelength: float = 0.47e-6,
                              device: torch.device = None) -> tuple:
    """
    Sample rays from WDF and construct 3D ray bundle.
    
    Args:
        W: Wigner distribution
        x_axis, k_axis: Coordinate axes
        num_rays: Number of rays to sample
        wavelength: Optical wavelength
        device: Torch device
        
    Returns:
        (ray_origins, ray_directions, wavelengths_tensor): 3D ray bundle
    """
    print("[Ray Sampling] Extracting rays from WDF...")
    
    if device is None:
        device = torch.device('cpu')
    
    transformer = WignerTransformer(device=device)
    origins_x, directions_k = transformer.sample_rays_from_wigner(W, x_axis, k_axis, num_rays)
    
    # Construct 3D rays
    # Place rays at z = -2.0 (in front of sphere at origin)
    # x = sampled position, y = 0 (2D slice), z = -2.0
    ray_origins = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_origins[:, 0] = origins_x
    ray_origins[:, 1] = torch.zeros_like(origins_x)  # y = 0
    ray_origins[:, 2] = -2.0  # z = -2.0
    
    # Convert k-space direction to 3D direction
    # Paraxial approximation: kx = k0 * sin(θx), kz = k0 * cos(θx)
    k0 = 2 * np.pi / wavelength
    sin_theta = torch.clamp(directions_k / k0, -0.99, 0.99)
    cos_theta = torch.sqrt(1 - sin_theta**2)
    
    ray_dirs = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    ray_dirs[:, 0] = sin_theta
    ray_dirs[:, 1] = torch.zeros_like(sin_theta)
    ray_dirs[:, 2] = cos_theta
    
    # Normalize to ensure unit vectors
    norms = torch.norm(ray_dirs, dim=1, keepdim=True)
    ray_dirs = ray_dirs / (norms + 1e-8)
    
    wavelengths_tensor = torch.full((num_rays, 1), wavelength, device=device, dtype=torch.float32)
    
    print(f"  ✓ Sampled {num_rays} rays from WDF")
    print(f"    Position range X: [{origins_x.min().item()*1e6:.2f}, {origins_x.max().item()*1e6:.2f}] µm")
    print(f"    Direction range θ: [{(sin_theta*180/np.pi).min().item():.2f}, {(sin_theta*180/np.pi).max().item():.2f}]°")
    
    return ray_origins, ray_dirs, wavelengths_tensor


def train_neural_hologram_live(ray_origins: torch.Tensor, ray_dirs: torch.Tensor, 
                              wavelengths: torch.Tensor, gt_routing,
                              device: torch.device = None, epochs: int = 300) -> NeuralHologram3D:
    """
    Train a SIREN neural network with LIVE visualization of learning progress.
    
    Shows real-time comparison between neural predictions and oracle physics.
    """
    print("[Neural Training] Initializing SIREN with LIVE visualization...")
    
    if device is None:
        device = torch.device('cpu')
    
    model = NeuralHologram3D(hidden_dim=128, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print(f"  Model: {model}")
    print(f"  Optimizer: Adam (lr=2e-4)")
    print(f"  Scheduler: Cosine Annealing")
    
    # Setup live visualization
    plt.ion()  # Interactive mode
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle('LIVE Training: Neural vs Oracle Physics', fontsize=14, fontweight='bold')
    
    # Create subplots - make bottom-right 3D
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    axes = []
    axes.append(fig.add_subplot(gs[0, 0]))  # Loss curves (2D)
    axes.append(fig.add_subplot(gs[0, 1]))  # Direction vectors (2D)
    axes.append(fig.add_subplot(gs[1, 0]))  # Error distribution (2D)
    axes.append(fig.add_subplot(gs[1, 1], projection='3d'))  # Sphere hit points (3D)
    
    loss_history = []
    angle_errors = []
    
    print(f"\n[Training] {epochs} epochs with LIVE visualization...")
    start_time = time.time()
    
    # Sample subset for visualization (to avoid clutter)
    vis_subset = torch.arange(0, min(50, len(ray_origins)), device=device)
    subset_origins = ray_origins[vis_subset]
    subset_dirs = ray_dirs[vis_subset]
    subset_wavelengths = wavelengths[vis_subset]
    subset_gt = gt_routing.next_direction[vis_subset]
    subset_hit_mask = gt_routing.hit_mask[vis_subset].cpu().numpy().flatten()
    
    for epoch in range(epochs):
        model.train()
        
        # Forward pass
        pred_dir, pred_omega = model(ray_origins, ray_dirs, wavelengths)
        
        # Cosine similarity loss for direction
        cosine_sim = torch.nn.functional.cosine_similarity(pred_dir, gt_routing.next_direction, dim=1)
        dir_loss = (1 - cosine_sim).mean()
        
        # Optional: MSE on delta_omega
        omega_loss = ((pred_omega - gt_routing.delta_omega) ** 2).mean()
        
        # Combined loss
        total_loss = dir_loss + 0.1 * omega_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        
        loss_history.append(total_loss.item())
        
        # Compute angle errors for visualization
        cos_angle = torch.clamp(cosine_sim, -1, 1)
        angle_error_deg = torch.acos(cos_angle) * 180 / np.pi
        mean_angle_error = angle_error_deg.mean().item()
        angle_errors.append(mean_angle_error)
        
        # Update live visualization every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - start_time
            
            # Clear axes
            for ax in axes:
                ax.clear()
            
            # --- Top Left: Loss Curves ---
            ax = axes[0]
            ax.plot(loss_history, 'b-', linewidth=2, label='Total Loss')
            ax.plot(angle_errors, 'r-', linewidth=2, label='Mean Angular Error (°)')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss / Error')
            ax.set_title(f'Training Progress (Epoch {epoch+1}/{epochs})')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
            
            # --- Top Right: Current Neural Predictions vs Oracle ---
            ax = axes[1]
            
            # Get current predictions for subset
            with torch.no_grad():
                subset_pred, _ = model(subset_origins, subset_dirs, subset_wavelengths)
                subset_pred = subset_pred.cpu().numpy()
            
            subset_gt_np = subset_gt.cpu().numpy()
            
            # Plot direction vectors (x,z components for simplicity)
            for i in range(len(vis_subset)):
                if subset_hit_mask[i]:
                    # Oracle (ground truth) - GREEN
                    ax.arrow(0, 0, subset_gt_np[i, 0], subset_gt_np[i, 2], 
                            head_width=0.02, head_length=0.05, fc='green', ec='green', 
                            alpha=0.7, label='Oracle' if i == 0 else '')
                    
                    # Neural prediction - RED
                    ax.arrow(0, 0, subset_pred[i, 0], subset_pred[i, 2], 
                            head_width=0.02, head_length=0.05, fc='red', ec='red', 
                            alpha=0.7, label='Neural' if i == 0 else '')
            
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_xlabel('X Direction')
            ax.set_ylabel('Z Direction')
            ax.set_title('Direction Vectors: Neural vs Oracle')
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_aspect('equal')
            
            # --- Bottom Left: Angular Error Distribution ---
            ax = axes[2]
            angle_errors_np = np.array(angle_errors)
            ax.hist(angle_errors_np, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax.axvline(mean_angle_error, color='red', linestyle='--', linewidth=2, 
                      label=f'Current Mean: {mean_angle_error:.3f}°')
            ax.set_xlabel('Angular Error (degrees)')
            ax.set_ylabel('Count')
            ax.set_title('Angular Error Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            
            # --- Bottom Right: Sphere Hit Points ---
            ax = axes[3]
            
            # Plot sphere surface
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v))
            y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v))
            z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v))
            
            # Plot wireframe sphere
            ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.3, linewidth=0.5)
            
            # Plot actual hit points on sphere surface
            # Calculate intersection points for all rays
            sphere_center = np.array([0.0, 0.0, 0.0])
            sphere_radius = 1.0
            
            # Get ray data
            ray_origins_np = ray_origins.cpu().numpy()
            ray_dirs_np = ray_dirs.cpu().numpy()
            hit_mask_np = gt_routing.hit_mask.cpu().numpy().flatten()
            
            # Calculate hit points for rays that hit
            hit_points = []
            for i in range(len(ray_origins_np)):
                if hit_mask_np[i]:
                    # Ray-sphere intersection calculation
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
            
            hit_points = np.array(hit_points)
            
            if len(hit_points) > 0:
                # Plot hit points on sphere
                ax.scatter(hit_points[:, 0], hit_points[:, 1], hit_points[:, 2], 
                          c='orange', s=20, alpha=0.8, label='Training Hit Points')
                
                # Add a few example rays showing path to hit points
                for i in range(min(10, len(hit_points))):
                    hit_p = hit_points[i]
                    ray_start = ray_origins_np[i]
                    
                    # Plot ray from origin to hit point
                    ax.plot([ray_start[0], hit_p[0]], 
                           [ray_start[1], hit_p[1]], 
                           [ray_start[2], hit_p[2]], 
                           color='blue', alpha=0.3, linewidth=1)
            
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_zlim(-1.2, 1.2)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Hit Points on Sphere Surface\n({len(hit_points)} training points)')
            ax.legend()
            ax.set_aspect('equal')
            ax.view_init(elev=20, azim=45)
            
            plt.tight_layout()
            plt.pause(0.1)  # Brief pause to update display
            
            print(f"  Epoch {epoch+1:4d}/{epochs} | Loss: {total_loss.item():.6f} | "
                  f"Mean Error: {mean_angle_error:.3f}° | Time: {elapsed:.1f}s")
    
    plt.ioff()  # Turn off interactive mode
    plt.close(fig)
    
    total_time = time.time() - start_time
    print(f"✓ Training complete in {total_time:.1f}s\n")
    
    return model, loss_history


def visualize_3d_rays(ray_origins: torch.Tensor, ray_dirs: torch.Tensor,
                      gt_routing, pred_model,
                      output_file: str = 'training_3d_scene.png'):
    """
    Create 3D visualization showing input rays, physics output, and neural prediction.
    
    Args:
        ray_origins: [N, 3] ray origins
        ray_dirs: [N, 3] input directions
        gt_routing: Ground truth routing from oracle
        pred_model: Trained neural model
        output_file: Output PNG path
    """
    print("[3D Visualization] Rendering scene...")
    
    device = ray_origins.device
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # --- Plot Sphere (Light Blue Glass) with Hit Points ---
    # Wireframe sphere at origin, radius=1.0
    u = np.linspace(0, 2 * np.pi, 25)
    v = np.linspace(0, np.pi, 25)
    x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v))
    y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v))
    z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v))
    
    ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.4, linewidth=1.5)
    
    # Add a semi-transparent surface for glass appearance
    ax.plot_surface(x_sphere, y_sphere, z_sphere, color='lightblue', alpha=0.2)
    
    # Calculate and plot actual hit points on sphere surface
    sphere_center = np.array([0.0, 0.0, 0.0])
    sphere_radius = 1.0
    
    ray_origins_np = ray_origins.cpu().numpy()
    ray_dirs_np = ray_dirs.cpu().numpy()
    hit_mask_np = gt_routing.hit_mask.cpu().numpy().flatten()
    
    hit_points = []
    for i in range(len(ray_origins_np)):
        if hit_mask_np[i]:
            # Ray-sphere intersection calculation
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
    
    hit_points = np.array(hit_points)
    
    if len(hit_points) > 0:
        # Plot hit points as bright markers on sphere surface
        ax.scatter(hit_points[:, 0], hit_points[:, 1], hit_points[:, 2], 
                  c='red', s=30, alpha=0.9, marker='o', label=f'Hit Points ({len(hit_points)})')
        
        print(f"  ✓ Visualizing {len(hit_points)} actual hit points on sphere surface")
    
    # --- Plot Rays (Subset for clarity) ---
    subset_indices = torch.arange(0, min(100, len(ray_origins)), device=device)
    
    o_cpu = ray_origins[subset_indices].cpu().numpy()
    d_in_cpu = ray_dirs[subset_indices].cpu().numpy()
    
    # Get predictions
    pred_dir, pred_omega = pred_model(ray_origins[subset_indices], 
                                      ray_dirs[subset_indices],
                                      torch.full((len(subset_indices), 1), 0.47e-6, device=device))
    d_out_gt = gt_routing.next_direction[subset_indices].cpu().detach().numpy()
    d_out_pred = pred_dir.cpu().detach().numpy()
    hit_mask = gt_routing.hit_mask[subset_indices].cpu().numpy().flatten()
    
    # Ray length for visualization
    ray_length_in = 2.0  # Distance to sphere
    ray_length_out = 1.5  # Distance after hitting
    
    for i in range(len(subset_indices)):
        # --- Input Ray (BLUE) ---
        p_start = o_cpu[i]
        p_end_in = p_start + d_in_cpu[i] * ray_length_in
        ax.plot([p_start[0], p_end_in[0]], 
                [p_start[1], p_end_in[1]], 
                [p_start[2], p_end_in[2]], 
                color='dodgerblue', alpha=0.4, linewidth=1.2, label='Input Ray' if i == 0 else '')
        
        # Mark ray starting point
        ax.scatter(*p_start, color='blue', s=10, alpha=0.5)
        
        if hit_mask[i]:
            # Approximate hit point (on sphere surface)
            # Simple approximation: first intersection along ray
            # For visualization, we'll use a heuristic
            hit_p = p_start + d_in_cpu[i] * ray_length_in
            
            # --- Ground Truth Output (GREEN) ---
            p_end_gt = hit_p + d_out_gt[i] * ray_length_out
            ax.plot([hit_p[0], p_end_gt[0]], 
                    [hit_p[1], p_end_gt[1]], 
                    [hit_p[2], p_end_gt[2]], 
                    color='limegreen', alpha=0.7, linewidth=2.0, 
                    label='Physics Output' if i == 0 else '')
            
            # --- Neural Prediction (RED DASHED) ---
            p_end_pred = hit_p + d_out_pred[i] * ray_length_out
            ax.plot([hit_p[0], p_end_pred[0]], 
                    [hit_p[1], p_end_pred[1]], 
                    [hit_p[2], p_end_pred[2]], 
                    color='red', linestyle='--', alpha=0.8, linewidth=2.0,
                    label='Neural Prediction' if i == 0 else '')
            
            # Mark hit point
            ax.scatter(*hit_p, color='orange', s=8, alpha=0.6)
    
    # --- Labels & Styling ---
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_zlabel('Z (m)', fontsize=11)
    ax.set_title('Blue Glass Ball Training Visualization\n' +
                 'Input Wave → Ray Bundle → Physics → Neural Prediction',
                 fontsize=13, fontweight='bold')
    
    # Set view angle
    ax.view_init(elev=20, azim=45)
    
    # Add legend
    ax.legend(loc='upper right', fontsize=10)
    
    # Set axis limits
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_zlim(-3, 2)
    
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}\n")
    plt.close(fig)


def main():
    """Main entry point."""
    print("=" * 70)
    print("  BLUE GLASS BALL TRAINING VISUALIZER")
    print("=" * 70)
    print()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # --- 1. Create Input Wave (Gaussian) ---
    print("[Step 1] Creating Input Wave...")
    U, x_axis, dx = create_gaussian_wave(N=512, fov=100e-6, sigma=10e-6, device=device)
    print(f"  ✓ Wave shape: {U.shape}")
    print(f"  ✓ Wavelength: 470 nm (Blue)\n")
    
    # --- 2. Compute WDF ---
    print("[Step 2] Computing Wigner Distribution Function (WDF)...")
    wavelength = 0.47e-6  # 470 nm (blue)
    transformer = WignerTransformer(device=device)
    dx_val = dx.item() if isinstance(dx, torch.Tensor) else dx
    W, x_axis_wdf, k_axis = transformer.compute_wigner_1d(U, dx_val)
    print(f"  ✓ WDF shape: {W.shape}")
    print(f"  ✓ Phase space: Position × Angle (Momentum)\n")
    
    # Plot WDF phase space
    plot_wdf_phase_space(W, x_axis_wdf, k_axis, wavelength=wavelength)
    
    # --- 3. Sample Rays from WDF ---
    ray_origins, ray_dirs, wavelengths = sample_rays_and_propagate(
        W, x_axis_wdf, k_axis, num_rays=500, wavelength=wavelength, device=device
    )
    print()
    
    # --- 4. Setup Scene: Blue Glass Sphere ---
    print("[Step 3] Setting up Blue Glass Sphere (IOR=1.5) via CSG oracle...")

    # Primitive lives in CSG-local space (center at origin)
    sphere_local = AnalyticSphere3D(
        center=[0.0, 0.0, 0.0],
        radius=1.0,
        ior=1.5,
        device=device
    )

    # CSG node holds the (rigid) world-space pose; here identity
    oracle_pose = RigidPose.identity(device=device)
    sphere = CSGTrainingOracle(root=sphere_local, pose=oracle_pose, device=device)
    print(f"  ✓ CSGTrainingOracle(root=AnalyticSphere3D, pose=identity)\n")
    
    # --- 5. Create Wave Packet & Query Oracle ---
    print("[Step 4] Querying Oracle (Exact Physics)...")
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
    
    gt_routing = sphere.query_manifold(wp, lod_budget=torch.ones(len(ray_origins), device=device))
    print(f"  ✓ Hits: {gt_routing.hit_mask.sum().item()} / {len(ray_origins)} rays")
    print()
    
    # --- 6. Train Neural Hologram with LIVE Visualization ---
    model, loss_history = train_neural_hologram_live(
        ray_origins, ray_dirs, wavelengths, gt_routing,
        device=device, epochs=300
    )
    
    # --- 7. Visualize Results ---
    print("[Step 5] Creating 3D Visualization...")
    visualize_3d_rays(ray_origins, ray_dirs, gt_routing, model)
    
    print("=" * 70)
    print("  VISUALIZATION COMPLETE")
    print("=" * 70)
    print()
    print("Output files:")
    print("  1. wdf_phase_space.png   - WDF phase space and Angular Spectrum")
    print("  2. training_3d_scene.png - 3D rays: Input (Blue) / Physics (Green) / Neural (Red)")
    print()


if __name__ == "__main__":
    main()
