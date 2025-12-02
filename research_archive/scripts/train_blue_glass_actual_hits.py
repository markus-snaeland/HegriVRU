#!/usr/bin/env python
"""
Blue Glass Ball Training Visualizer - ACTUAL HIT POINTS VERSION
=================================================================

Shows the REAL training data: actual intersection points on sphere surface,
refraction vs reflection counts, and refraction angles.

This addresses the user's concerns:
- Shows actual positions where rays hit the glass ball
- Counts refracted vs reflected rays
- Shows refraction angles (max, mean, distribution)
- Proves rays are actually entering the glass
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
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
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


def plot_wdf_phase_space(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor,
                         wavelength: float = 0.47e-6, output_file: str = 'wdf_phase_space.png'):
    """Visualize WDF Phase Space and Angular Spectrum."""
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

    if verbose:
        print(f"  ✓ Sampled {num_rays} rays from WDF")
        print(f"    Position range X: [{origins_x.min().item()*1e6:.2f}, {origins_x.max().item()*1e6:.2f}] µm")
        print(f"    Direction range θ: [{(sin_theta*180/np.pi).min().item():.2f}, {(sin_theta*180/np.pi).max().item():.2f}]°")

    return ray_origins, ray_dirs, wavelengths_tensor


def calculate_reflection_refraction_directions(ray_origins: torch.Tensor, ray_dirs: torch.Tensor,
                                               gt_routing, sphere_radius: float = 1.0) -> dict:
    """
    Calculate both reflection and refraction directions for rays hitting the sphere.

    Returns both possible output directions for each input ray, enabling 1-to-N training.
    """
    sphere_center = np.array([0.0, 0.0, 0.0])
    n1, n2 = 1.0, 1.5  # Air to glass

    ray_origins_np = ray_origins.cpu().numpy()
    ray_dirs_np = ray_dirs.cpu().numpy()
    hit_mask_np = gt_routing.hit_mask.cpu().numpy().flatten()

    num_rays = len(ray_origins_np)
    reflection_dirs = np.zeros((num_rays, 3))
    refraction_dirs = np.zeros((num_rays, 3))
    reflection_valid = np.zeros(num_rays, dtype=bool)
    refraction_valid = np.zeros(num_rays, dtype=bool)

    for i in range(num_rays):
        if hit_mask_np[i]:
            # Ray-sphere intersection to find hit point and normal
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

                    # Normal vector at hit point (pointing outward)
                    normal = hit_point / sphere_radius

                    # Incident ray direction (normalized)
                    incident = d / np.linalg.norm(d)

                    # --- REFLECTION CALCULATION ---
                    # R = I - 2(I·N)N
                    cos_incident = np.dot(incident, normal)
                    reflection_dir = incident - 2 * cos_incident * normal
                    reflection_dirs[i] = reflection_dir / np.linalg.norm(reflection_dir)
                    reflection_valid[i] = True

                    # --- REFRACTION CALCULATION ---
                    # Snell's law: n1 * sin(θ1) = n2 * sin(θ2)
                    # Refracted direction calculation
                    eta = n1 / n2  # Relative index of refraction

                    # For refraction, we need to handle the case where ray is coming from inside
                    # But for now, assume all rays are coming from outside (air to glass)
                    cos_theta1 = -cos_incident  # cos of angle between incident and normal

                    if cos_theta1 >= 0:  # Ray is coming from outside
                        sin_theta1 = np.sqrt(1 - cos_theta1**2)
                        sin_theta2 = eta * sin_theta1

                        if sin_theta2 <= 1.0:  # No total internal reflection
                            cos_theta2 = np.sqrt(1 - sin_theta2**2)

                            # Refracted direction: η * I + (η * cosθ1 - cosθ2) * N
                            refracted_dir = eta * incident + (eta * cos_theta1 - cos_theta2) * normal
                            refraction_dirs[i] = refracted_dir / np.linalg.norm(refracted_dir)
                            refraction_valid[i] = True

    return {
        'reflection_directions': torch.tensor(reflection_dirs, device=ray_origins.device, dtype=ray_origins.dtype),
        'refraction_directions': torch.tensor(refraction_dirs, device=ray_origins.device, dtype=ray_origins.dtype),
        'reflection_valid': torch.tensor(reflection_valid, device=ray_origins.device, dtype=torch.bool),
        'refraction_valid': torch.tensor(refraction_valid, device=ray_origins.device, dtype=torch.bool),
        'total_rays': num_rays,
        'reflection_count': reflection_valid.sum().item(),
        'refraction_count': refraction_valid.sum().item()
    }


def calculate_hit_points_and_angles(ray_origins: torch.Tensor, ray_dirs: torch.Tensor,
                                   gt_routing, sphere_radius: float = 1.0) -> dict:
    """
    Calculate actual hit points on sphere surface and refraction angles.

    Returns detailed statistics about ray-sphere interactions.
    """
    sphere_center = np.array([0.0, 0.0, 0.0])

    ray_origins_np = ray_origins.cpu().numpy()
    ray_dirs_np = ray_dirs.cpu().numpy()
    hit_mask_np = gt_routing.hit_mask.cpu().numpy().flatten()

    hit_points = []
    refraction_angles = []
    reflection_count = 0
    refraction_count = 0
    total_rays = len(ray_origins_np)

    for i in range(total_rays):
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

                    # Calculate refraction angle using Snell's law
                    # Normal vector at hit point
                    normal = hit_point / sphere_radius

                    # Incident angle (angle between incident ray and normal)
                    cos_incident = -np.dot(d, normal)  # Negative because ray is coming toward surface
                    incident_angle = np.arccos(np.clip(cos_incident, -1, 1))

                    # Refraction angle using Snell's law: n1 * sin(θ1) = n2 * sin(θ2)
                    # n1 = 1.0 (air), n2 = 1.5 (glass)
                    n1, n2 = 1.0, 1.5
                    sin_refracted = (n1 / n2) * np.sin(incident_angle)

                    if sin_refracted <= 1.0:  # Total internal reflection check
                        refracted_angle = np.arcsin(sin_refracted)
                        refraction_angles.append(np.degrees(refracted_angle))
                        refraction_count += 1
                    else:
                        reflection_count += 1

    hit_points = np.array(hit_points) if len(hit_points) > 0 else np.array([])
    refraction_angles = np.array(refraction_angles) if len(refraction_angles) > 0 else np.array([])

    stats = {
        'total_rays': total_rays,
        'hit_points': hit_points,
        'refraction_angles': refraction_angles,
        'refraction_count': refraction_count,
        'reflection_count': reflection_count,
        'hit_count': len(hit_points),
        'max_refraction_angle': refraction_angles.max() if len(refraction_angles) > 0 else 0,
        'mean_refraction_angle': refraction_angles.mean() if len(refraction_angles) > 0 else 0,
        'min_refraction_angle': refraction_angles.min() if len(refraction_angles) > 0 else 0
    }

    return stats


def train_neural_hologram_live(W: torch.Tensor, x_axis_wdf: torch.Tensor, k_axis: torch.Tensor,
                              sphere: AnalyticSphere3D,
                              val_origins: torch.Tensor, val_dirs: torch.Tensor,
                              val_wavelengths: torch.Tensor, val_gt,
                              device: torch.device = None, epochs: int = 300) -> NeuralHologram3D:
    """
    Train a SIREN neural network with LIVE visualization and DYNAMIC SAMPLING.
    
    Features:
    - Dynamic Ray Sampling: New rays every epoch (avoids overfitting)
    - Stochastic Multi-Path Training: Randomly trains on Reflection OR Refraction
      to teach 1-to-N mapping without averaging.
    """
    print("[Neural Training] Initializing SIREN with LIVE visualization...")

    if device is None:
        device = torch.device('cpu')

    model = NeuralHologram3D(hidden_dim=128, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)  # 10x learning rate
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print(f"  Model: {model}")
    print(f"  Optimizer: Adam (lr=2e-3)")
    print(f"  Training Mode: Dynamic Sampling + Stochastic Multi-Path")

    # Setup live visualization - 2x4 grid
    plt.ion()  # Interactive mode
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('LIVE Training: Dynamic Sampling & Stochastic Multi-Path', fontsize=14, fontweight='bold')

    loss_history = []
    angle_errors = []

    print(f"\n[Training] {epochs} epochs with LIVE visualization...")
    start_time = time.time()

    # Visualization subset (fixed validation set)
    vis_subset = torch.arange(0, min(50, len(val_origins)), device=device)
    subset_origins = val_origins[vis_subset]
    subset_dirs = val_dirs[vis_subset]
    subset_wavelengths = val_wavelengths[vis_subset]
    subset_gt = val_gt.next_direction[vis_subset]

    for epoch in range(epochs):
        # --- DYNAMIC SAMPLING ---
        # Generate FRESH rays every epoch to avoid "training the same stupid point"
        ray_origins, ray_dirs, wavelengths = sample_rays_and_propagate(
            W, x_axis_wdf, k_axis, num_rays=500, wavelength=0.47e-6, device=device, verbose=False
        )

        # --- ORACLE PHYSICS ---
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

        # --- MULTI-PATH CALCULATION ---
        multi_path_data = calculate_reflection_refraction_directions(ray_origins, ray_dirs, gt_routing)

        model.train()

        # Forward pass
        pred_dir, pred_omega = model(ray_origins, ray_dirs, wavelengths)

        # --- STOCHASTIC LOSS ---
        # Randomly select Reflection OR Refraction for each ray
        # This prevents averaging and forces the network to learn the distribution
        
        target_dirs = gt_routing.next_direction.clone() # Default to oracle (refraction usually)
        
        refl_mask = multi_path_data['reflection_valid']
        refr_mask = multi_path_data['refraction_valid']
        
        # Random choice for this batch
        rand_choice = torch.rand(len(ray_origins), device=device)
        
        # Logic:
        # If both valid: 50/50 chance
        # If only one valid: use that one
        use_refl = refl_mask & (~refr_mask | (rand_choice < 0.5))
        use_refr = refr_mask & (~refl_mask | (rand_choice >= 0.5))
        
        # Assign targets
        if use_refl.any():
            target_dirs[use_refl] = multi_path_data['reflection_directions'][use_refl]
        if use_refr.any():
            target_dirs[use_refr] = multi_path_data['refraction_directions'][use_refr]
            
        # Calculate loss
        cosine_sim = torch.nn.functional.cosine_similarity(pred_dir, target_dirs, dim=1)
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

        # Compute angle errors on VALIDATION SET for consistent metrics
        with torch.no_grad():
            val_pred_dir, _ = model(val_origins, val_dirs, val_wavelengths)
            val_cosine = torch.nn.functional.cosine_similarity(val_pred_dir, val_gt.next_direction, dim=1)
            val_angle_error = torch.acos(torch.clamp(val_cosine, -1, 1)) * 180 / np.pi
            mean_angle_error = val_angle_error.mean().item()
            angle_errors.append(mean_angle_error)

        # Update live visualization every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - start_time

            # Clear axes
            for ax in axes.flat:
                ax.clear()

            # --- Top Left: Loss Curves ---
            ax = axes[0, 0]
            ax.plot(loss_history, 'b-', linewidth=2, label='Total Loss')
            ax.plot(angle_errors, 'r-', linewidth=2, label='Val Mean Error (°)')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss / Error')
            ax.set_title(f'Training Progress (Epoch {epoch+1}/{epochs})')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')

# --- Top Middle: ACTUAL TRAINING VECTORS (Validation Subset) ---
            ax = axes[0, 1]
            ax.clear()
            
            # Show actual input/output vectors for 3 example rays
            example_indices = [0, 100, 200]  # Different rays
            
            colors = ['red', 'blue', 'green']
            labels = ['Ray 1', 'Ray 2', 'Ray 3']
            
            for i, ray_idx in enumerate(example_indices):
                if ray_idx < len(subset_origins):
                    # Get current neural prediction
                    with torch.no_grad():
                        pred_dir, pred_omega = model(
                            subset_origins[ray_idx:ray_idx+1], 
                            subset_dirs[ray_idx:ray_idx+1], 
                            subset_wavelengths[ray_idx:ray_idx+1]
                        )
                    
                    # Oracle ground truth
                    oracle_dir = subset_gt[ray_idx]
                    
                    # Convert to numpy
                    pred_np = pred_dir[0].cpu().numpy()
                    oracle_np = oracle_dir.cpu().numpy()
                    
                    # Plot as arrows from origin
                    ax.arrow(0, 0, oracle_np[0], oracle_np[2], 
                            head_width=0.02, head_length=0.05, 
                            fc=colors[i], ec=colors[i], alpha=0.8,
                            label=f'{labels[i]} Oracle')
                    
                    ax.arrow(0, 0, pred_np[0], pred_np[2], 
                            head_width=0.02, head_length=0.05, 
                            fc=colors[i], ec=colors[i], alpha=0.5, linestyle='--',
                            label=f'{labels[i]} Neural')
            
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xlabel('X Direction')
            ax.set_ylabel('Z Direction')
            ax.set_title(f'Validation Vectors\n(Epoch {epoch+1})')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_aspect('equal')
            
            # Add text showing actual vector values
            ax.text(0.02, 0.98, f'Ray 1 Oracle: [{oracle_np[0]:.3f}, {oracle_np[2]:.3f}]', 
                   transform=ax.transAxes, fontsize=7, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # --- Bottom Middle: Refraction Angles (Current Batch) ---
            ax = axes[1, 1]
            # Calculate stats for current batch
            batch_stats = calculate_hit_points_and_angles(ray_origins, ray_dirs, gt_routing)
            
            if len(batch_stats['refraction_angles']) > 0:
                ax.hist(batch_stats['refraction_angles'], bins=15, alpha=0.7, color='purple', edgecolor='black')
                ax.axvline(batch_stats['max_refraction_angle'], color='red', linestyle='--', linewidth=2, 
                          label=f'Max: {batch_stats["max_refraction_angle"]:.1f}°')
                ax.set_xlabel('Refraction Angle (degrees)')
                ax.set_ylabel('Count')
                ax.set_title(f'Current Batch Refraction\n{batch_stats["refraction_count"]} refracted')
                ax.legend()
                ax.grid(True, alpha=0.3, axis='y')
            else:
                ax.text(0.5, 0.5, 'No refraction data',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Refraction Angles')

            # --- Top Right: ACTUAL HIT POINTS ON SPHERE (Current Batch) ---
            ax = fig.add_subplot(2, 3, 3, projection='3d')  # Make this 3D

            # Plot sphere wireframe
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v))
            y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v))
            z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v))

            ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.3, linewidth=1)

            # Plot actual hit points
            if len(batch_stats['hit_points']) > 0:
                ax.scatter(batch_stats['hit_points'][:, 0], batch_stats['hit_points'][:, 1], batch_stats['hit_points'][:, 2],
                          c='red', s=20, alpha=0.8, label=f'Hit Points ({batch_stats["hit_count"]})')

            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_zlim(-1.2, 1.2)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Dynamic Batch Hit Points\n{batch_stats["hit_count"]} points')
            ax.legend()
            ax.set_aspect('equal')
            ax.view_init(elev=20, azim=45)

            # --- Bottom Left: Angular Error Distribution (Validation) ---
            ax = axes[1, 0]
            # Use validation error
            val_angle_error_np = val_angle_error.cpu().numpy()
            ax.hist(val_angle_error_np, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax.axvline(mean_angle_error, color='red', linestyle='--', linewidth=2,
                      label=f'Val Mean: {mean_angle_error:.3f}°')
            ax.set_xlabel('Angular Error (degrees)')
            ax.set_ylabel('Count')
            ax.set_title('Validation Error Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')

            # --- Bottom Right: INPUT VECTOR DETAILS ---
            ax = axes[1, 3]
            ax.clear()
            ax.axis('off')  # Turn off axis for text display
            
            # Show detailed input vectors for the first example ray
            ray_idx = 0
            origin = subset_origins[ray_idx].cpu().numpy()
            direction = subset_dirs[ray_idx].cpu().numpy()
            wavelength = subset_wavelengths[ray_idx].cpu().numpy()[0]
            
            # Current neural prediction
            with torch.no_grad():
                pred_dir, pred_omega = model(
                    subset_origins[ray_idx:ray_idx+1], 
                    subset_dirs[ray_idx:ray_idx+1], 
                    subset_wavelengths[ray_idx:ray_idx+1]
                )
            
            pred_direction = pred_dir[0].cpu().numpy()
            oracle_direction = subset_gt[ray_idx].cpu().numpy()
            
            # Display as formatted text
            info_text = ".2e"f"""
VALIDATION DATA - Ray #{ray_idx}

INPUT VECTOR:
  Origin: [{origin[0]:.6f}, {origin[1]:.6f}, {origin[2]:.6f}] m
  Direction: [{direction[0]:.6f}, {direction[1]:.6f}, {direction[2]:.6f}]
  Wavelength: {wavelength:.2e} m ({wavelength*1e9:.0f} nm)

ORACLE OUTPUT (Physics):
  Direction: [{oracle_direction[0]:.6f}, {oracle_direction[1]:.6f}, {oracle_direction[2]:.6f}]

NEURAL OUTPUT (Current):
  Direction: [{pred_direction[0]:.6f}, {pred_direction[1]:.6f}, {pred_direction[2]:.6f}]

ERROR:
  Angular: {np.degrees(np.arccos(np.clip(np.dot(pred_direction, oracle_direction), -1, 1))):.3f}°
"""
            
            ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=8, 
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

            plt.tight_layout()
            plt.pause(0.1)  # Brief pause to update display

            print(f"  Epoch {epoch+1:4d}/{epochs} | Loss: {total_loss.item():.6f} | "
                  f"Val Error: {mean_angle_error:.3f}° | Time: {elapsed:.1f}s")

    plt.ioff()  # Turn off interactive mode
    plt.close(fig)

    total_time = time.time() - start_time
    print(f"✓ Training complete in {total_time:.1f}s\n")

    return model, loss_history
    # Setup live visualization - 2x4 grid
    plt.ion()  # Interactive mode
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('LIVE Training: Dynamic Sampling & Stochastic Multi-Path', fontsize=14, fontweight='bold')

    loss_history = []
    angle_errors = []

    print(f"\n[Training] {epochs} epochs with LIVE visualization...")
    start_time = time.time()

    # Visualization subset (fixed validation set)
    vis_subset = torch.arange(0, min(50, len(val_origins)), device=device)
    subset_origins = val_origins[vis_subset]
    subset_dirs = val_dirs[vis_subset]
    subset_wavelengths = val_wavelengths[vis_subset]
    subset_gt = val_gt.next_direction[vis_subset]

    for epoch in range(epochs):
        # --- DYNAMIC SAMPLING ---
        # Generate FRESH rays every epoch to avoid "training the same stupid point"
        ray_origins, ray_dirs, wavelengths = sample_rays_and_propagate(
            W, x_axis_wdf, k_axis, num_rays=500, wavelength=0.47e-6, device=device, verbose=False
        )

        # --- ORACLE PHYSICS ---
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

        # --- MULTI-PATH CALCULATION ---
        multi_path_data = calculate_reflection_refraction_directions(ray_origins, ray_dirs, gt_routing)

        model.train()

        # Forward pass
        pred_dir, pred_omega = model(ray_origins, ray_dirs, wavelengths)

        # --- STOCHASTIC LOSS ---
        # Randomly select Reflection OR Refraction for each ray
        # This prevents averaging and forces the network to learn the distribution
        
        target_dirs = gt_routing.next_direction.clone() # Default to oracle (refraction usually)
        
        refl_mask = multi_path_data['reflection_valid']
        refr_mask = multi_path_data['refraction_valid']
        
        # Random choice for this batch
        rand_choice = torch.rand(len(ray_origins), device=device)
        
        # Logic:
        # If both valid: 50/50 chance
        # If only one valid: use that one
        use_refl = refl_mask & (~refr_mask | (rand_choice < 0.5))
        use_refr = refr_mask & (~refl_mask | (rand_choice >= 0.5))
        
        # Assign targets
        if use_refl.any():
            target_dirs[use_refl] = multi_path_data['reflection_directions'][use_refl]
        if use_refr.any():
            target_dirs[use_refr] = multi_path_data['refraction_directions'][use_refr]
            
        # Calculate loss
        cosine_sim = torch.nn.functional.cosine_similarity(pred_dir, target_dirs, dim=1)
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

        # Compute angle errors on VALIDATION SET for consistent metrics
        with torch.no_grad():
            val_pred_dir, _ = model(val_origins, val_dirs, val_wavelengths)
            val_cosine = torch.nn.functional.cosine_similarity(val_pred_dir, val_gt.next_direction, dim=1)
            val_angle_error = torch.acos(torch.clamp(val_cosine, -1, 1)) * 180 / np.pi
            mean_angle_error = val_angle_error.mean().item()
            angle_errors.append(mean_angle_error)

        # Update live visualization every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - start_time

            # Clear axes
            for ax in axes.flat:
                ax.clear()

            # --- Top Left: Loss Curves ---
            ax = axes[0, 0]
            ax.plot(loss_history, 'b-', linewidth=2, label='Total Loss')
            ax.plot(angle_errors, 'r-', linewidth=2, label='Val Mean Error (°)')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss / Error')
            ax.set_title(f'Training Progress (Epoch {epoch+1}/{epochs})')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')

            # --- Top Middle: ACTUAL TRAINING VECTORS (Validation Subset) ---
            ax = axes[0, 1]
            ax.clear()
            
            # Show actual input/output vectors for 3 example rays
            example_indices = [0, 100, 200]  # Different rays
            
            colors = ['red', 'blue', 'green']
            labels = ['Ray 1', 'Ray 2', 'Ray 3']
            
            for i, ray_idx in enumerate(example_indices):
                if ray_idx < len(subset_origins):
                    # Get current neural prediction
                    with torch.no_grad():
                        pred_dir, pred_omega = model(
                            subset_origins[ray_idx:ray_idx+1], 
                            subset_dirs[ray_idx:ray_idx+1], 
                            subset_wavelengths[ray_idx:ray_idx+1]
                        )
                    
                    # Oracle ground truth
                    oracle_dir = subset_gt[ray_idx]
                    
                    # Convert to numpy
                    pred_np = pred_dir[0].cpu().numpy()
                    oracle_np = oracle_dir.cpu().numpy()
                    
                    # Plot as arrows from origin
                    ax.arrow(0, 0, oracle_np[0], oracle_np[2], 
                            head_width=0.02, head_length=0.05, 
                            fc=colors[i], ec=colors[i], alpha=0.8,
                            label=f'{labels[i]} Oracle')
                    
                    ax.arrow(0, 0, pred_np[0], pred_np[2], 
                            head_width=0.02, head_length=0.05, 
                            fc=colors[i], ec=colors[i], alpha=0.5, linestyle='--',
                            label=f'{labels[i]} Neural')
            
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xlabel('X Direction')
            ax.set_ylabel('Z Direction')
            ax.set_title(f'Validation Vectors\n(Epoch {epoch+1})')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_aspect('equal')
            
            # Add text showing actual vector values
            ax.text(0.02, 0.98, f'Ray 1 Oracle: [{oracle_np[0]:.3f}, {oracle_np[2]:.3f}]', 
                   transform=ax.transAxes, fontsize=7, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # --- Bottom Middle: Refraction Angles (Current Batch) ---
            ax = axes[1, 1]
            # Calculate stats for current batch
            batch_stats = calculate_hit_points_and_angles(ray_origins, ray_dirs, gt_routing)
            
            if len(batch_stats['refraction_angles']) > 0:
                ax.hist(batch_stats['refraction_angles'], bins=15, alpha=0.7, color='purple', edgecolor='black')
                ax.axvline(batch_stats['max_refraction_angle'], color='red', linestyle='--', linewidth=2, 
                          label=f'Max: {batch_stats["max_refraction_angle"]:.1f}°')
                ax.set_xlabel('Refraction Angle (degrees)')
                ax.set_ylabel('Count')
                ax.set_title(f'Current Batch Refraction\n{batch_stats["refraction_count"]} refracted')
                ax.legend()
                ax.grid(True, alpha=0.3, axis='y')
            else:
                ax.text(0.5, 0.5, 'No refraction data',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Refraction Angles')

            # --- Top Right: ACTUAL HIT POINTS ON SPHERE (Current Batch) ---
            ax = fig.add_subplot(2, 3, 3, projection='3d')  # Make this 3D

            # Plot sphere wireframe
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v))
            y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v))
            z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v))

            ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.3, linewidth=1)

            # Plot actual hit points
            if len(batch_stats['hit_points']) > 0:
                ax.scatter(batch_stats['hit_points'][:, 0], batch_stats['hit_points'][:, 1], batch_stats['hit_points'][:, 2],
                          c='red', s=20, alpha=0.8, label=f'Hit Points ({batch_stats["hit_count"]})')

            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_zlim(-1.2, 1.2)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Dynamic Batch Hit Points\n{batch_stats["hit_count"]} points')
            ax.legend()
            ax.set_aspect('equal')
            ax.view_init(elev=20, azim=45)

            # --- Bottom Left: Angular Error Distribution (Validation) ---
            ax = axes[1, 0]
            # Use validation error
            val_angle_error_np = val_angle_error.cpu().numpy()
            ax.hist(val_angle_error_np, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax.axvline(mean_angle_error, color='red', linestyle='--', linewidth=2,
                      label=f'Val Mean: {mean_angle_error:.3f}°')
            ax.set_xlabel('Angular Error (degrees)')
            ax.set_ylabel('Count')
            ax.set_title('Validation Error Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')

            # --- Bottom Right: INPUT VECTOR DETAILS ---
            ax = axes[1, 3]
            ax.clear()
            ax.axis('off')  # Turn off axis for text display
            
            # Show detailed input vectors for the first example ray
            ray_idx = 0
            origin = subset_origins[ray_idx].cpu().numpy()
            direction = subset_dirs[ray_idx].cpu().numpy()
            wavelength = subset_wavelengths[ray_idx].cpu().numpy()[0]
            
            # Current neural prediction
            with torch.no_grad():
                pred_dir, pred_omega = model(
                    subset_origins[ray_idx:ray_idx+1], 
                    subset_dirs[ray_idx:ray_idx+1], 
                    subset_wavelengths[ray_idx:ray_idx+1]
                )
            
            pred_direction = pred_dir[0].cpu().numpy()
            oracle_direction = subset_gt[ray_idx].cpu().numpy()
            
            # Display as formatted text
            info_text = ".2e"f"""
VALIDATION DATA - Ray #{ray_idx}

INPUT VECTOR:
  Origin: [{origin[0]:.6f}, {origin[1]:.6f}, {origin[2]:.6f}] m
  Direction: [{direction[0]:.6f}, {direction[1]:.6f}, {direction[2]:.6f}]
  Wavelength: {wavelength:.2e} m ({wavelength*1e9:.0f} nm)

ORACLE OUTPUT (Physics):
  Direction: [{oracle_direction[0]:.6f}, {oracle_direction[1]:.6f}, {oracle_direction[2]:.6f}]

NEURAL OUTPUT (Current):
  Direction: [{pred_direction[0]:.6f}, {pred_direction[1]:.6f}, {pred_direction[2]:.6f}]

ERROR:
  Angular: {np.degrees(np.arccos(np.clip(np.dot(pred_direction, oracle_direction), -1, 1))):.3f}°
"""
            
            ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=8, 
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

            plt.tight_layout()
            plt.pause(0.1)  # Brief pause to update display

            print(f"  Epoch {epoch+1:4d}/{epochs} | Loss: {total_loss.item():.6f} | "
                  f"Val Error: {mean_angle_error:.3f}° | Time: {elapsed:.1f}s")

    plt.ioff()  # Turn off interactive mode
    plt.close(fig)

    total_time = time.time() - start_time
    print(f"✓ Training complete in {total_time:.1f}s\n")

    return model, loss_history


def visualize_3d_rays(ray_origins: torch.Tensor, ray_dirs: torch.Tensor,
                      gt_routing, pred_model,
                      output_file: str = 'training_3d_scene.png'):
    """Create 3D visualization showing actual hit points and ray behavior."""
    print("[3D Visualization] Rendering scene with actual hit points...")

    device = ray_origins.device

    # Calculate actual hit points and angles
    sphere_stats = calculate_hit_points_and_angles(ray_origins, ray_dirs, gt_routing)

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # --- Plot Sphere with Actual Hit Points ---
    u = np.linspace(0, 2 * np.pi, 25)
    v = np.linspace(0, np.pi, 25)
    x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v))
    y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v))
    z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.4, linewidth=1.5)
    ax.plot_surface(x_sphere, y_sphere, z_sphere, color='lightblue', alpha=0.1)

    # Plot actual hit points as bright markers
    if len(sphere_stats['hit_points']) > 0:
        ax.scatter(sphere_stats['hit_points'][:, 0], sphere_stats['hit_points'][:, 1], sphere_stats['hit_points'][:, 2],
                  c='red', s=40, alpha=0.9, marker='o',
                  label=f'ACTUAL Hit Points ({sphere_stats["hit_count"]})')

        print(f"  ✓ Visualizing {sphere_stats['hit_count']} actual hit points on sphere surface")

    # --- Plot Rays (Subset for clarity) ---
    subset_indices = torch.arange(0, min(50, len(ray_origins)), device=device)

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
            # Use actual hit point if available
            if i < len(sphere_stats['hit_points']):
                hit_p = sphere_stats['hit_points'][i]
            else:
                # Fallback to approximation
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
    ax.set_title('Blue Glass Ball: ACTUAL Hit Points & Ray Physics\n' +
                 f'Refracted: {sphere_stats["refraction_count"]} | Reflected: {sphere_stats["reflection_count"]} | ' +
                 f'Max Refraction: {sphere_stats["max_refraction_angle"]:.1f}°',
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
    print("=" * 80)
    print("  BLUE GLASS BALL TRAINING VISUALIZER - ACTUAL HIT POINTS")
    print("=" * 80)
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

    # --- 3. Setup Scene: Blue Glass Sphere ---
    print("[Step 3] Setting up Blue Glass Sphere (IOR=1.5)...")
    sphere = AnalyticSphere3D(
        center=[0.0, 0.0, 0.0],
        radius=1.0,
        ior=1.5,
        device=device
    )
    print(f"  ✓ {sphere}\n")

    # --- 4. Create Validation Set (Fixed for Metrics) ---
    print("[Step 4] Creating Validation Set (Fixed)...")
    val_origins, val_dirs, val_wavelengths = sample_rays_and_propagate(
        W, x_axis_wdf, k_axis, num_rays=500, wavelength=wavelength, device=device
    )
    
    # Query Oracle for Validation Set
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
    val_gt = sphere.query_manifold(val_wp, lod_budget=torch.ones(len(val_origins), device=device))
    print(f"  ✓ Validation Hits: {val_gt.hit_mask.sum().item()} / {len(val_origins)} rays")
    print()

    # --- 5. Train Neural Hologram with LIVE Visualization ---
    # Note: We pass W, x_axis, k_axis so the trainer can generate NEW rays every epoch
    model, loss_history = train_neural_hologram_live(
        W, x_axis_wdf, k_axis, sphere,
        val_origins, val_dirs, val_wavelengths, val_gt,
        device=device, epochs=300
    )

    # --- 6. Visualize Results ---
    print("[Step 5] Creating 3D Visualization (Validation Set)...")
    visualize_3d_rays(val_origins, val_dirs, val_gt, model)

    print("=" * 80)
    print("  VISUALIZATION COMPLETE")
    print("=" * 80)
    print()
    print("Output files:")
    print("  1. wdf_phase_space.png   - WDF phase space and Angular Spectrum")
    print("  2. training_3d_scene.png - 3D rays: Input (Blue) / Physics (Green) / Neural (Red)")
    print()


if __name__ == "__main__":
    main()
