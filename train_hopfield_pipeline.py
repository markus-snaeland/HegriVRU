#!/usr/bin/env python
"""
Hopfield-SIREN Hybrid Pipeline
==============================

Demonstrates the full "Double-Wave Architecture" pipeline:
  1. Wave Physics (ASM/WDF): Generate wave, compute WDF, sample rays.
  2. Scene Setup: Blue Glass Sphere (Oracle).
  3. Neural Distillation: Train Hopfield-SIREN Hybrid (HopfieldRayTransfer3D).
     - Handles 10D input (Pos, Dir, Wave, Pol)
     - Predicts 12D output (Pos, Dir, Omega, Pol, OPL, Amp)
     - Uses Associative Memory for routing.
  4. Visualization: 3D rays and Hopfield Attention analysis.

Output:
  - hopfield_wdf_phase_space.png
  - hopfield_training_3d_scene.png
  - hopfield_attention_map.png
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
from src.physics.dyadic_greens import DyadicGreensSolver
from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D
from src.primitives.composite import CompositePrimitive
from src.primitives.csg_training_oracle import CSGTrainingOracle, RigidPose
from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D
from src.manifold_engine.core.data_structures import WavePacket3D, AABB
from src.manifold_engine.rendering.renderer import Camera


def create_gaussian_wave(N: int = 512, fov: float = 100e-6, sigma: float = 10e-6, 
                         device: torch.device = None) -> tuple:
    """Create a 1D Gaussian wave profile."""
    if device is None:
        device = torch.device('cpu')
    
    dx = fov / N
    x = (torch.arange(N, device=device) - N//2) * dx
    U = torch.exp(-x**2 / (sigma**2)).to(dtype=torch.complex64)
    return U, x, dx


def plot_wdf_phase_space(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor, 
                         wavelength: float = 0.47e-6, output_file: str = 'hopfield_wdf_phase_space.png'):
    """Visualize WDF Phase Space and Angular Spectrum."""
    print("[WDF Visualization] Plotting Phase Space...")
    
    W_cpu = W.cpu().numpy()
    x_cpu = x_axis.cpu().numpy() * 1e6  # Convert to microns
    k0 = 2 * np.pi / wavelength
    theta_cpu = np.arcsin(np.clip(k_axis.cpu().numpy() / k0, -1, 1)) * 180 / np.pi
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Wigner Phase Space
    ax = axes[0]
    extent = [x_cpu.min(), x_cpu.max(), theta_cpu.min(), theta_cpu.max()]
    limit = np.max(np.abs(W_cpu))
    im = ax.imshow(W_cpu.T, extent=extent, origin='lower', cmap='RdBu', 
                    vmin=-limit, vmax=limit, aspect='auto', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Wigner Density')
    ax.set_xlabel('Position (µm)')
    ax.set_ylabel('Angle (degrees)')
    ax.set_title('WDF Phase Space: W(x, θ)')
    
    # Right: Angular Spectrum
    ax = axes[1]
    I_theta = W.sum(dim=0).cpu().numpy()
    I_theta = np.clip(I_theta, a_min=0, a_max=None)
    I_theta_norm = I_theta / (I_theta.max() + 1e-10)
    ax.plot(theta_cpu, I_theta_norm, 'b-', linewidth=2)
    ax.fill_between(theta_cpu, 0, I_theta_norm, alpha=0.3, color='blue')
    ax.set_xlabel('Angle (degrees)')
    ax.set_title('Angular Spectrum (ASM Far Field)')
    
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    print(f"  ✓ Saved: {output_file}")
    plt.close(fig)


def sample_rays_and_propagate(W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor,
                              num_rays: int = 500, wavelength: float = 0.47e-6,
                              device: torch.device = None) -> tuple:
    """Sample rays from WDF and construct 3D ray bundle."""
    print("[Ray Sampling] Extracting rays from WDF...")
    
    if device is None:
        device = torch.device('cpu')
    
    transformer = WignerTransformer(device=device)
    origins_x, directions_k = transformer.sample_rays_from_wigner(W, x_axis, k_axis, num_rays)
    
    # Construct 3D rays at z = -2.0
    ray_origins = torch.zeros((num_rays, 3), device=device)
    ray_origins[:, 0] = origins_x
    ray_origins[:, 2] = -2.0
    
    # Convert k-space to direction
    k0 = 2 * np.pi / wavelength
    sin_theta = torch.clamp(directions_k / k0, -0.99, 0.99)
    cos_theta = torch.sqrt(1 - sin_theta**2)
    
    ray_dirs = torch.zeros((num_rays, 3), device=device)
    ray_dirs[:, 0] = sin_theta
    ray_dirs[:, 2] = cos_theta
    ray_dirs = ray_dirs / (torch.norm(ray_dirs, dim=1, keepdim=True) + 1e-8)
    
    wavelengths_tensor = torch.full((num_rays, 1), wavelength, device=device)
    
    return ray_origins, ray_dirs, wavelengths_tensor


def train_hopfield_hologram(ray_origins: torch.Tensor, ray_dirs: torch.Tensor, 
                           wavelengths: torch.Tensor, gt_routing,
                           device: torch.device = None, epochs: int = 300) -> HopfieldRayTransfer3D:
    """Train Hopfield-SIREN Hybrid with live visualization."""
    print("[Neural Training] Initializing Hopfield-SIREN Hybrid...")
    
    if device is None:
        device = torch.device('cpu')
    
    # Initialize Hopfield Hybrid Model
    # 10D Input -> 12D Output
    model = HopfieldRayTransfer3D(
        hidden_dim=128, 
        num_patterns=256,  # Number of associative memory slots
        omega_0=30.0
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print(f"  Model: HopfieldRayTransfer3D (Patterns={model.hopfield.num_patterns})")
    
    # Dummy polarization (required for 10D input)
    polarizations = torch.zeros_like(ray_origins)
    
    loss_history = []
    
    print(f"\n[Training] {epochs} epochs...")
    start_time = time.time()
    
    # Pre-process GT data for faster training
    gt_next_pos = gt_routing.next_position
    gt_next_dir = gt_routing.next_direction
    gt_delta_omega = gt_routing.delta_omega
    gt_next_pol = gt_routing.next_polarization
    gt_opl = gt_routing.optical_path_length
    gt_amp = gt_routing.fresnel_coeff
    gt_mask = gt_routing.hit_mask.float()
    
    # Handle None polarization in GT if it happens (though Oracle should provide it)
    if gt_next_pol is None:
        gt_next_pol = torch.zeros_like(gt_next_dir)

    for epoch in range(epochs):
        model.train()
        
        # Forward pass (returns tuple of 6 elements)
        # pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp
        pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp = model(
            ray_origins, ray_dirs, wavelengths, polarizations
        )
        
        # Loss calculation
        
        # 1. Position Loss (Exit Point) - Only relevant for hits? 
        # For misses, next_position might be undefined or same as entry.
        # Let's train on all, assuming Oracle handles misses gracefully (e.g. identity).
        pos_loss = ((pred_origins - gt_next_pos) ** 2).mean()
        
        # 2. Direction Loss (Cosine Similarity)
        cosine_sim = torch.nn.functional.cosine_similarity(pred_dirs, gt_next_dir, dim=1)
        dir_loss = (1 - cosine_sim).mean()
        
        # 3. Omega Loss (MSE)
        omega_loss = ((pred_omega - gt_delta_omega) ** 2).mean()
        
        # 4. Polarization Loss (Cosine Similarity)
        # Only if we have valid polarization data
        pol_sim = torch.nn.functional.cosine_similarity(pred_pol, gt_next_pol, dim=1)
        pol_loss = (1 - pol_sim).mean()
        
        # 5. OPL Loss (MSE)
        opl_loss = ((pred_opl - gt_opl) ** 2).mean()
        
        # 6. Amplitude Loss (MSE)
        amp_loss = ((pred_amp - gt_amp) ** 2).mean()
        
        # Total Loss
        # Weighted sum to balance different scales
        total_loss = (
            10.0 * pos_loss + 
            1.0 * dir_loss + 
            0.1 * omega_loss + 
            0.5 * pol_loss + 
            0.1 * opl_loss + 
            1.0 * amp_loss
        )
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        
        loss_history.append(total_loss.item())
        
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:4d}/{epochs} | Loss: {total_loss.item():.6f} "
                  f"(Pos: {pos_loss.item():.4f}, Dir: {dir_loss.item():.4f}, OPL: {opl_loss.item():.4f})")
            
    total_time = time.time() - start_time
    print(f"✓ Training complete in {total_time:.1f}s\n")
    
    return model


def visualize_hopfield_results(ray_origins: torch.Tensor, ray_dirs: torch.Tensor,
                             wavelengths: torch.Tensor, gt_routing, model,
                             output_file: str = 'hopfield_training_3d_scene.png'):
    """Visualize 3D rays and Hopfield attention."""
    print("[Visualization] Rendering Hopfield results...")
    
    device = ray_origins.device
    polarizations = torch.zeros_like(ray_origins)
    
    # Get predictions and attention
    with torch.no_grad():
        # Forward pass with attention
        # Returns: (pos, dir, omega, pol, opl, amp, attn)
        pred_origins, pred_dirs, _, _, _, _, attn = model(
            ray_origins, ray_dirs, wavelengths, polarizations, return_attn=True
        )
    
    # --- Plot 1: 3D Scene ---
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot Blue Sphere (Left)
    u = np.linspace(0, 2 * np.pi, 25)
    v = np.linspace(0, np.pi, 25)
    x_s = np.outer(np.cos(u), np.sin(v)) * 1.0 - 1.5
    y_s = np.outer(np.sin(u), np.sin(v)) * 1.0 + 0.5
    z_s = np.outer(np.ones(np.size(u)), np.cos(v)) * 1.0
    ax.plot_wireframe(x_s, y_s, z_s, color='blue', alpha=0.3)

    # Plot Red Sphere (Right)
    x_s2 = np.outer(np.cos(u), np.sin(v)) * 1.0 + 1.5
    y_s2 = np.outer(np.sin(u), np.sin(v)) * 1.0 + 0.5
    z_s2 = np.outer(np.ones(np.size(u)), np.cos(v)) * 1.0
    ax.plot_wireframe(x_s2, y_s2, z_s2, color='red', alpha=0.3)

    # Plot Ground Box (Top Surface)
    xx, zz = np.meshgrid(np.linspace(-4, 4, 10), np.linspace(-4, 4, 10))
    yy = np.full_like(xx, -0.5)
    ax.plot_wireframe(xx, yy, zz, color='gray', alpha=0.2)
    
    # Plot Rays (Subset)
    subset = torch.arange(0, min(100, len(ray_origins)), device=device)
    o_cpu = ray_origins[subset].cpu().numpy()
    d_in_cpu = ray_dirs[subset].cpu().numpy()
    d_out_gt = gt_routing.next_direction[subset].cpu().numpy()
    d_out_pred = pred_dirs[subset].cpu().numpy()
    hit_mask = gt_routing.hit_mask[subset].cpu().numpy().flatten()
    
    for i in range(len(subset)):
        # Input Ray
        p_start = o_cpu[i]
        # We don't know exact hit point here easily without re-tracing, 
        # but we can approximate or just draw from start to exit if we want.
        # Better: Draw from start to "entry" (approx) then to exit.
        # For visualization, let's just draw start -> exit (GT) and start -> exit (Pred)
        # Or better: Start -> Entry (approx) -> Exit.
        
        # Let's use the GT next_position as the anchor.
        p_exit_gt = gt_routing.next_position[subset][i].cpu().numpy()
        p_exit_pred = pred_origins[subset][i].cpu().numpy()
        
        # Draw Input Ray (Start -> Entry approx)
        # We'll just draw a line from Start to Exit for simplicity, or 
        # if we want to look like ray tracing: Start -> (Exit - Dir*Depth) -> Exit
        
        # Let's just draw Start -> Exit for now to see the routing
        ax.plot([p_start[0], p_exit_gt[0]], [p_start[1], p_exit_gt[1]], [p_start[2], p_exit_gt[2]], 
                color='blue', alpha=0.1)
        
        if hit_mask[i]:
            # GT Output Ray (Exit -> +Dir)
            d_out_gt_i = d_out_gt[i]
            p_end_gt = p_exit_gt + d_out_gt_i * 1.0
            ax.plot([p_exit_gt[0], p_end_gt[0]], [p_exit_gt[1], p_end_gt[1]], [p_exit_gt[2], p_end_gt[2]], 
                    color='green', alpha=0.6)
            
            # Hopfield Prediction (Exit -> +Dir)
            d_out_pred_i = d_out_pred[i]
            p_end_pred = p_exit_pred + d_out_pred_i * 1.0
            
            # Draw predicted path from start to predicted exit?
            # ax.plot([p_start[0], p_exit_pred[0]], [p_start[1], p_exit_pred[1]], [p_start[2], p_exit_pred[2]], 
            #         color='red', linestyle=':', alpha=0.3)
            
            # Draw predicted output ray
            ax.plot([p_exit_pred[0], p_end_pred[0]], [p_exit_pred[1], p_end_pred[1]], [p_exit_pred[2], p_end_pred[2]], 
                    color='red', linestyle='--', alpha=0.8)

    ax.set_title('Hopfield-SIREN Hybrid: 3D Ray Tracing')
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-2, 2)
    fig.savefig(output_file, dpi=150)
    print(f"  ✓ Saved: {output_file}")
    plt.close(fig)
    
    # --- Plot 2: Attention Map ---
    # Visualize which memory patterns are active
    attn_cpu = attn.cpu().numpy() # [N, NumPatterns]
    
    plt.figure(figsize=(10, 6))
    # Plot average attention across all rays
    mean_attn = attn_cpu.mean(axis=0)
    plt.plot(mean_attn, 'purple')
    plt.fill_between(range(len(mean_attn)), 0, mean_attn, color='purple', alpha=0.3)
    plt.title('Hopfield Memory Activation (Average)')
    plt.xlabel('Memory Pattern Index')
    plt.ylabel('Attention Weight')
    plt.grid(True, alpha=0.3)
    plt.savefig('hopfield_attention_map.png', dpi=150)
    print(f"  ✓ Saved: hopfield_attention_map.png")
    plt.close()


def scan_hologram_with_eye(model, device, output_file='hologram_eye_scan.png'):
    """
    Simulate an 'Eye' (Camera) scanning the trained hologram.
    Uses the Camera class to generate rays and the trained model to predict light transport.
    """
    print("\n[Scanning] Initializing Holographic Eye...")
    
    # Setup Camera to view the scene from above/front
    # Scene Up is Y-axis.
    # Spheres are at Y=0.5, Ground at Y=-0.5.
    # We place camera at Y=2.5 (above), Z=4.0 (back), X=0.0 (center)
    
    camera_pos = torch.tensor([0.0, 2.5, 4.0], device=device)
    look_at = torch.tensor([0.0, 0.0, 0.0], device=device)
    up_vec = torch.tensor([0.0, 1.0, 0.0], device=device) # Y is Up
    
    camera = Camera(
        position=camera_pos,
        look_at=look_at,
        up=up_vec,
        fov=40.0, 
        aspect_ratio=1.0
    )
    
    # Light Source Setup
    # "Right to the eye"
    # Calculate Right Vector relative to camera view
    forward = look_at - camera_pos
    forward = forward / torch.norm(forward)
    right = torch.cross(forward, up_vec)
    right = right / torch.norm(right)
    
    # Light Position: Right of camera, same distance from center
    # Camera distance is approx sqrt(2.5^2 + 4^2) = 4.7
    dist = torch.norm(camera_pos)
    light_pos = camera_pos + right * 2.0
    light_pos = light_pos / torch.norm(light_pos) * dist
    
    print(f"  Camera: {camera_pos.tolist()}")
    print(f"  Light: {light_pos.tolist()}")
    
    H, W = 512, 512
    ray_dirs_map = camera.get_ray_directions(W, H) # [H, W, 3]
    
    # Flatten for batch processing
    ray_dirs_flat = ray_dirs_map.reshape(-1, 3) # [N, 3]
    N = ray_dirs_flat.shape[0]
    
    # Origins are all at camera position
    ray_origins_flat = camera.position.unsqueeze(0).expand(N, 3)
    
    # Dummy wavelength and polarization
    wavelengths = torch.full((N, 1), 0.47e-6, device=device)
    polarizations = torch.zeros((N, 3), device=device)
    
    print(f"  Tracing {N} rays ({W}x{H})...")
    
    # Batch processing to avoid OOM
    batch_size = 32768 # Process in chunks
    pred_dirs_list = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            batch_o = ray_origins_flat[i:end]
            batch_d = ray_dirs_flat[i:end]
            batch_w = wavelengths[i:end]
            batch_p = polarizations[i:end]
            
            # Forward pass
            _, pred_d, _, _, _, _ = model(batch_o, batch_d, batch_w, batch_p)
            pred_dirs_list.append(pred_d)
            
    pred_dirs_flat = torch.cat(pred_dirs_list, dim=0)
    
    # Visualization Logic: Refraction + Specular Highlight
    
    # 1. Compute Deflection (Refraction)
    cos_sim = torch.nn.functional.cosine_similarity(ray_dirs_flat, pred_dirs_flat, dim=1)
    is_hit = (cos_sim < 0.9999).float().unsqueeze(1)
    
    # 2. Recover Surface Normal (Approximate)
    # N ~ normalize(d_out - eta * d_in)
    # Assuming entering from air (n=1) to glass (n=1.5) -> eta = 1/1.5 = 0.66
    eta = 0.66
    normal_approx = pred_dirs_flat - eta * ray_dirs_flat
    normal_approx = normal_approx / (torch.norm(normal_approx, dim=1, keepdim=True) + 1e-8)
    
    # 3. Calculate Lighting (Blinn-Phong)
    # Light Vector L
    L = light_pos.unsqueeze(0) - ray_origins_flat # Approximation: Light relative to camera/surface
    # Better: Light relative to hit point? We don't have hit point.
    # Assume hit point is near origin for direction calculation
    L_dir = (light_pos.unsqueeze(0) - torch.zeros_like(ray_origins_flat)) 
    L_dir = L_dir / (torch.norm(L_dir, dim=1, keepdim=True) + 1e-8)
    
    # View Vector V = -ray_dirs_flat
    V = -ray_dirs_flat
    
    # Half Vector H
    H_vec = L_dir + V
    H_vec = H_vec / (torch.norm(H_vec, dim=1, keepdim=True) + 1e-8)
    
    # Specular
    spec_angle = torch.sum(normal_approx * H_vec, dim=1, keepdim=True)
    specular = torch.pow(torch.clamp(spec_angle, 0.0, 1.0), 64.0)
    
    # Diffuse (Lambert)
    diff_angle = torch.sum(normal_approx * L_dir, dim=1, keepdim=True)
    diffuse = torch.clamp(diff_angle, 0.0, 1.0)
    
    # Environment Map (Background)
    env_colors = (pred_dirs_flat + 1.0) / 2.0
    
    # Composite
    # If hit: Ambient + Diffuse + Specular
    # If miss: Black (or dark env)
    
    obj_color = env_colors * 0.2 + diffuse * 0.4 + specular * 0.8
    final_colors = obj_color * is_hit
    
    # Reshape to image
    image = final_colors.reshape(H, W, 3).cpu().numpy()
    image = np.clip(image, 0, 1)
    
    plt.imsave(output_file, image)
    print(f"  ✓ Saved: {output_file}")


class HolographicLightFieldCache:
    """
    Caches the outgoing boundary field L_out for a fixed illumination.
    Supports partial invalidation for causal updates.
    """
    def __init__(self, max_rays: int, device: torch.device):
        self.device = device
        self.max_rays = max_rays
        
        # Storage for Source Rays (Input)
        self.src_origins = torch.zeros((max_rays, 3), device=device)
        self.src_dirs = torch.zeros((max_rays, 3), device=device)
        self.src_wavelengths = torch.zeros((max_rays, 1), device=device)
        
        # Storage for Exit Field (Output)
        self.exit_origins = torch.zeros((max_rays, 3), device=device)
        self.exit_dirs = torch.zeros((max_rays, 3), device=device)
        self.exit_opl = torch.zeros((max_rays, 1), device=device)
        self.exit_amp = torch.zeros((max_rays, 1), device=device)
        self.exit_pol = torch.zeros((max_rays, 3), device=device) # Polarization
        
        # Validity Mask
        self.valid_mask = torch.zeros(max_rays, dtype=torch.bool, device=device)
        self.num_active = 0
        
    def update_region(self, indices: torch.Tensor, model, 
                      ray_origins: torch.Tensor, ray_dirs: torch.Tensor, 
                      wavelengths: torch.Tensor):
        """
        Update specific indices in the cache by running the model.
        """
        if len(indices) == 0:
            return
            
        # Prepare inputs
        batch_o = ray_origins
        batch_d = ray_dirs
        batch_w = wavelengths
        # Use random polarization instead of zeros to ensure non-zero output
        batch_p = torch.randn_like(batch_o)
        batch_p = torch.nn.functional.normalize(batch_p, dim=1)
        
        # Run Model (Neural Inference)
        model.eval()
        with torch.no_grad():
            pred_o, pred_d, _, pred_pol, pred_opl, pred_amp = model(
                batch_o, batch_d, batch_w, batch_p
            )
            
        # Update Cache
        self.src_origins[indices] = batch_o
        self.src_dirs[indices] = batch_d
        self.src_wavelengths[indices] = batch_w
        
        self.exit_origins[indices] = pred_o
        self.exit_dirs[indices] = pred_d
        self.exit_opl[indices] = pred_opl
        self.exit_amp[indices] = pred_amp
        self.exit_pol[indices] = pred_pol
        
        self.valid_mask[indices] = True
        self.num_active = max(self.num_active, indices.max().item() + 1)
        
    def get_active_field(self):
        """Return all valid cached field data."""
        mask = self.valid_mask[:self.num_active]
        return (
            self.exit_origins[:self.num_active][mask],
            self.exit_dirs[:self.num_active][mask],
            self.exit_opl[:self.num_active][mask],
            self.exit_amp[:self.num_active][mask],
            self.src_wavelengths[:self.num_active][mask],
            self.exit_pol[:self.num_active][mask]
        )
        
    def invalidate_all(self):
        self.valid_mask.fill_(False)
        self.num_active = 0


def propagate_cached_hologram(cache: HolographicLightFieldCache, sensor_z: float, 
                            device: torch.device, output_file: str):
    """
    Propagates the CACHED hologram field to a sensor plane using Dyadic Green's Function.
    Does NOT run the neural model.
    """
    print(f"\n[Cache Render] Propagating cached vector field to z={sensor_z}...")
    
    # 1. Retrieve Cached Field
    src_pos, _, src_opl, src_amp, src_wave, src_pol = cache.get_active_field()
    
    if len(src_pos) == 0:
        print("  Cache is empty! Nothing to render.")
        return

    # Construct Vector Source Current J
    # J = Amplitude * Polarization * exp(i * Phase)
    k = 2 * np.pi / src_wave
    phase = k * src_opl
    J = src_amp * src_pol * torch.exp(1j * phase)
    
    # 2. Define Sensor Plane (Ground Surface)
    # The rays hit the ground at y = -0.5. We want to see the dispersion pattern there.
    sensor_res = 128
    sensor_size = 8.0 # Wider to cover both spheres and surroundings
    
    x = torch.linspace(-sensor_size/2, sensor_size/2, sensor_res, device=device)
    z = torch.linspace(-sensor_size/2, sensor_size/2, sensor_res, device=device)
    X, Z = torch.meshgrid(x, z, indexing='xy')
    Y = torch.full_like(X, -0.5, device=device) # Ground plane height
    
    sens_pos = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1)
    
    # 3. Propagate (Dyadic Green's Function)
    solver = DyadicGreensSolver(device=device)
    k_avg = k.mean().item()
    
    print(f"  Propagating {len(src_pos)} sources to {len(sens_pos)} sensors...")
    E_field = solver.propagate(src_pos, J, sens_pos, k_avg)
        
    # 4. Visualize Intensity (|E|^2)
    # Sum of squared magnitudes of vector components
    Intensity = torch.sum(torch.abs(E_field)**2, dim=1).reshape(sensor_res, sensor_res).cpu().numpy()
    
    plt.figure(figsize=(6, 5))
    plt.imshow(Intensity, extent=[-sensor_size/2, sensor_size/2, -sensor_size/2, sensor_size/2], 
               cmap='inferno', origin='lower')
    plt.colorbar(label='Intensity |E|²')
    plt.title(f'Cached Vector Field on Ground (y=-0.5)')
    plt.xlabel('x')
    plt.ylabel('z')
    plt.savefig(output_file, dpi=150)
    print(f"  ✓ Saved: {output_file}")


def render_hologram_surface_interference(model, scene_root, ray_origins, ray_dirs, wavelengths, device, output_file='hologram_greens_propagation.png'):
    """
    Renders the scene using 'Selective Causality' with Dyadic Green's Functions.
    
    Theory:
      1. Eye Pass (Shimmer Box): Trace rays from Eye to Potato (Hologram). 
         These intersection points are the 'Observation Points' (r_surf).
      2. Light Pass (Backside Activation): Trace rays from Dwarf (Light) to Potato.
         These activate the 'Siren' (Input Encoder).
      3. Hologram Query: The Siren predicts 'Virtual Sources' (r_pred, J_pred) 
         representing the internal light field exiting the Potato.
      4. Green's Propagation: The Dyadic Green's Function acts as the bridge 
         between the Potato and the Eye (Shimmer Box).
         
         E(r_surf) = Sum( G(r_surf, r_pred) . J_pred )
         
      5. Image Formation: The Eye sees the intensity |E|^2 at r_surf.
    """
    print("\n[Selective Causality Render] Initiating Surface Interference Calculation...")
    
    # --- Step 1: Eye Pass (Shimmer Box) ---
    # We need to trace rays from the camera to the Potato to find r_surf.
    sensor_res = 128
    sensor_size = 4.0
    sensor_z = 3.0
    
    # Generate Camera Rays
    x = torch.linspace(-sensor_size/2, sensor_size/2, sensor_res, device=device)
    y = torch.linspace(-sensor_size/2, sensor_size/2, sensor_res, device=device)
    X, Y = torch.meshgrid(x, y, indexing='xy')
    Z = torch.full_like(X, sensor_z, device=device)
    
    # Camera Origin (Pinhole at 0,0,4)
    cam_origin = torch.tensor([0.0, 0.0, 4.0], device=device)
    
    # Pixel Positions on Sensor Plane
    pixel_pos = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1)
    
    # Ray Directions (Camera Origin -> Pixel)
    cam_dirs = torch.nn.functional.normalize(pixel_pos - cam_origin, dim=1)
    cam_origins = cam_origin.expand_as(cam_dirs)
    
    # Intersect Scene (Get r_surf)
    # We use the scene_root (CompositePrimitive) to find intersections
    # Note: We need a simple intersection method. query_manifold does routing.
    # We can use get_intervals or similar if available, or just assume sphere for now.
    # Let's use the analytic sphere intersection logic directly for simplicity/robustness here
    # since we know the scene is 2 spheres.
    
    # Simplified: Intersect with the Blue Sphere (Left)
    # Center [-1.5, 0.5, 0.0], Radius 1.0
    sphere_center = torch.tensor([-1.5, 0.5, 0.0], device=device)
    sphere_radius = 1.0
    
    # Ray-Sphere Intersection
    oc = cam_origins - sphere_center
    a = torch.sum(cam_dirs * cam_dirs, dim=1)
    b = 2.0 * torch.sum(oc * cam_dirs, dim=1)
    c = torch.sum(oc * oc, dim=1) - sphere_radius**2
    discriminant = b*b - 4*a*c
    
    hit_mask = discriminant > 0
    
    # Calculate hit points
    t = (-b - torch.sqrt(torch.clamp(discriminant, min=0))) / (2*a)
    r_surf = cam_origins + t.unsqueeze(1) * cam_dirs
    
    # Filter valid hits
    valid_indices = torch.where(hit_mask)[0]
    r_surf_valid = r_surf[valid_indices]
    
    print(f"  Eye Pass: {len(valid_indices)}/{len(pixel_pos)} pixels hit the Blue Sphere.")
    
    if len(valid_indices) == 0:
        print("  No surface hits! Skipping render.")
        return

    # --- Step 2 & 3: Light Pass & Hologram Query ---
    # We use the pre-calculated ray_origins (from Light) and run the model
    
    num_source_rays = 2000 # Number of virtual sources
    indices = torch.randperm(len(ray_origins))[:num_source_rays]
    
    subset_o = ray_origins[indices]
    subset_d = ray_dirs[indices]
    subset_w = wavelengths[indices]
    subset_p = torch.randn_like(subset_o)
    subset_p = torch.nn.functional.normalize(subset_p, dim=1)
    
    model.eval()
    with torch.no_grad():
        # pred_origins: Virtual Sources r_pred
        pred_origins, _, _, pred_pol, pred_opl, pred_amp = model(
            subset_o, subset_d, subset_w, subset_p
        )
        
    # Construct Vector Source Current J
    k = 2 * np.pi / subset_w
    phase = k * pred_opl
    J = pred_amp * pred_pol * torch.exp(1j * phase)
    
    src_pos = pred_origins
    
    # --- Step 4: Green's Propagation (Virtual Source -> Surface) ---
    print(f"  Propagating {len(src_pos)} virtual sources to {len(r_surf_valid)} surface points...")
    
    solver = DyadicGreensSolver(device=device)
    k_avg = k.mean().item()
    
    # Calculate Field at Surface
    E_surf = solver.propagate(src_pos, J, r_surf_valid, k_avg)
    
    # --- Step 5: Image Formation ---
    # Map E_surf back to image pixels
    
    # Initialize Image Buffer
    IntensityImage = torch.zeros(len(pixel_pos), device=device)
    
    # Compute Intensity |E|^2
    Intensity_valid = torch.sum(torch.abs(E_surf)**2, dim=1)
    
    # Assign to valid pixels
    IntensityImage[valid_indices] = Intensity_valid
    
    # Reshape to 2D
    IntensityImage = IntensityImage.reshape(sensor_res, sensor_res).cpu().numpy()
    
    plt.figure(figsize=(8, 6))
    plt.imshow(IntensityImage, extent=[-sensor_size/2, sensor_size/2, -sensor_size/2, sensor_size/2], 
               cmap='inferno', origin='lower')
    plt.colorbar(label='Intensity |E|²')
    plt.title('Holographic Surface Interference (Green\'s Function)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.savefig(output_file, dpi=150)
    print(f"  ✓ Saved: {output_file}")


def main():
    print("=" * 70)
    print("  HOPFIELD-SIREN HYBRID PIPELINE")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # 1. Wave Physics
    U, x, dx = create_gaussian_wave(device=device)
    transformer = WignerTransformer(device=device)
    dx_val = dx.item() if isinstance(dx, torch.Tensor) else dx
    W, x_wdf, k_axis = transformer.compute_wigner_1d(U, dx_val)
    plot_wdf_phase_space(W, x_wdf, k_axis)
    
    # 2. Ray Sampling
    ray_origins, ray_dirs, wavelengths = sample_rays_and_propagate(
        W, x_wdf, k_axis, device=device
    )
    
    # 3. Oracle Setup (Composite Scene)
    # Blue Ball (Left)
    sphere_blue = AnalyticSphere3D(center=[-1.5, 0.5, 0.0], radius=1.0, ior=1.5, material_id=1, device=device)
    # Red Ball (Right)
    sphere_red = AnalyticSphere3D(center=[1.5, 0.5, 0.0], radius=1.0, ior=1.5, material_id=2, device=device)
    # White Box (Ground) - Deep and Wide
    # Placed below the spheres (y < -0.5)
    # Extended depth for perspective (Z: -30 to 10)
    ground_box = AnalyticBox3D(
        min_point=[-10.0, -2.0, -30.0], 
        max_point=[10.0, -0.5, 10.0], 
        ior=1.5, 
        material_id=3,
        device=device
    )
    
    scene_root = CompositePrimitive([sphere_blue, sphere_red, ground_box])
    oracle = CSGTrainingOracle(root=scene_root, pose=RigidPose.identity(device), device=device)
    
    # 4. Query Oracle
    wp = WavePacket3D(
        origins=ray_origins, directions=ray_dirs, 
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
    gt_routing = oracle.query_manifold(wp, torch.ones(len(ray_origins), device=device))
    
    # 5. Train Hopfield Hybrid
    model = train_hopfield_hologram(ray_origins, ray_dirs, wavelengths, gt_routing, device=device)
    
    # 6. Visualize
    visualize_hopfield_results(ray_origins, ray_dirs, wavelengths, gt_routing, model)
    
    # 7. Scan with Eye
    scan_hologram_with_eye(model, device)
    
    # 8. Render Hologram (Selective Causality)
    render_hologram_surface_interference(model, scene_root, ray_origins, ray_dirs, wavelengths, device)
    
    # 9. Temporal Coherence & Causal Caching Demo
    print("\n" + "="*50)
    print("  TEMPORAL COHERENCE & CAUSAL CACHING DEMO")
    print("="*50)
    
    # Initialize Cache
    # Note: ray_origins has 500 rays (from sample_rays_and_propagate default)
    # We need to make sure we don't ask for more than exist
    total_available_rays = len(ray_origins)
    num_rays = min(10000, total_available_rays)
    
    indices = torch.randperm(total_available_rays)[:num_rays]
    subset_o = ray_origins[indices]
    subset_d = ray_dirs[indices]
    subset_w = wavelengths[indices]
    
    cache = HolographicLightFieldCache(max_rays=num_rays, device=device)
    
    # Frame 1: Initial Illumination (Full Update)
    print("\n[Frame 1] Initial Illumination -> Full Neural Update")
    t0 = time.time()
    # We are updating the cache slots 0..num_rays-1 with the data from subset_o
    cache.update_region(torch.arange(num_rays, device=device), model, subset_o, subset_d, subset_w)
    print(f"  Neural Inference Time: {time.time()-t0:.4f}s")
    
    # Render View A (z=3.0)
    propagate_cached_hologram(cache, sensor_z=3.0, device=device, output_file='frame1_viewA.png')
    
    # Frame 2: Camera Move (No Neural Update)
    print("\n[Frame 2] Camera Move (z=3.0 -> z=4.0) -> Reuse Cache")
    t0 = time.time()
    # Note: No call to cache.update_region()!
    propagate_cached_hologram(cache, sensor_z=4.0, device=device, output_file='frame2_viewB.png')
    print(f"  Render Time (No Inference): {time.time()-t0:.4f}s")
    
    # Frame 3: Light Change (Partial Invalidation)
    print("\n[Frame 3] Light Change -> Partial Neural Update")
    # Simulate light change by perturbing 20% of rays
    num_changed = int(num_rays * 0.2)
    changed_indices = torch.randperm(num_rays, device=device)[:num_changed]
    
    # Perturb directions slightly
    new_dirs = subset_d.clone()
    new_dirs[changed_indices] += torch.randn(num_changed, 3, device=device) * 0.1
    new_dirs = new_dirs / torch.norm(new_dirs, dim=1, keepdim=True)
    
    t0 = time.time()
    # We must pass only the CHANGED subset of rays to update_region
    cache.update_region(changed_indices, model, subset_o[changed_indices], new_dirs[changed_indices], subset_w[changed_indices])
    print(f"  Partial Inference Time ({num_changed} rays): {time.time()-t0:.4f}s")
    
    # Render View B again (z=4.0) with updated light
    propagate_cached_hologram(cache, sensor_z=4.0, device=device, output_file='frame3_viewB_newlight.png')
    
    print("\nPipeline Complete.")

if __name__ == "__main__":
    main()
