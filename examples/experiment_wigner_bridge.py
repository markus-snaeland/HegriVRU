"""
Experiment: Wigner Bridge (Wave -> Ray)
=======================================

Demonstrates the full pipeline from Wave Optics to Ray Sampling via the Wigner Distribution Function.

1. Generate Scalar Field for Single Slit (ASM)
2. Compute Wigner Distribution Function (WDF)
3. Visualize Phase Space (Position vs Momentum)
4. Sample Rays from WDF (The "Neural Training Data")
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.physics.wave_optics import AngularSpectrumSolver, rect_aperture
from src.physics.wigner import WignerTransformer

def run_experiment():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on device: {device}")

    # --- 1. Setup Wave Field (Single Slit) ---
    wavelength = 0.5e-6  # 500 nm
    slit_width = 20.0e-6 # 20 microns (wider slit for richer phase space)
    slit_height = 100.0e-6
    
    grid_size = 512
    fov = 100.0e-6 # 100 microns
    dx = fov / grid_size
    
    # Create Field at Aperture (z=0)
    # 1D slice for visualization
    # We create 2D aperture, then take center slice
    U_2d = rect_aperture((grid_size, grid_size), dx, slit_width, slit_height, device)
    U_1d = U_2d[grid_size//2, :] # Center slice
    
    # --- 2. Compute Wigner Function ---
    print("Computing Wigner Distribution...")
    transformer = WignerTransformer(device=device)
    W, x_axis, k_axis = transformer.compute_wigner_1d(U_1d, dx)
    
    # Convert k to angle (theta approx k / k0)
    k0 = 2 * np.pi / wavelength
    theta_axis = torch.asin(k_axis / k0) # Exact angle
    # Note: k_axis from FFT might exceed k0 (evanescent). clamp or mask.
    mask_prop = torch.abs(k_axis) < k0
    
    # --- 3. Visualization ---
    W_cpu = W.cpu().numpy()
    x_cpu = x_axis.cpu().numpy() * 1e6 # microns
    k_cpu = k_axis.cpu().numpy()
    theta_cpu = theta_axis.cpu().numpy() * 180 / np.pi # degrees
    
    # Handle NaNs in theta (evanescent)
    theta_cpu = np.nan_to_num(theta_cpu)
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Wigner Phase Space
    plt.subplot(2, 2, 1)
    # Use theta for Y axis for physical intuition
    # We need to reshape W to match theta bounds or just imshow
    # imshow is easiest, but axes need care.
    
    extent = [x_cpu.min(), x_cpu.max(), theta_cpu.min(), theta_cpu.max()]
    
    # W contains negative values! Use diverging colormap.
    limit = np.max(np.abs(W_cpu))
    plt.imshow(W_cpu.T, extent=extent, origin='lower', cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
    plt.colorbar(label='Wigner Density')
    plt.xlabel('Position (µm)')
    plt.ylabel('Angle (degrees)')
    plt.title('Wigner Phase Space W(x, θ)')
    plt.ylim(-10, 10) # Zoom in on +/- 10 degrees
    
    # Plot 2: Spatial Intensity (Marginal over k)
    plt.subplot(2, 2, 2)
    I_x = W.sum(dim=1).cpu().numpy() # Integrate over k
    I_exact = (torch.abs(U_1d)**2).cpu().numpy()
    
    plt.plot(x_cpu, I_x / I_x.max(), 'b-', label='Marginal Integral (from WDF)')
    plt.plot(x_cpu, I_exact / I_exact.max(), 'r--', label='Exact Intensity |U|^2')
    plt.xlabel('Position (µm)')
    plt.title('Spatial Intensity Check')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: Sampled Rays (The Bridge)
    plt.subplot(2, 2, 3)
    num_rays = 5000
    origins, directions_k = transformer.sample_rays_from_wigner(W, x_axis, k_axis, num_rays)
    
    origins_cpu = origins.cpu().numpy() * 1e6
    directions_theta = np.arcsin(directions_k.cpu().numpy() / k0) * 180 / np.pi
    
    plt.scatter(origins_cpu, directions_theta, s=1, alpha=0.1, c='g')
    plt.xlabel('Position (µm)')
    plt.ylabel('Angle (degrees)')
    plt.title(f'Sampled Rays (N={num_rays})')
    plt.xlim(x_cpu.min(), x_cpu.max())
    plt.ylim(-10, 10)
    plt.grid(True)
    
    # Plot 4: Far-Field Projection (just to show diffraction pattern)
    # The angle distribution *is* the far field pattern!
    plt.subplot(2, 2, 4)
    I_theta = W.sum(dim=0).cpu().numpy() # Integrate over x
    plt.plot(theta_cpu, I_theta / I_theta.max(), 'k-')
    plt.xlabel('Angle (degrees)')
    plt.title('Angular Spectrum (Far Field Pattern)')
    plt.xlim(-5, 5)
    plt.grid(True)
    
    plt.tight_layout()
    output_path = 'wigner_bridge_result.png'
    plt.savefig(output_path)
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    run_experiment()

