"""
Experiment: ASM vs Stochastic Diffraction
=========================================

Compares the exact Angular Spectrum Method (ASM) wave propagation 
against the stochastic ray-based DiffractionEdgePrimitive.

Scenario: Single Slit Diffraction
- Wavelength: 500 nm (Green)
- Slit Width: 10 microns
- Propagation Distance: 100 microns (Near field / Fresnel region)
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.physics.wave_optics import AngularSpectrumSolver, rect_aperture
from src.primitives.diffraction_edge import DiffractionEdgePrimitive
from src.manifold_engine.core.data_structures import WavePacket3D

def run_experiment():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on device: {device}")

    # --- Parameters ---
    wavelength = 0.5e-6  # 500 nm
    slit_width = 10.0e-6 # 10 microns
    slit_height = 100.0e-6 # 100 microns (long slit)
    z_distance = 100.0e-6 # 100 microns
    
    # Grid for ASM
    grid_size = 1024
    fov = 200.0e-6 # 200 microns field of view
    dx = fov / grid_size
    
    # --- 1. Angular Spectrum Method (Ground Truth) ---
    print("Running ASM simulation...")
    solver = AngularSpectrumSolver((grid_size, grid_size), dx, wavelength, device=device)
    
    # Create initial field (Single Slit)
    U_0 = rect_aperture((grid_size, grid_size), dx, slit_width, slit_height, device)
    
    # Propagate
    U_z = solver.propagate(U_0, z_distance)
    
    # Intensity
    I_asm = torch.abs(U_z)**2
    I_asm = I_asm / torch.max(I_asm) # Normalize
    
    # Slice through center (y=0)
    center_idx = grid_size // 2
    x_axis = (torch.arange(grid_size, device=device) - grid_size//2) * dx
    intensity_profile_asm = I_asm[center_idx, :].cpu().numpy()
    x_axis_microns = x_axis.cpu().numpy() * 1e6

    # --- 2. Stochastic Ray Simulation ---
    print("Running Stochastic Ray simulation...")
    
    # We simulate rays passing through the slit
    num_rays = 100000
    
    # Generate rays uniformly distributed over the slit aperture at z=0
    # x in [-w/2, w/2], y in [-h/2, h/2]
    # In 3D: P1 = (-w/2, -h/2, 0), P2 = (-w/2, h/2, 0) is one edge?
    # No, let's just model the diffraction effect.
    
    # Create the edges defining the slit
    # Left edge at x = -width/2
    # Right edge at x = +width/2
    # We extend them in y from -inf to +inf (or large enough)
    
    # Note: The DiffractionEdgePrimitive logic requires rays to pass "near" the edge.
    # Here we manually construct rays that "hit" the aperture plane.
    # To use the primitive, we need to fire rays near the edges.
    
    # Let's verify the primitive logic:
    # "If distance < edge_radius + spread, trigger interaction."
    # "Random rotation around edge_dir by theta ~ Normal(0, theta_diffract)"
    # theta_diffract = wavelength / dist
    
    # Setup Rays
    # Origins: z=0, x uniform in slit, y=0 (1D simulation effectively)
    # Actually, let's distribute x across the slit.
    # But wait, the primitive works on rays passing *near* the edge (outside or inside?).
    # Usually diffraction happens at the edge.
    # Rays in the middle of the slit (far from edge) should go straight?
    # Or does the primitive represent the edge itself?
    
    # Let's instantiate the Left and Right edges.
    # Edge L: x = -slit_width/2
    # Edge R: x = +slit_width/2
    
    # Edges along Y axis
    edge_L = DiffractionEdgePrimitive(
        start_point=[-slit_width/2, -1.0, 0.0],
        end_point=[-slit_width/2, 1.0, 0.0],
        edge_radius=1.0, # Large radius to catch everything for this test?
        device=device
    )
    edge_R = DiffractionEdgePrimitive(
        start_point=[slit_width/2, -1.0, 0.0],
        end_point=[slit_width/2, 1.0, 0.0],
        edge_radius=1.0,
        device=device
    )
    
    # Create rays at z=0, passing through slit.
    # x positions uniform in [-slit_width/2, slit_width/2]
    ray_x = (torch.rand(num_rays, device=device) - 0.5) * slit_width
    ray_y = torch.zeros(num_rays, device=device)
    ray_z = torch.zeros(num_rays, device=device)
    
    origins = torch.stack([ray_x, ray_y, ray_z], dim=1)
    directions = torch.zeros((num_rays, 3), device=device)
    directions[:, 2] = 1.0 # Pointing +Z
    
    wavelengths = torch.ones((num_rays, 1), device=device) * wavelength
    spread_omega = torch.zeros((num_rays, 1), device=device) # Collimated
    
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=spread_omega,
        wavelengths=wavelengths,
        optical_depth=torch.zeros((num_rays, 1), device=device),
        phase=torch.zeros((num_rays, 1), device=device),
        amplitude=torch.ones((num_rays, 1), device=device),
        coherence_mask=torch.ones((num_rays, 1), device=device),
        lumen_accum=torch.zeros((num_rays, 1), device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    # Interact with Edges
    # In the full engine, this happens via BVH. Here we manually query.
    
    # Query Left Edge
    routing_L = edge_L.query_manifold(packet, torch.ones(num_rays, device=device))
    
    # Query Right Edge
    # Note: query_manifold doesn't modify packet, returns routing. 
    # But `diffracted_dir` in routing is what we want.
    # However, a ray might interact with both? No, assume closest.
    # But here rays are between edges.
    # Distance to L: x - (-w/2) = x + w/2
    # Distance to R: w/2 - x
    
    dist_L = torch.abs(packet.origins[:, 0] - (-slit_width/2))
    dist_R = torch.abs(packet.origins[:, 0] - (slit_width/2))
    
    # Determine which edge affects the ray more (or both?)
    # Primitive logic: "dist < threshold".
    # Since we set large radius, both might hit.
    # In reality, diffraction dominates near the edge.
    # Let's apply the one that is closer.
    
    mask_L = dist_L < dist_R
    mask_R = ~mask_L
    
    # Apply L
    # We can't easily "apply only to mask" with the current API without constructing subsets.
    # Let's just process all against L, then all against R, and blend?
    # Or just loop (slow) or mask manually.
    
    # Let's trust the primitive's internal logic for "hit". 
    # But wait, query_manifold returns next_direction.
    # We want to see how the primitive bends the rays.
    
    # Let's assume rays interact with the closest edge.
    # We construct a composite next_direction.
    
    # Getting results from L
    # We need to compute dist manually to match primitive logic to check "hit"?
    # Primitive returns hit_mask.
    
    # Let's just run query on all, see what happens.
    res_L = edge_L.query_manifold(packet, torch.tensor([1.0], device=device))
    res_R = edge_R.query_manifold(packet, torch.tensor([1.0], device=device))
    
    # Combine
    # If mask_L, use res_L.next_direction
    # If mask_R, use res_R.next_direction
    
    final_dirs = torch.where(mask_L.unsqueeze(-1), res_L.next_direction, res_R.next_direction)
    
    # Propagate to screen at z_distance
    # Position = Origin + Direction * (z_dist / dir_z)
    # t = z_dist / dir.z
    t = z_distance / (final_dirs[:, 2] + 1e-9)
    impact_x = origins[:, 0] + final_dirs[:, 0] * t
    
    # --- Binning for Histogram ---
    # We simulate the detector screen
    impact_x_cpu = impact_x.detach().cpu().numpy()
    
    # Define bins matching the ASM x-axis
    bins = np.linspace(x_axis_microns.min()*1e-6, x_axis_microns.max()*1e-6, grid_size)
    hist, _ = np.histogram(impact_x_cpu, bins=bins)
    
    # Normalize Histogram
    hist = hist.astype(float)
    hist = hist / hist.max()
    
    # Align centers for plotting
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_centers_microns = bin_centers * 1e6

    # --- Visualization ---
    plt.figure(figsize=(12, 6))
    
    # Plot ASM
    plt.plot(x_axis_microns, intensity_profile_asm, 'b-', label='ASM (Exact Wave Optics)', linewidth=2)
    
    # Plot Stochastic
    plt.plot(bin_centers_microns, hist, 'r-', label='Stochastic Rays (Current)', alpha=0.6, linewidth=1)
    
    plt.title(f'Single Slit Diffraction: Wavelength={wavelength*1e9:.0f}nm, Width={slit_width*1e6:.1f}µm, Z={z_distance*1e6:.0f}µm')
    plt.xlabel('Position on Screen (microns)')
    plt.ylabel('Normalized Intensity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_path = 'diffraction_comparison.png'
    plt.savefig(output_path)
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    run_experiment()

