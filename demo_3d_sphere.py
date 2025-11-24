"""
3D Sphere Neural Hologram Demo

Proper implementation following the architecture:
1. Backward cone-trace from sensor (500x500 pixels)
2. Discover contribution manifold M^ε on sphere surface
3. Train neural hologram H_θ on manifold
4. Render by querying H_θ for each pixel's (position, direction) → (refracted_dir, δΩ)
5. Visualize output cones with frequency distribution (δΩ)

Physics:
    Input cone: sensor pixel with angular spread ε
    Output cone: refracted ray with angular divergence δΩ from Snell Jacobian
    Frequency painting: Interpolate δΩ spectrum between manifold samples
"""

import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from HegriVRU.primitives.analytic_3d import AnalyticSphere3D
from HegriVRU.oracles.analytic import AnalyticSnellOracle3D
from HegriVRU.discovery.manifold_3d import discover_manifold_backward_3d
from HegriVRU.training.oracle_training import train_neural_hologram, NeuralHologram3D


def main():
    print("="*70)
    print("3D Sphere Neural Hologram Demo")
    print("Architecture: Manifold → Training → Neural Rendering")
    print("="*70)
    
    # ============================================================================
    # PHASE 1: Setup Primitive and Oracle
    # ============================================================================
    print("\n[Phase 1] Creating sphere primitive and oracle...")
    sphere = AnalyticSphere3D(center=[0.0, 0.0, 15.0], radius=1.0, ior=1.5)
    oracle = AnalyticSnellOracle3D(sphere)
    print(f"✓ Sphere at z=15, radius=1.0, IOR=1.5")
    
    # ============================================================================
    # PHASE 2: Discover Contribution Manifold
    # ============================================================================
    print("\n[Phase 2] Discovering contribution manifold via backward cone-trace...")
    
    # Sensor configuration
    sensor_pos = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    sensor_dir = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    
    manifold = discover_manifold_backward_3d(
        oracle=oracle,
        sensor_positions=sensor_pos,
        sensor_directions=sensor_dir,
        wavelength=0.5,
        epsilon=0.001,  # Importance threshold for δΩ (NOT cone angle!)
        max_distance=20.0,
        num_samples=100,  # Unused (kept for API compat)
        cone_angle=0.05,  # ~2.9 degrees - smaller than sphere's 3.8° apparent size
        num_rays_per_cone=256  # Dense sampling for manifold discovery
    )
    
    M = manifold['positions'].shape[0]
    print(f"✓ Manifold points discovered: {M}")
    print(f"  Sparsity: {manifold['sparsity']:.4f}")
    print(f"  Oracle queries: {manifold['num_queries']}")
    
    if M == 0:
        print("\n❌ No manifold points - cannot proceed")
        print("   Check epsilon threshold and cone angle")
        return
    
    # ============================================================================
    # PHASE 3: Train Neural Hologram
    # ============================================================================
    print("\n[Phase 3] Training neural hologram H_θ on manifold...")
    
    hologram, metrics = train_neural_hologram(
        manifold=manifold,
        oracle=oracle,
        dimensions=3,
        num_epochs=200,
        target_psnr=40.0,  # Lower target for POC
        verbose=True
    )
    
    print(f"\n✓ Training complete:")
    print(f"  Best PSNR: {metrics['best_psnr']:.2f}dB @ epoch {metrics['best_epoch']}")
    print(f"  Retirement ready: {metrics['best_psnr'] > 40.0}")
    
    # ============================================================================
    # PHASE 4: Neural Rendering (Query H_θ for visualization)
    # ============================================================================
    print("\n[Phase 4] Rendering via neural hologram...")
    
    resolution = 64  # Start with 64x64, then scale to 500x500
    
    # Generate sensor rays (backward from pixels)
    u = torch.linspace(-0.5, 0.5, resolution)
    v = torch.linspace(-0.5, 0.5, resolution)
    grid_u, grid_v = torch.meshgrid(u, v, indexing='ij')
    
    # Ray directions based on FOV
    fov = 0.3  # ~17 degrees
    dirs_x = grid_u * np.tan(fov)
    dirs_y = grid_v * np.tan(fov)
    dirs_z = torch.ones_like(dirs_x)
    
    directions = torch.stack([dirs_x, dirs_y, dirs_z], dim=-1).view(-1, 3)
    directions = directions / torch.norm(directions, dim=1, keepdim=True)
    
    positions = sensor_pos.expand(resolution*resolution, 3)
    wavelengths = torch.full((resolution*resolution, 1), 0.5)
    
    # Query neural hologram (not oracle!)
    hologram.eval()
    with torch.no_grad():
        refracted_dirs, delta_omegas = hologram(positions, directions, wavelengths)
    
    # Reshape for image
    delta_omega_image = delta_omegas.view(resolution, resolution).cpu().numpy()
    
    print(f"✓ Neural rendering complete: {resolution}x{resolution}")
    print(f"  δΩ range: [{delta_omega_image.min():.4f}, {delta_omega_image.max():.4f}]")
    
    # ============================================================================
    # PHASE 5: Visualize with Output Cones
    # ============================================================================
    print("\n[Phase 5] Visualizing sphere with output frequency cones...")
    
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scene'}, {'type': 'heatmap'}]],
        subplot_titles=('Sphere with Output Cones (δΩ)', 'Frequency Map (δΩ)')
    )
    
    # Draw sphere
    center = sphere.center.cpu().numpy()
    radius = sphere.radius.item()
    u_sphere, v_sphere = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
    x_sphere = center[0] + radius * np.cos(u_sphere) * np.sin(v_sphere)
    y_sphere = center[1] + radius * np.sin(u_sphere) * np.sin(v_sphere)
    z_sphere = center[2] + radius * np.cos(v_sphere)
    
    fig.add_trace(go.Surface(
        x=x_sphere, y=y_sphere, z=z_sphere,
        opacity=0.3,
        colorscale='Blues',
        showscale=False,
        name='Sphere'
    ), row=1, col=1)
    
    # Draw sensor
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers',
        marker=dict(size=10, color='red', symbol='diamond'),
        name='Sensor',
        showlegend=True
    ), row=1, col=1)
    
    # Draw manifold points with output cones
    if M > 0:
        manifold_pos = manifold['positions'].cpu().numpy()
        manifold_dir = manifold['directions'].cpu().numpy()
        importance = manifold['importance'].cpu().numpy().flatten()
        
        # Show top 50 manifold points
        top_n = min(50, M)
        top_indices = np.argsort(importance)[-top_n:]
        
        for i in top_indices:
            pos = manifold_pos[i]
            out_dir = manifold_dir[i]  # This is the refracted direction
            delta_omega = importance[i]
            
            # Draw output cone (refracted ray with cone spread = δΩ)
            cone_length = 2.0
            cone_end = pos + cone_length * out_dir
            
            # Color by frequency (δΩ)
            color_val = min(1.0, delta_omega / 2.0)  # Normalize for color
            color = f'rgba(255, {int(255*(1-color_val))}, 0, 0.6)'
            
            fig.add_trace(go.Scatter3d(
                x=[pos[0], cone_end[0]],
                y=[pos[1], cone_end[1]],
                z=[pos[2], cone_end[2]],
                mode='lines',
                line=dict(color=color, width=3),
                showlegend=False,
                hovertext=f'δΩ={delta_omega:.3f}',
                hoverinfo='text'
            ), row=1, col=1)
        
        # Manifold points
        fig.add_trace(go.Scatter3d(
            x=manifold_pos[:, 0],
            y=manifold_pos[:, 1],
            z=manifold_pos[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=importance,
                colorscale='Plasma',
                showscale=True,
                colorbar=dict(title="δΩ", x=0.45)
            ),
            name='Manifold M^ε',
            showlegend=True
        ), row=1, col=1)
    
    # Frequency map (δΩ heatmap)
    fig.add_trace(go.Heatmap(
        z=delta_omega_image,
        colorscale='Hot',
        showscale=True,
        colorbar=dict(title="δΩ<br>(Frequency)", x=1.0)
    ), row=1, col=2)
    
    fig.update_layout(
        title_text=f'Neural Hologram: {M} manifold points, PSNR={metrics["best_psnr"]:.1f}dB',
        height=600,
        scene=dict(
            aspectmode='data',
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.5))
        )
    )
    
    print("\n✓ Visualization ready!")
    print("\n" + "="*70)
    print("Architecture Summary:")
    print(f"  1. Manifold discovery: {M} points")
    print(f"  2. Neural training: {metrics['best_psnr']:.2f}dB")
    print(f"  3. Output cones: δΩ ∈ [{importance.min():.3f}, {importance.max():.3f}]")
    print(f"  4. Frequency painting: Interpolated via H_θ")
    print("="*70)
    
    fig.show()


if __name__ == "__main__":
    main()
