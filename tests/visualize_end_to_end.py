"""
End-to-End Visual Test Scene

This script combines all currently implemented components into a single,
visual end-to-end test. It demonstrates:
1.  **Physical Layer:** A scene with multiple, distinct objects.
2.  **Pure Physics Layer:**
    -   Analytic primitives (`AnalyticSphere3D`, `AnalyticBox3D`).
    -   CSG primitives (`CSGSphereSubtraction`).
    -   Wave packet propagation via `query_manifold`.
3.  **Detector Simulation:** A simple sensor plane that records hits.

This serves as a "Known Knowns" visualizer, anchoring our documentation
in a concrete, runnable example.

Run with:
    python tests/visualize_end_to_end.py
"""

import torch
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Local imports
from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D
from src.primitives.csg import CSGSphereSubtraction
from src.manifold_engine.core.data_structures import WavePacket3D, AABB

pio.renderers.default = "browser"

# --- Helper Functions for Visualization ---

def make_sphere_mesh(center: np.ndarray, radius: float, resolution: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate XYZ grids for a sphere surface."""
    u, v = np.mgrid[0:np.pi:resolution*1j, 0:2*np.pi:resolution*1j]
    x = center[0] + radius * np.sin(u) * np.cos(v)
    y = center[1] + radius * np.cos(u)
    z = center[2] + radius * np.sin(u) * np.sin(v)
    return x, y, z

def make_box_mesh(aabb: AABB) -> list[go.Mesh3d]:
    """Generate surface meshes for a box."""
    x0, y0, z0 = aabb.min_corner
    x1, y1, z1 = aabb.max_corner
    
    # Define 8 vertices of the box
    vertices = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]
    ])
    
    # Define the 6 faces by vertex indices
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
        [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5]
    ]
    
    meshes = []
    for f in faces:
        meshes.append(go.Mesh3d(
            x=vertices[f, 0], y=vertices[f, 1], z=vertices[f, 2],
            alphahull=0, opacity=1.0, color='#8E44AD' # Purple
        ))
    return meshes

def make_sensor_plane(center: np.ndarray, half_width: float) -> go.Surface:
    """Create a square sensor plane."""
    grid = np.linspace(-half_width, half_width, 2)
    y_offset, z_offset = np.meshgrid(grid, grid)
    x = np.full_like(y_offset, center[0])
    y = center[1] + y_offset
    z = center[2] + z_offset
    return go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0.0, "#808080"], [1.0, "#A9A9A9"]],
        showscale=False, opacity=0.5, name="Sensor"
    )

# --- Main Scene Setup ---

def build_visual_scene():
    """
    Creates a Plotly figure containing all visual elements of the scene.
    """
    device = torch.device("cpu")

    # 1. Define Primitives (Physical Layer)
    
    # A simple glass sphere
    glass_sphere = AnalyticSphere3D(
        center=torch.tensor([-5.0, 0.0, 0.0]),
        radius=2.0,
        ior=1.5,
        device=device
    )

    # A solid purple box
    purple_box = AnalyticBox3D(
        min_point=[2.0, -2.0, -2.0],
        max_point=[6.0, 2.0, 2.0],
        ior=1.3,
        device=device
    )

    # A CSG object: a large sphere with a smaller sphere cut out
    base_sphere = AnalyticSphere3D(
        center=torch.tensor([0.0, 0.0, 8.0]),
        radius=3.0,
        ior=1.8, # High IOR for dramatic effect
        device=device
    )
    cutting_sphere = AnalyticSphere3D(
        center=torch.tensor([1.5, 0.0, 8.0]),
        radius=1.8,
        ior=1.0, # Air
        device=device
    )
    csg_object = CSGSphereSubtraction(base_sphere, cutting_sphere, device=device)

    primitives = {
        "Glass Sphere": glass_sphere,
        "Purple Box": purple_box,
        "CSG Object": csg_object
    }

    # 2. Create Visualization Meshes
    
    # Glass Sphere
    sphere_x, sphere_y, sphere_z = make_sphere_mesh(glass_sphere.center.numpy(), glass_sphere.radius)
    glass_sphere_mesh = go.Surface(
        x=sphere_x, y=sphere_y, z=sphere_z,
        colorscale=[[0, '#3498DB'], [1, '#85C1E9']],
        showscale=False, opacity=0.6, name="Glass Sphere"
    )

    # Purple Box
    box_meshes = make_box_mesh(purple_box.get_spatial_bound())

    # CSG Object (visualized as two spheres for simplicity)
    base_sphere_x, base_sphere_y, base_sphere_z = make_sphere_mesh(base_sphere.center.numpy(), base_sphere.radius)
    csg_base_mesh = go.Surface(
        x=base_sphere_x, y=base_sphere_y, z=base_sphere_z,
        colorscale=[[0, '#E74C3C'], [1, '#F1948A']],
        showscale=False, opacity=0.7, name="CSG Base"
    )
    
    cutter_x, cutter_y, cutter_z = make_sphere_mesh(cutting_sphere.center.numpy(), cutting_sphere.radius)
    csg_cutter_mesh = go.Surface(
        x=cutter_x, y=cutter_y, z=cutter_z,
        colorscale=[[0, '#FDFEFE'], [1, '#F4F6F7']],
        showscale=False, opacity=0.3, name="CSG Cutter"
    )

    # 3. Define Sensor and Rays
    sensor_center = np.array([-15.0, 0.0, 4.0])
    sensor_plane = make_sensor_plane(sensor_center, half_width=8.0)
    
    # Generate a grid of rays originating from the sensor
    num_rays_y, num_rays_z = 32, 32
    y_vals = torch.linspace(-6.0, 6.0, num_rays_y)
    z_vals = torch.linspace(-4.0, 12.0, num_rays_z)
    yy, zz = torch.meshgrid(y_vals, z_vals, indexing='ij')
    
    origins = torch.stack([
        torch.full_like(yy, sensor_center[0]),
        sensor_center[1] + yy,
        sensor_center[2] + zz
    ], dim=-1).reshape(-1, 3)

    directions = torch.tensor([1.0, 0.0, 0.0]).expand_as(origins)

    N = origins.shape[0]
    initial_wave_packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(N, 1, device=device),
        wavelengths=torch.ones(N, 1, device=device) * 0.55, # Green light
        optical_depth=torch.zeros(N, 1, device=device),
        phase=torch.zeros(N, 1, device=device),
        amplitude=torch.ones(N, 1, device=device),
        coherence_mask=torch.ones(N, 1, device=device),
        lumen_accum=torch.ones(N, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )

    # 4. Propagate Rays (Pure Physics Layer)
    
    ray_traces = []
    sensor_hits = torch.zeros(num_rays_y, num_rays_z)
    
    # One bounce propagation
    for i, (name, prim) in enumerate(primitives.items()):
        routing_tensor = prim.query_manifold(initial_wave_packet, lod_budget=None)
        
        hit_mask = routing_tensor.hit_mask.reshape(num_rays_y, num_rays_z)
        sensor_hits[hit_mask] = i + 1 # Mark hit with primitive index

        # Visualize rays that hit this primitive
        hits = routing_tensor.hit_mask.squeeze(-1)
        if hits.any():
            start_points = initial_wave_packet.origins[hits]
            end_points = start_points + routing_tensor.geometric_depth[hits] * initial_wave_packet.directions[hits]
            
            for j in range(start_points.shape[0]):
                ray_traces.append(go.Scatter3d(
                    x=[start_points[j, 0], end_points[j, 0]],
                    y=[start_points[j, 1], end_points[j, 1]],
                    z=[start_points[j, 2], end_points[j, 2]],
                    mode='lines',
                    line=dict(width=2, color='gray'),
                    showlegend=False
                ))

    # 5. Assemble Figures
    
    # 3D Scene Figure
    fig_3d = go.Figure(data=[
        glass_sphere_mesh,
        *box_meshes,
        csg_base_mesh,
        csg_cutter_mesh,
        sensor_plane,
        *ray_traces
    ])
    fig_3d.update_layout(
        title="End-to-End Visual Test Scene",
        scene=dict(
            xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
            aspectmode='data',
            camera=dict(eye=dict(x=-2.0, y=-2.5, z=1.0)),
            bgcolor="#F0F0F0"
        ),
        legend=dict(x=0, y=1)
    )

    # 2D Sensor Image Figure
    fig_2d = go.Figure(data=go.Heatmap(
        z=sensor_hits.numpy().T, # Transpose to match sensor orientation
        colorscale='viridis',
        showscale=True,
        colorbar=dict(
            tickvals=list(range(len(primitives) + 1)),
            ticktext=['Miss'] + list(primitives.keys())
        )
    ))
    fig_2d.update_layout(
        title="Sensor Hit Pattern (First Bounce)",
        xaxis_title="Sensor Y-axis",
        yaxis_title="Sensor Z-axis"
    )

    return fig_3d, fig_2d

if __name__ == "__main__":
    scene_fig, sensor_fig = build_visual_scene()
    scene_fig.show()
    sensor_fig.show()
