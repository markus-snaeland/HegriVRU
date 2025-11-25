"""
Multi-Object Scene Visualization

Creates a 3D scene with:
- A white floor plane.
- Several colored balls resting on the floor.
- A yellow wall positioned in the distance.

Run with:
    python tests/visualize_scene.py
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

pio.renderers.default = "browser"

BALL_RADIUS = 1.0
NUM_BALLS = 5
WALL_DISTANCE_DIAMETERS = 20
FLOOR_WIDTH = 50.0
WALL_WIDTH = 50.0
WALL_HEIGHT = 25.0
SENSOR_HALF_WIDTH = 4.0


def make_sphere_mesh(center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate XYZ grids for a sphere surface."""
    u, v = np.mgrid[0 : np.pi : 48j, 0 : 2 * np.pi : 48j]
    x = center[0] + radius * np.sin(u) * np.cos(v)
    y = center[1] + radius * np.sin(u) * np.sin(v)
    z = center[2] + radius * np.cos(u)
    return x, y, z


def make_plane_mesh(
    y_level: float, width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a square plane for the floor."""
    grid = np.linspace(-width / 2, width / 2, 2)
    x, z = np.meshgrid(grid, grid)
    y = np.full_like(x, y_level)
    return x, y, z


def make_wall_mesh(
    z_pos: float, width: float, height: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a vertical plane for the wall."""
    x_grid = np.linspace(-width / 2, width / 2, 2)
    y_grid = np.linspace(0, height, 2)
    x, y = np.meshgrid(x_grid, y_grid)
    z = np.full_like(x, z_pos)
    return x, y, z


def make_sensor_mesh(
    center: np.ndarray, half_width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a square sensor plane facing the +Z direction."""
    grid = np.linspace(-half_width, half_width, 2)
    x_offset, y_offset = np.meshgrid(grid, grid)
    x = center[0] + x_offset
    y = center[1] + y_offset
    z = np.full_like(x, center[2])
    return x, y, z


def ray_sphere_intersect(
    ray_origin: np.ndarray, ray_direction: np.ndarray, sphere_center: np.ndarray, sphere_radius: float
) -> float | None:
    """Calculate intersection of a ray and a sphere.

    Returns the distance `t` to the intersection point, or None if no hit.
    """
    oc = ray_origin - sphere_center
    a = np.dot(ray_direction, ray_direction)
    b = 2.0 * np.dot(oc, ray_direction)
    c = np.dot(oc, oc) - sphere_radius * sphere_radius
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None
    else:
        t = (-b - np.sqrt(discriminant)) / (2.0 * a)
        return t if t > 0 else None


def build_scene() -> go.Figure:
    """Assemble the Plotly figure for the scene."""
    # --- Floor ---
    floor_x, floor_y, floor_z = make_plane_mesh(0.0, FLOOR_WIDTH)
    floor = go.Surface(
        x=floor_x,
        y=floor_y,
        z=floor_z,
        colorscale=[[0.0, "#FFFFFF"], [1.0, "#F5F5F5"]],
        showscale=False,
        name="Floor",
    )

    # --- Balls ---
    balls = []
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FED766", "#2AB7CA"]
    for i in range(NUM_BALLS):
        # Arrange balls in a circle
        angle = 2 * np.pi * i / NUM_BALLS
        x_pos = np.cos(angle) * FLOOR_WIDTH / 6
        z_pos = np.sin(angle) * FLOOR_WIDTH / 6
        
        center = np.array([x_pos, BALL_RADIUS, z_pos])
        sphere_x, sphere_y, sphere_z = make_sphere_mesh(center, BALL_RADIUS)
        
        ball_surface = go.Surface(
            x=sphere_x,
            y=sphere_y,
            z=sphere_z,
            colorscale=[[0, colors[i % len(colors)]], [1, colors[i % len(colors)]]],
            showscale=False,
            name=f"Ball {i+1}",
        )
        balls.append(ball_surface)

    # --- Wall ---
    wall_distance = WALL_DISTANCE_DIAMETERS * 2 * BALL_RADIUS
    wall_x, wall_y, wall_z = make_wall_mesh(wall_distance, WALL_WIDTH, WALL_HEIGHT)
    wall = go.Surface(
        x=wall_x,
        y=wall_y,
        z=wall_z,
        colorscale=[[0.0, "#FFD700"], [1.0, "#FFC700"]],  # Yellow
        showscale=False,
        name="Wall",
    )

    # --- Sensor ---
    sensor_center = np.array([-20.0, 5.0, 0.0])
    sensor_x, sensor_y, sensor_z = make_sensor_mesh(sensor_center, SENSOR_HALF_WIDTH)
    sensor = go.Surface(
        x=sensor_x,
        y=sensor_y,
        z=sensor_z,
        colorscale=[[0.0, "#808080"], [1.0, "#A9A9A9"]],
        showscale=False,
        opacity=0.7,
        name="Sensor",
    )

    # --- Ray Tracing ---
    rays = []
    sensor_image = np.zeros((64, 64))
    
    # Define ball centers and colors
    ball_centers = []
    for i in range(NUM_BALLS):
        angle = 2 * np.pi * i / NUM_BALLS
        x_pos = np.cos(angle) * FLOOR_WIDTH / 6
        z_pos = np.sin(angle) * FLOOR_WIDTH / 6
        ball_centers.append(np.array([x_pos, BALL_RADIUS, z_pos]))

    for i, y_val in enumerate(np.linspace(sensor_center[1] - SENSOR_HALF_WIDTH, sensor_center[1] + SENSOR_HALF_WIDTH, 64)):
        for j, x_val in enumerate(np.linspace(sensor_center[0] - SENSOR_HALF_WIDTH, sensor_center[0] + SENSOR_HALF_WIDTH, 64)):
            ray_origin = np.array([x_val, y_val, sensor_center[2]])
            ray_direction = np.array([0, 0, 1.0])  # Pointing towards the wall

            min_t = float('inf')
            hit_color_index = -1

            # Check intersection with balls
            for ball_idx, ball_center in enumerate(ball_centers):
                t = ray_sphere_intersect(ray_origin, ray_direction, ball_center, BALL_RADIUS)
                if t and t < min_t:
                    min_t = t
                    hit_color_index = ball_idx

            # Check intersection with wall
            if min_t == float('inf'):
                # No ball hit, check for wall
                t_wall = (wall_distance - ray_origin[2]) / ray_direction[2]
                if t_wall > 0:
                    min_t = t_wall
                    sensor_image[i, j] = 0.5 # Gray for wall
            
            if hit_color_index != -1:
                sensor_image[i, j] = (hit_color_index + 1) / (NUM_BALLS + 1)

    # --- Create Figures ---
    fig_3d = go.Figure(data=[floor, wall, *balls, sensor])
    fig_2d = go.Figure(data=go.Image(z=sensor_image))

    # --- Update Layouts ---
    fig_3d.update_layout(
        title=dict(text="Multi-Object 3D Scene", x=0.5),
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
            bgcolor="#E8F0F2",
            camera=dict(eye=dict(x=-1.5, y=0.8, z=1.5)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig_2d.update_layout(
        title=dict(text="Sensor View", x=0.5),
        xaxis_title="Sensor X",
        yaxis_title="Sensor Y",
    )
    
    return fig_3d, fig_2d


def main() -> None:
    fig_3d, fig_2d = build_scene()
    fig_3d.show()
    fig_2d.show()


if __name__ == "__main__":
    main()
