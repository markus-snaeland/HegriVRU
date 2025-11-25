"""Blue Ball vs White Sensor Visualization.

Creates a minimal 3D scene with:
- a blue sphere ("ball") at the origin
- a white square sensor plane placed 8 ball-diameters away along +Z

Run with:
    python visualize_blue_ball.py
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

pio.renderers.default = "browser"

BALL_RADIUS = 1.0
BALL_CENTER = np.array([0.0, 0.0, 0.0])
DIAMETERS_TO_SENSOR = 8  # sensor distance expressed in ball diameters
SENSOR_HALF_WIDTH = BALL_RADIUS * 2.5  # arbitrarily scale sensor footprint


def make_sphere_mesh(center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate XYZ grids for a sphere surface."""
    u, v = np.mgrid[0 : np.pi : 48j, 0 : 2 * np.pi : 48j]
    x = center[0] + radius * np.sin(u) * np.cos(v)
    y = center[1] + radius * np.sin(u) * np.sin(v)
    z = center[2] + radius * np.cos(u)
    return x, y, z


def make_sensor_mesh(z_height: float, half_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a square plane aligned with the XY-plane at the given height."""
    grid = np.linspace(-half_width, half_width, 2)
    x, y = np.meshgrid(grid, grid)
    z = np.full_like(x, z_height)
    return x, y, z


def build_scene() -> go.Figure:
    """Assemble the Plotly figure for the scene."""
    sensor_distance = DIAMETERS_TO_SENSOR * 2 * BALL_RADIUS  # convert diameters to absolute units
    sensor_z = BALL_CENTER[2] + sensor_distance

    sphere_x, sphere_y, sphere_z = make_sphere_mesh(BALL_CENTER, BALL_RADIUS)
    sensor_x, sensor_y, sensor_z = make_sensor_mesh(sensor_z, SENSOR_HALF_WIDTH)

    sphere = go.Surface(
        x=sphere_x,
        y=sphere_y,
        z=sphere_z,
        colorscale=[[0.0, "#4C8BF5"], [1.0, "#1A4FB0"]],
        showscale=False,
        opacity=0.95,
        name="Blue Ball",
    )

    sensor = go.Surface(
        x=sensor_x,
        y=sensor_y,
        z=sensor_z,
        colorscale=[[0.0, "#FFFFFF"], [1.0, "#F5F5F5"]],
        showscale=False,
        opacity=0.9,
        name="Sensor",
    )

    connector = go.Scatter3d(
        x=[BALL_CENTER[0], BALL_CENTER[0]],
        y=[BALL_CENTER[1], BALL_CENTER[1]],
        z=[BALL_CENTER[2], sensor_z],
        mode="lines",
        line=dict(color="#FFB347", width=6, dash="dot"),
        name="Distance",
    )

    text_label = go.Scatter3d(
        x=[BALL_CENTER[0] + SENSOR_HALF_WIDTH * 0.6],
        y=[BALL_CENTER[1]],
        z=[sensor_z],
        mode="text",
        text=[f"Sensor offset: {DIAMETERS_TO_SENSOR} diameters"],
        textposition="middle right",
        textfont=dict(size=14, color="#444"),
        showlegend=False,
    )

    fig = go.Figure(data=[sphere, sensor, connector, text_label])
    fig.update_layout(
        title=dict(text="Blue Ball + White Sensor (8 diameters offset)", x=0.5),
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
            bgcolor="#FAFAFA",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def main() -> None:
    fig = build_scene()
    fig.show()


if __name__ == "__main__":
    main()
