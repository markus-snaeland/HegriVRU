"""Rebuilt single-sphere pipeline visualizer for the indigo scene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

from HegriVRU.primitives.analytic_3d import AnalyticSphere3D
from HegriVRU.oracles.analytic import AnalyticSnellOracle3D
from HegriVRU.discovery.manifold_3d import discover_manifold_backward_3d
from HegriVRU.training.oracle_training import train_neural_hologram

import plotly.io as pio

pio.renderers.default = "browser"


TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPHERE_RADIUS = 1.0
SPHERE_IOR = 1.52
SPHERE_COLOR = "indigo"
SENSOR_RESOLUTION = 400
SENSOR_DISTANCE_FACTOR = 8.0
SENSOR_PLANE_EXTENT = 1.5 * SPHERE_RADIUS
WAVELENGTH = 0.53
CHUNK_SIZE = 32_000
MANIFOLD_SENSOR_GRID = 25
MANIFOLD_RAYS_PER_CONE = 128
MAX_VISUALIZED_RAYS = 36
MANIFOLD_IMPORTANCE_EPS = 1e-4


@dataclass
class SceneConfig:
    sphere: AnalyticSphere3D
    oracle: AnalyticSnellOracle3D
    sensor_distance: float
    sensor_positions: torch.Tensor
    sensor_directions: torch.Tensor


def _configure_sensor_array(
    sensor_distance: float,
    center: torch.Tensor,
    grid_size: int = MANIFOLD_SENSOR_GRID,
    extent: float = SENSOR_PLANE_EXTENT,
) -> Tuple[torch.Tensor, torch.Tensor]:
    coords = torch.linspace(-extent, extent, grid_size, device=TORCH_DEVICE)
    grid_x, grid_y = torch.meshgrid(coords, coords, indexing="xy")
    z_plane = torch.full_like(grid_x.reshape(-1), center[2] + sensor_distance)
    positions = torch.stack([
        grid_x.reshape(-1) + center[0],
        grid_y.reshape(-1) + center[1],
        z_plane,
    ], dim=-1)
    dirs = center.unsqueeze(0) - positions
    dirs = dirs / (torch.norm(dirs, dim=-1, keepdim=True) + 1e-8)
    return positions, dirs


def build_scene() -> SceneConfig:
    sphere = AnalyticSphere3D(center=[0.0, 0.0, 0.0], radius=SPHERE_RADIUS, ior=SPHERE_IOR, device=TORCH_DEVICE)
    oracle = AnalyticSnellOracle3D(primitive=sphere, device=TORCH_DEVICE)
    sensor_distance = SENSOR_DISTANCE_FACTOR * SPHERE_RADIUS
    sensor_positions, sensor_directions = _configure_sensor_array(sensor_distance, sphere.center)
    return SceneConfig(
        sphere=sphere,
        oracle=oracle,
        sensor_distance=sensor_distance,
        sensor_positions=sensor_positions,
        sensor_directions=sensor_directions,
    )


def _create_sensor_grid(resolution: int, extent: float, z_value: float):
    lin = torch.linspace(-extent, extent, resolution)
    xv, yv = torch.meshgrid(lin, lin, indexing="xy")
    zv = torch.full_like(xv, z_value)
    return xv, yv, zv


def discover_and_train(scene: SceneConfig):
    max_surface_angle = float(np.arctan(SPHERE_RADIUS / scene.sensor_distance)) * 1.1
    print(f"Manifold sensor grid: {scene.sensor_positions.shape[0]} samples, cone angle {max_surface_angle:.3f} rad")
    manifold = discover_manifold_backward_3d(
        oracle=scene.oracle,
        sensor_positions=scene.sensor_positions,
        sensor_directions=scene.sensor_directions,
        wavelength=WAVELENGTH,
        epsilon=MANIFOLD_IMPORTANCE_EPS,
        max_distance=scene.sensor_distance + 5.0 * SPHERE_RADIUS,
        cone_angle=max_surface_angle,
        num_rays_per_cone=MANIFOLD_RAYS_PER_CONE,
    )

    if manifold['positions'].shape[0] == 0:
        raise RuntimeError("Manifold discovery returned zero points. Adjust epsilon or cone settings.")

    hologram, metrics = train_neural_hologram(
        manifold=manifold,
        oracle=scene.oracle,
        dimensions=3,
        num_epochs=600,
        target_psnr=40.0,
        verbose=True,
    )
    hologram.to(TORCH_DEVICE)
    metrics['manifold_points'] = int(manifold['positions'].shape[0])
    return manifold, hologram, metrics


def sample_sensor_field(model, scene: SceneConfig):
    center = scene.sphere.center.detach().to(TORCH_DEVICE)
    z_plane = float(center[2] + scene.sensor_distance)
    xv, yv, zv = _create_sensor_grid(SENSOR_RESOLUTION, SENSOR_PLANE_EXTENT, z_plane)
    origins = torch.stack([xv.flatten(), yv.flatten(), zv.flatten()], dim=-1).to(TORCH_DEVICE)
    directions = center.unsqueeze(0) - origins
    directions = directions / (torch.norm(directions, dim=-1, keepdim=True) + 1e-8)

    oc = origins - center
    radius = scene.sphere.radius.to(TORCH_DEVICE)
    b = 2 * torch.sum(oc * directions, dim=-1)
    c = torch.sum(oc * oc, dim=-1) - radius**2
    discriminant = b**2 - 4 * c
    sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))
    t = (-b - sqrt_disc) / 2.0
    hit_mask = (discriminant >= 0) & (t > 0)

    field = torch.zeros(origins.shape[0], device=TORCH_DEVICE)
    if hit_mask.any():
        hit_points = origins + t.unsqueeze(-1) * directions
        hit_points = hit_points[hit_mask]
        hit_dirs = directions[hit_mask]
        wavelengths = torch.full((hit_points.shape[0], 1), WAVELENGTH, device=TORCH_DEVICE)

        model.eval()
        with torch.no_grad():
            preds: List[torch.Tensor] = []
            for start in range(0, hit_points.shape[0], CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, hit_points.shape[0])
                _, delta = model(hit_points[start:end], hit_dirs[start:end], wavelengths[start:end])
                preds.append(delta.squeeze(-1))

        field[hit_mask] = torch.cat(preds, dim=0)

    field = field.view(SENSOR_RESOLUTION, SENSOR_RESOLUTION).cpu().numpy()
    return xv.cpu().numpy(), yv.cpu().numpy(), field


def wavefunction_to_rgb(field: np.ndarray) -> np.ndarray:
    magnitude = np.abs(field)
    range_span = np.ptp(magnitude)
    norm = (magnitude - magnitude.min()) / (range_span + 1e-8)
    rgb = np.clip(norm[..., None] * np.array([68, 1, 84]), 0, 255).astype(np.uint8)
    return rgb


def create_sphere_mesh(sphere: AnalyticSphere3D) -> go.Surface:
    center = sphere.center.detach().cpu().numpy()
    radius = float(sphere.radius.detach().cpu().item())
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    surface_color = np.ones_like(x)
    return go.Surface(
        x=x,
        y=y,
        z=z,
        surfacecolor=surface_color,
        colorscale=[[0, SPHERE_COLOR], [1, SPHERE_COLOR]],
        showscale=False,
        opacity=0.85,
        name="Sphere",
    )


def compute_sensor_ray_segments(scene: SceneConfig, max_segments: int = MAX_VISUALIZED_RAYS) -> List[Tuple[np.ndarray, np.ndarray]]:
    positions = scene.sensor_positions.detach().cpu()
    directions = scene.sensor_directions.detach().cpu()
    center = scene.sphere.center.detach().cpu()
    radius = float(scene.sphere.radius.detach().cpu())

    if positions.shape[0] == 0:
        return []

    idx = torch.linspace(0, positions.shape[0] - 1, steps=min(max_segments, positions.shape[0])).long()
    segments: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in idx.tolist():
        origin = positions[i]
        direction = directions[i]
        hit = _intersect_sphere(origin, direction, center, radius)
        if hit is not None:
            segments.append((origin.numpy(), hit.numpy()))
    return segments


def _intersect_sphere(origin: torch.Tensor, direction: torch.Tensor, center: torch.Tensor, radius: float):
    if center.device != origin.device:
        center = center.to(origin.device)
    oc = origin - center
    b = 2 * torch.dot(oc, direction)
    c = torch.dot(oc, oc) - radius**2
    disc = b**2 - 4 * c
    if disc < 0:
        return None
    t = (-b - torch.sqrt(disc)) / 2
    if t < 0:
        return None
    return origin + t * direction


def make_figure(scene: SceneConfig, metrics, sensor_rgb, ray_segments):
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"type": "scene", "rowspan": 2}, {"type": "xy"}], [None, {"type": "xy"}]],
        subplot_titles=("3D Scene", "Training PSNR", "Sensor Field"),
        horizontal_spacing=0.1,
        vertical_spacing=0.07,
    )

    sphere_trace = create_sphere_mesh(scene.sphere)
    fig.add_trace(sphere_trace, row=1, col=1)

    for start, end in ray_segments:
        fig.add_trace(
            go.Scatter3d(x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]], mode="lines",
                         line=dict(color="white", width=3)), row=1, col=1
        )

    psnr_history = metrics.get("test_psnr") or metrics.get("train_psnr") or []
    if psnr_history:
        fig.add_trace(
            go.Scatter(x=list(range(len(psnr_history))), y=psnr_history, mode="lines+markers", name="PSNR"),
            row=1,
            col=2,
        )
    else:
        fig.add_trace(
            go.Scatter(x=[0], y=[metrics.get("best_psnr", 0.0)], mode="markers", name="PSNR"),
            row=1,
            col=2,
        )

    fig.add_trace(go.Image(z=sensor_rgb, colormodel="rgb"), row=2, col=2)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="PSNR (dB)", row=1, col=2)
    fig.update_xaxes(title_text="Sensor X", row=2, col=2)
    fig.update_yaxes(title_text="Sensor Y", row=2, col=2)
    fig.update_layout(
        height=900,
        width=1400,
        scene=dict(aspectmode="data", xaxis_title="X", yaxis_title="Y", zaxis_title="Z"),
        title="HegriVRU Indigo Sphere",
        margin=dict(l=20, r=20, t=60, b=20),
        plot_bgcolor="#000",
        paper_bgcolor="#000",
        font=dict(color="#eee"),
    )

    stats_text = (
        f"Manifold points: {int(metrics.get('manifold_points', 0))}<br>"
        f"Best PSNR: {metrics.get('best_psnr', 0.0):.2f} dB"
    )
    fig.add_annotation(
        text=stats_text,
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.02,
        showarrow=False,
        font=dict(color="#eee"),
        bgcolor="rgba(0,0,0,0.6)",
    )
    return fig


def main():
    scene = build_scene()
    manifold, model, metrics = discover_and_train(scene)
    xv, yv, field = sample_sensor_field(model, scene)
    sensor_rgb = wavefunction_to_rgb(field)
    ray_segments = compute_sensor_ray_segments(scene)
    fig = make_figure(scene, metrics, sensor_rgb, ray_segments)
    fig.show()


if __name__ == "__main__":
    main()
