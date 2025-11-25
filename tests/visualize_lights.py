import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import torch
import matplotlib.pyplot as plt

from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from HegriVRU.training.oracle_training import train_neural_hologram


@dataclass
class PointLight:
    position: Tuple[float, float]
    intensity: float = 1.0  # radiant intensity scalar
    spread: float = math.pi / 2  # hemisphere spread angle (radians)

    def sample_directions(self, n: int) -> np.ndarray:
        # cosine-weighted hemisphere pointing downward (negative y)
        dirs = []
        for _ in range(n):
            u = random.random()
            theta = self.spread * math.sqrt(u)  # bias towards center
            phi = 2 * math.pi * random.random()
            dx = math.sin(theta) * math.cos(phi)
            dy = -abs(math.cos(theta))  # ensure downward
            dirs.append([dx, dy])
        return np.array(dirs)


def intersect_circle(origin: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float):
    oc = origin - center
    a = np.dot(direction, direction)
    b = 2 * np.dot(oc, direction)
    c = np.dot(oc, oc) - radius * radius
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    sqrt_disc = math.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    t = None
    for candidate in [t1, t2]:
        if candidate > 1e-6 and (t is None or candidate < t):
            t = candidate
    if t is None:
        return None
    point = origin + t * direction
    return t, point


def refract_direction(point: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float, ior: float):
    normal = (point - center) / np.linalg.norm(point - center)
    d = direction / np.linalg.norm(direction)
    n = normal
    if np.dot(d, n) > 0:
        n = -n
    eta = 1.0 / ior
    cosi = -np.dot(n, d)
    cost2 = 1 - eta * eta * (1 - cosi * cosi)
    if cost2 < 0:
        return d - 2 * np.dot(d, n) * n
    t = eta * d + (eta * cosi - math.sqrt(cost2)) * n
    return t / np.linalg.norm(t)


def build_manifold_from_rays(rays: List[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]], lens_center, lens_radius, lens_ior) -> Dict[str, torch.Tensor]:
    positions = []
    directions = []
    importance = []
    primitive_ids = []
    wavelengths = []
    for origin, hit_point, final_point, reached in rays:
        if hit_point is None:
            continue
        # incoming direction at hit
        incoming = hit_point - origin
        incoming = incoming / np.linalg.norm(incoming)
        positions.append(hit_point.tolist())
        directions.append(incoming.tolist())
        # simplistic importance: 1 if reaches sensor else 0.5 else
        importance.append(1.0 if reached else 0.5)
        primitive_ids.append(0)
        wavelengths.append([0.55])  # monochromatic 550nm
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if len(positions) == 0:
        raise RuntimeError("No manifold hits collected; adjust light placement or ray count.")
    return {
        'positions': torch.tensor(positions, dtype=torch.float32, device=device),
        'directions': torch.tensor(directions, dtype=torch.float32, device=device),
        'importance': torch.tensor(importance, dtype=torch.float32, device=device),
        'primitive_ids': torch.tensor(primitive_ids, dtype=torch.int64, device=device),
        'wavelengths': torch.tensor(wavelengths, dtype=torch.float32, device=device)
    }


def trace_scene(lights: List[PointLight], n_rays_per_light: int, lens_center=(0.0, 2.5), lens_radius=1.5,
                lens_ior=1.5, sensor_y=0.0, sensor_width=(-3.0, 3.0), n_sensor_pixels=128,
                use_hologram=False, hologram_model=None):
    sensor_bins = np.linspace(sensor_width[0], sensor_width[1], n_sensor_pixels + 1)
    sensor_intensity_oracle = np.zeros(n_sensor_pixels, dtype=float)
    sensor_intensity_hologram = np.zeros(n_sensor_pixels, dtype=float)
    all_rays = []

    for light in lights:
        dirs = light.sample_directions(n_rays_per_light)
        origin = np.array(light.position, dtype=float)
        for d in dirs:
            d = d / np.linalg.norm(d)
            hit = intersect_circle(origin, d, np.array(lens_center), lens_radius)
            if hit is not None:
                _, hit_point = hit
                if use_hologram and hologram_model is not None:
                    pos_t = torch.tensor(hit_point, dtype=torch.float32).unsqueeze(0)
                    dir_t = torch.tensor(d, dtype=torch.float32).unsqueeze(0)
                    wl_t = torch.tensor([[0.55]], dtype=torch.float32)
                    pred_dir, _ = hologram_model(pos_t, dir_t, wl_t)
                    pred = pred_dir.detach().cpu().numpy()[0]
                    new_dir = pred / np.linalg.norm(pred)
                else:
                    new_dir = refract_direction(hit_point, d, np.array(lens_center), lens_radius, lens_ior)
                new_origin = hit_point + 1e-3 * new_dir
            else:
                new_origin = origin
                new_dir = d
                hit_point = None

            if new_dir[1] == 0:
                reached = False
                final_point = None
            else:
                t_plane = (sensor_y - new_origin[1]) / new_dir[1]
                if t_plane > 0:
                    final_point = new_origin + t_plane * new_dir
                    if sensor_width[0] <= final_point[0] <= sensor_width[1]:
                        reached = True
                        bin_idx = np.searchsorted(sensor_bins, final_point[0], side='right') - 1
                        if 0 <= bin_idx < n_sensor_pixels:
                            sensor_intensity_oracle[bin_idx] += light.intensity
                            if use_hologram:
                                sensor_intensity_hologram[bin_idx] += light.intensity
                    else:
                        reached = False
                else:
                    reached = False
                    final_point = None
            all_rays.append((origin.copy(), hit_point, final_point, reached))

    return {
        'sensor_oracle': sensor_intensity_oracle,
        'sensor_hologram': sensor_intensity_hologram if use_hologram else None,
        'sensor_bins': sensor_bins,
        'rays': all_rays
    }


def train_hologram_from_rays(rays, lens_center, lens_radius, lens_ior):
    primitive = AnalyticCircle2D(center=list(lens_center), radius=lens_radius, ior=lens_ior)
    oracle = AnalyticSnellOracle2D(primitive)
    manifold = build_manifold_from_rays(rays, lens_center, lens_radius, lens_ior)
    hologram, metrics = train_neural_hologram(
        manifold, oracle, num_epochs=400, target_psnr=48.0, verbose=True
    )
    return hologram, metrics


def visualize():
    lens_center = (0.0, 2.5)
    lens_radius = 1.5
    lens_ior = 1.5
    lights = [
        PointLight(position=(-1.5, 5.5), intensity=1.0, spread=math.pi/3),
        PointLight(position=(1.5, 5.2), intensity=1.0, spread=math.pi/3)
    ]

    # First trace with oracle to collect manifold hits
    initial = trace_scene(lights, n_rays_per_light=500, lens_center=lens_center, lens_radius=lens_radius)
    rays = initial['rays']
    hologram_model, hist = train_hologram_from_rays(rays, lens_center, lens_radius, lens_ior)

    # Trace for oracle and hologram comparison (smaller for speed)
    result_oracle = trace_scene(lights, n_rays_per_light=300, lens_center=lens_center, lens_radius=lens_radius,
                                lens_ior=lens_ior, use_hologram=False)
    result_holo = trace_scene(lights, n_rays_per_light=300, lens_center=lens_center, lens_radius=lens_radius,
                              lens_ior=lens_ior, use_hologram=True, hologram_model=hologram_model)

    fig = plt.figure(figsize=(13, 7))
    ax_scene = plt.subplot2grid((2, 3), (0, 0), colspan=2)
    ax_sensor = plt.subplot2grid((2, 3), (1, 0))
    ax_sensor_cmp = plt.subplot2grid((2, 3), (1, 1))
    ax_psnr = plt.subplot2grid((2, 3), (0, 2))

    ax_scene.set_title("Scene: Point Lights, Lens, Bottom Sensor")
    lens_patch = plt.Circle(lens_center, lens_radius, color='lightblue', alpha=0.4, ec='k')
    ax_scene.add_patch(lens_patch)
    ax_scene.plot([-3, 3], [0, 0], 'k-', lw=2, label='Sensor')
    for i, L in enumerate(lights):
        ax_scene.plot(L.position[0], L.position[1], 'yo', ms=8)
        ax_scene.text(L.position[0]+0.1, L.position[1]+0.1, f"Light {i+1}")

    # Draw rays (oracle) subsampled
    for origin, hit_point, final_point, reached in result_oracle['rays'][::5]:
        col = 'green' if reached else 'red'
        pts = [origin]
        if hit_point is not None:
            pts.append(hit_point)
        if final_point is not None:
            pts.append(final_point)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax_scene.plot(xs, ys, color=col, alpha=0.6)

    ax_scene.set_xlim(-3.5, 3.5)
    ax_scene.set_ylim(-0.5, 6.5)
    ax_scene.set_xlabel("X (µm)")
    ax_scene.set_ylabel("Y (µm)")

    # Sensor intensity (oracle)
    bins = result_oracle['sensor_bins']
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax_sensor.set_title("Sensor Intensity (Oracle)")
    ax_sensor.plot(centers, result_oracle['sensor_oracle'], 'g-')
    ax_sensor.set_xlabel("X (µm)")
    ax_sensor.set_ylabel("Irradiance (a.u.)")

    # Comparison overlay
    ax_sensor_cmp.set_title("Sensor: Oracle vs Hologram")
    ax_sensor_cmp.plot(centers, result_oracle['sensor_oracle'], 'g-', label='Oracle')
    ax_sensor_cmp.plot(centers, result_holo['sensor_hologram'], 'orange', label='Hologram', alpha=0.8)
    ax_sensor_cmp.set_xlabel("X (µm)")
    ax_sensor_cmp.set_ylabel("Irradiance (a.u.)")
    ax_sensor_cmp.legend()

    # PSNR history
    if 'test_psnr' in hist:
        ax_psnr.set_title("Hologram Training PSNR")
        ax_psnr.plot(hist['test_psnr'], 'b-', label='Test PSNR')
        ax_psnr.axhline(48.0, color='r', ls='--', label='Target 48dB')
        ax_psnr.set_xlabel("Epoch")
        ax_psnr.set_ylabel("PSNR (dB)")
        ax_psnr.legend()
    else:
        ax_psnr.text(0.1, 0.5, "PSNR history unavailable", transform=ax_psnr.transAxes)
        ax_psnr.axis('off')

    fig.suptitle("HegriVRU: Point Light Ray Tracing to Bottom Sensor")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize()
