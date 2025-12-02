"""Backward Cone Tracing (2D POC)

Discovers contribution manifold M^ε for a 2D refractive primitive (circle lens)
by tracing cones backward from a 1D sensor line (simplified pinhole model).

Clarified Specification (see THEORY.md §9 and TECHNICAL_SPEC.md §§11–13):
    - epsilon (ε) derived from pixel_pitch / focal_length (paraxial)
    - For each sensor pixel, sample angular directions around primary ω_o
    - Analytic intersection only (no marching)
    - Record (hit_position, incident_direction) if intersection leads to sensor
    - Importance weight w_i from ρ = |n-1| * sin^2(theta_i) / r^2
    - Store delta_theta and delta_omega from oracle

Outputs manifold dict keys:
    positions: [N,2]
    directions_in: [N,2]
    wavelengths: [N,1]
    delta_theta_oracle: [N,1]
    delta_omega_oracle: [N,1]
    importance: [N,1]
    pixel_ids: [N,1] (int index)
    tir_flag: [N,1] (bool)

Adapter function provided to convert to training format expected by
train_neural_hologram (positions, directions, wavelengths, importance).
"""

from typing import Dict, Tuple
import math
import torch

from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from manifold_engine.core.data_structures import WavePacket3D


def compute_epsilon(pixel_pitch: float, focal_length: float) -> float:
    """Exact small-angle mapping from sensor geometry."""
    return 2.0 * math.atan(pixel_pitch / (2.0 * focal_length))


def pixel_centers(num_pixels: int, sensor_width: float) -> torch.Tensor:
    """Return tensor [P,2] of pixel centers along x (y collapsed to 0)."""
    xs = torch.linspace(-sensor_width / 2.0, sensor_width / 2.0, num_pixels)
    return torch.stack([xs, torch.zeros_like(xs)], dim=-1)  # y=0 line


def sample_angular_directions(epsilon: float, num_samples: int, base_dir: torch.Tensor) -> torch.Tensor:
    """Sample 2D directions in angle window [-epsilon, epsilon] around base_dir.

    base_dir: [2] normalized direction (x,z collapsed into x,y here)
    """
    # Convert base_dir to angle
    theta0 = math.atan2(base_dir[1].item(), base_dir[0].item())
    angles = torch.linspace(-epsilon, epsilon, num_samples) + theta0
    dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    return torch.nn.functional.normalize(dirs, dim=-1)


def refractive_importance(n: float, incident_dir: torch.Tensor, normal: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Compute importance density ρ = |n-1| * sin^2(theta_i) / r^2 for hits.

    incident_dir: [H,2] INTO surface (omega_in)
    normal: [H,2] surface normal (unit)
    center: [2] primitive center
    """
    cos_i = (-incident_dir * normal).sum(dim=-1).clamp(-1.0, 1.0)  # incident angle cosine
    sin_i_sq = (1.0 - cos_i**2).clamp(min=0.0)
    # radial distance r ~ || hit_point - center || passed via normal relation
    # We approximate r from normal scaling: hit_point = center + normal * radius
    # radius cancels if constant; keep denominator radius^2 for completeness assume radius=||hit_point-center||
    # (We will pass actual hit positions to compute r precisely)
    # Placeholder r replaced externally; return partial without r
    return abs(n - 1.0) * sin_i_sq


def reverse_trace_circle(pixel_pos: torch.Tensor, dir_vec: torch.Tensor, circle: AnalyticCircle2D) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic intersection of backward ray from sensor pixel into circle.

    Returns (hit_mask [B,1], hit_points [B,2], surface_normal [B,2], geometric_depth [B,1])
    """
    # Treat direction as pointing from sensor towards lens (backward). For intersection we use param t>=0.
    origins = pixel_pos.unsqueeze(0).repeat(dir_vec.shape[0], 1)  # [B,2]
    dirs = dir_vec  # assumed normalized
    center = circle.center
    radius = circle.radius.item()
    oc = origins - center
    a = (dirs * dirs).sum(dim=-1)
    b = 2.0 * (oc * dirs).sum(dim=-1)
    c = (oc * oc).sum(dim=-1) - radius * radius
    disc = b * b - 4 * a * c
    hit_mask = disc >= 0
    # initialize tensors
    hit_points = torch.zeros_like(origins)
    normals = torch.zeros_like(origins)
    depth = torch.zeros(hit_mask.shape[0], 1, device=origins.device)
    if hit_mask.any():
        sqrt_disc = torch.sqrt(disc[hit_mask])
        a_hit = a[hit_mask]
        b_hit = b[hit_mask]
        t1 = (-b_hit - sqrt_disc) / (2 * a_hit)
        t2 = (-b_hit + sqrt_disc) / (2 * a_hit)
        t = torch.where((t1 > 1e-6) & (t1 < t2), t1, t2)
        # ensure positive
        t = torch.where(t > 1e-6, t, t2)
        valid = t > 1e-6
        local_dirs = dirs[hit_mask][valid]
        local_orig = origins[hit_mask][valid]
        t_valid = t[valid].unsqueeze(-1)
        hp = local_orig + local_dirs * t_valid
        nrm = torch.nn.functional.normalize(hp - center, dim=-1)
        # assign back
        idxs = hit_mask.nonzero().squeeze()[valid]
        hit_points[idxs] = hp
        normals[idxs] = nrm
        depth[idxs] = t_valid
        # Update hit_mask for those with valid positive t
        temp_mask = torch.zeros_like(hit_mask)
        temp_mask[idxs] = True
        hit_mask = temp_mask
    return hit_mask.unsqueeze(-1), hit_points, normals, depth


def discover_manifold_backward_circle(
    num_pixels: int = 128,
    sensor_width: float = 4.0,
    pixel_pitch: float = 4.0 / 128.0,
    focal_length: float = 1.0,
    epsilon: float = None,
    ior: float = 1.5,
    radius: float = 1.5,
    center=(0.0, 2.5),
    angular_samples_min: int = 16
) -> Dict[str, torch.Tensor]:
    """Backward manifold discovery for a single refractive circle lens.

    Returns manifold dictionary with specified keys.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if epsilon is None:
        epsilon = compute_epsilon(pixel_pitch, focal_length)
    # Build primitive and oracle
    circle = AnalyticCircle2D(center=list(center), radius=radius, ior=ior, device=device)
    oracle = AnalyticSnellOracle2D(circle, device=device)

    pixels = pixel_centers(num_pixels, sensor_width).to(device)
    cx = 0.0  # assume centered sensor

    all_positions = []
    all_dirs_in = []
    all_wavelengths = []
    all_delta_theta = []
    all_delta_omega = []
    all_importance = []
    all_pixel_ids = []
    all_tir = []

    wavelength = torch.tensor([[0.55]], device=device)

    # 2D adaptation for angular samples (avoid huge counts for small epsilon)
    n_ang = max(angular_samples_min, int(math.pi / max(epsilon, 1e-3)))

    for pid, pix in enumerate(pixels):
        # Primary direction towards lens center (collapse y)
        primary = torch.tensor([center[0] - pix[0], center[1] - 0.0], device=device)
        primary = torch.nn.functional.normalize(primary, dim=-1)
        dirs = sample_angular_directions(epsilon, n_ang, primary)
        # Reverse trace each direction
        hit_mask, hit_points, normals, depth = reverse_trace_circle(pix, dirs, circle)
        if hit_mask.any():
            # Build oracle query for contributing intersections
            contributing = hit_mask.squeeze()
            positions = hit_points[contributing]
            incident_dirs = dirs[contributing]  # direction towards lens
            wavelengths_batch = wavelength.repeat(positions.shape[0], 1)
            
            # Convert to 3D for WavePacket3D
            N_hits = positions.shape[0]
            zeros = torch.zeros(N_hits, 1, device=device)
            positions_3d = torch.cat([positions, zeros], dim=1)
            incident_dirs_3d = torch.cat([incident_dirs, zeros], dim=1)
            
            wp = WavePacket3D(
                origins=positions_3d,
                directions=incident_dirs_3d,
                spread_omega=torch.zeros(N_hits, 1, device=device),
                wavelengths=wavelengths_batch,
                optical_depth=torch.zeros(N_hits, 1, device=device),
                phase=torch.zeros(N_hits, 1, device=device),
                amplitude=torch.ones(N_hits, 1, device=device),
                coherence_mask=torch.ones(N_hits, 1, device=device),
                lumen_accum=torch.ones(N_hits, 1, device=device),
                lumen_threshold=0.01,
                device=device
            )
            
            response = oracle.query_routing(wp)
            
            # Importance weights
            r = torch.norm(positions - circle.center.unsqueeze(0), dim=-1)
            rho_partial = refractive_importance(circle.ior.item(), incident_dirs, normals[contributing], circle.center)
            importance = (rho_partial / (r * r + 1e-8)).unsqueeze(-1)
            # Normalize later globally
            all_positions.append(positions)
            all_dirs_in.append(incident_dirs)
            all_wavelengths.append(wavelengths_batch)
            # RoutingTensor3D doesn't have delta_theta, use delta_omega or zeros
            all_delta_theta.append(torch.zeros_like(response.delta_omega))
            all_delta_omega.append(response.delta_omega)
            all_importance.append(importance)
            all_pixel_ids.append(torch.full((positions.shape[0], 1), pid, device=device, dtype=torch.int64))
            all_tir.append(torch.zeros((positions.shape[0], 1), device=device, dtype=torch.bool))  # TIR not handled yet in 2D circle

    if len(all_positions) == 0:
        raise RuntimeError("No manifold samples collected; adjust epsilon or geometry.")

    # Concatenate
    positions_cat = torch.cat(all_positions, dim=0)
    dirs_cat = torch.cat(all_dirs_in, dim=0)
    wls_cat = torch.cat(all_wavelengths, dim=0)
    dtheta_cat = torch.cat(all_delta_theta, dim=0)
    domega_cat = torch.cat(all_delta_omega, dim=0)
    importance_cat = torch.cat(all_importance, dim=0)
    pixel_ids_cat = torch.cat(all_pixel_ids, dim=0)
    tir_cat = torch.cat(all_tir, dim=0)

    # Normalize importance weights
    total_importance = importance_cat.sum() + 1e-12
    importance_norm = importance_cat / total_importance

    manifold = {
        'positions': positions_cat,
        'directions_in': dirs_cat,
        'wavelengths': wls_cat,
        'delta_theta_oracle': dtheta_cat,
        'delta_omega_oracle': domega_cat,
        'importance': importance_norm,
        'pixel_ids': pixel_ids_cat,
        'tir_flag': tir_cat,
        'epsilon': torch.tensor([epsilon], device=device),
        'angular_samples_per_pixel': torch.tensor([n_ang], device=device)
    }
    return manifold


def manifold_to_training(manifold: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Adapter to current training code expected keys.

    Maps:
        positions -> positions
        directions_in -> directions
        wavelengths -> wavelengths
        importance -> importance
    """
    return {
        'positions': manifold['positions'],
        'directions': manifold['directions_in'],
        'wavelengths': manifold['wavelengths'],
        'importance': manifold['importance']
    }


def estimate_completeness(manifold: Dict[str, torch.Tensor], sensor_width: float, epsilon: float) -> Dict[str, float]:
    """Rough completeness proxy vs theoretical scaling O(epsilon^-2).

    Returns dictionary with empirical size and theoretical proxy value.
    """
    size = manifold['positions'].shape[0]
    # 2D proxy: C / epsilon (since dimensional reduction differs); we use epsilon^-1 heuristic for line sensor
    theory = 1.0 / max(epsilon, 1e-6)
    rel = size / theory
    return {
        'samples': int(size),
        'theory_proxy': theory,
        'ratio': rel,
        'epsilon': epsilon
    }


if __name__ == "__main__":
    m = discover_manifold_backward_circle(num_pixels=64)
    stats = estimate_completeness(m, sensor_width=4.0, epsilon=m['epsilon'].item())
    print("Backward Manifold Discovery (2D Circle)")
    print(f"ε = {stats['epsilon']:.4f}")
    print(f"Samples collected: {stats['samples']}")
    print(f"Theory proxy (1/ε): {stats['theory_proxy']:.2f}")
    print(f"Empirical ratio samples/(1/ε): {stats['ratio']:.2f}")