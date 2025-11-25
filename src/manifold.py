import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Optional

# Hardware Selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Manifold-2D running on: {DEVICE}")

# --- SECTION 1: THE ONTOLOGY (Tensor Structures) ---

@dataclass
class WavePacket2D:
    """
    Physical unit of light in 2D.
    Represents a 'wedge' of light with position, direction, and spread.
    """
    origins: torch.Tensor      # [B, 2] (x, y)
    directions: torch.Tensor   # [B, 2] (Unit vector)
    spread: torch.Tensor       # [B, 1] Angular spread (The 'Wedge')
    wavelengths: torch.Tensor  # [B, 1] Normalized 0.0-1.0 (Red to Blue)

@dataclass
class RoutingTensor2D:
    """
    Deterministic optical routing output.
    """
    next_direction: torch.Tensor      # [B, 2]
    surface_normal: torch.Tensor      # [B, 2]
    geometric_depth: torch.Tensor     # [B, 1]
    hit_mask: torch.Tensor            # [B, 1] Bool
    delta_omega: torch.Tensor         # [B, 1] - Angular divergence (Snell Jacobian)
    delta_p: Optional[torch.Tensor] = None  # [B, 1] - Spatial Lipschitz (NEW)

@dataclass
class RayBundle:
    """
    Represents a wavefront of N rays.
    """
    origins: torch.Tensor    # [N, 2]
    directions: torch.Tensor # [N, 2] Normalized
    intensities: torch.Tensor # [N, 1]
    active_mask: torch.Tensor # [N, 1] Boolean mask (True = still flying)

    @staticmethod
    def create_linear_emitter(start: Tuple[float, float], 
                              end: Tuple[float, float], 
                              direction: Tuple[float, float], 
                              num_rays: int) -> 'RayBundle':
        # Generate rays along a line segment
        t = torch.linspace(0, 1, num_rays, device=DEVICE).unsqueeze(1)
        p0 = torch.tensor(start, device=DEVICE)
        p1 = torch.tensor(end, device=DEVICE)
        
        origins = p0 + (p1 - p0) * t
        dirs = torch.tensor(direction, device=DEVICE).unsqueeze(0).expand(num_rays, -1)
        dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
        
        return RayBundle(
            origins=origins,
            directions=dirs,
            intensities=torch.ones((num_rays, 1), device=DEVICE),
            active_mask=torch.ones((num_rays, 1), dtype=torch.bool, device=DEVICE)
        )

# --- SECTION 2: THE PRIMITIVE (Routing Manifold) ---

class Primitive2D(nn.Module):
    """Base class for Differentiable Primitives."""
    def __init__(self, ior: float):
        super().__init__()
        self.ior = torch.tensor(ior, device=DEVICE)

    def intersect(self, rays: RayBundle) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (t, normal, hit_mask)"""
        raise NotImplementedError

    def get_density(self, p: torch.Tensor) -> torch.Tensor:
        """Returns density (1.0 inside, 0.0 outside)"""
        raise NotImplementedError

class CircleManifold(Primitive2D):
    """
    1.3 Analytic Routing Manifold (Circle)
    Solved via Quadratic Formula in Batch.
    """
    def __init__(self, center: list, radius: float, ior: float):
        super().__init__(ior)
        self.center = nn.Parameter(torch.tensor(center, device=DEVICE))
        self.radius = nn.Parameter(torch.tensor(radius, device=DEVICE))

    def get_density(self, p: torch.Tensor) -> torch.Tensor:
        # p: [N, 2]
        dist = torch.norm(p - self.center, dim=1, keepdim=True)
        return (dist < self.radius).float()

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """
        Spatial Lipschitz constant δP = ||∂ℛ/∂x|| ≈ |∇n| + κL.
        
        For homogeneous circle:
            |∇n| = 0 (no gradient in refractive index)
            κ = 1/radius (curvature)
            L ~ radius (characteristic length)
        
        Returns δP ≈ κ = 1/radius (constant).
        
        Args:
            x: [N, 2] - Positions
            omega: [N, 2] - Directions (unused for homogeneous)
        
        Returns:
            [N] - Spatial routing variation rate
        """
        kappa = 1.0 / self.radius.item()
        return torch.full((x.shape[0],), kappa, device=x.device, dtype=x.dtype)

    def query_manifold(self, packet: WavePacket2D) -> RoutingTensor2D:
        """
        Ray-Circle Intersection + Snell's Law + Jacobian
        """
        # 1. Geometric Intersection (Quadratic)
        oc = packet.origins - self.center
        a = torch.sum(packet.directions**2, dim=1, keepdim=True)
        b = 2.0 * torch.sum(oc * packet.directions, dim=1, keepdim=True)
        c = torch.sum(oc**2, dim=1, keepdim=True) - self.radius**2
        
        discriminant = b**2 - 4*a*c
        hit_mask = (discriminant >= 0).squeeze()
        
        # Handle misses (inf depth)
        t = (-b - torch.sqrt(torch.abs(discriminant))) / (2*a)
        t[~hit_mask] = float('inf')
        
        hit_points = packet.origins + t * packet.directions
        
        # 2. Surface Physics
        normal = (hit_points - self.center) / self.radius # Outward normal
        # Snell's Law Entry (Air n1=1.0 -> Glass n2)
        n1 = 1.0
        n2 = self.ior
        
        cos_i = -torch.sum(packet.directions * normal, dim=1, keepdim=True)
        sin_i = torch.sqrt(1 - cos_i**2)
        sin_t = (n1 / n2) * sin_i
        
        # Check Total Internal Reflection (TIR)
        tir = (sin_t > 1.0)
        sin_t[tir] = 0.0 # Clamp for stability
        
        cos_t = torch.sqrt(1 - sin_t**2)
        
        # Refracted Vector (Vector form of Snell's)
        eta = n1 / n2
        refracted = eta * packet.directions + (eta * cos_i - cos_t) * normal
        refracted = refracted / torch.norm(refracted, dim=1, keepdim=True)
        
        # 3. The Jacobian (Divergence Calculation) - Snell's Law Theorem 1.1
        # δθ/δθ_i = n1 cos_i / n2 cos_t (not squared - this is the derivative)
        delta_omega = torch.abs((n1 * cos_i) / (n2 * cos_t))
        
        # 4. Spatial Lipschitz
        delta_p = self.delta_P(packet.origins, packet.directions).unsqueeze(1)
        
        # Filter invalid rays
        return RoutingTensor2D(
            next_direction=refracted,
            surface_normal=normal,
            geometric_depth=t,
            hit_mask=hit_mask & ~tir.squeeze(),
            delta_omega=delta_omega,
            delta_p=delta_p
        )

    def intersect(self, rays: RayBundle) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # L = O - C
        L = rays.origins - self.center
        
        # Quadratic Coeffs: at^2 + bt + c = 0
        # a = D.D = 1 (since D is normalized)
        a = 1.0 
        b = 2.0 * torch.sum(rays.directions * L, dim=1, keepdim=True)
        c = torch.sum(L * L, dim=1, keepdim=True) - self.radius**2
        
        discriminant = b**2 - 4*a*c
        
        # Mask for valid intersections (real roots)
        valid_mask = (discriminant >= 0) & rays.active_mask
        
        sqrt_d = torch.sqrt(torch.clamp(discriminant, min=0))
        
        # Two solutions
        t1 = (-b - sqrt_d) / (2*a)
        t2 = (-b + sqrt_d) / (2*a)
        
        # Logic to pick the correct t (smallest positive > epsilon)
        epsilon = 1e-4
        t = torch.full_like(t1, float('inf'))
        
        # Case 1: t1 is valid entry
        mask_t1 = (t1 > epsilon)
        t[mask_t1] = t1[mask_t1]
        
        # Case 2: t1 was behind, check t2
        mask_t2 = (t2 > epsilon) & (t2 < t)
        t[mask_t2] = t2[mask_t2]
        
        # Final hit mask
        hit_mask = valid_mask & (t < float('inf'))
        
        # Calculate Normal
        # N = (P - C) / R
        hit_points = rays.origins + rays.directions * t
        normals = (hit_points - self.center) / self.radius
        
        # Ensure normal points against ray (if entering) or with ray (if exiting)
        # But standard definition is Outward normal.
        # We'll fix orientation in the physics solver.
        
        return t, normals, hit_mask

class BoxCutter(Primitive2D):
    """
    Simple AABB for Boolean Logic.
    """
    def __init__(self, center: list, size: float):
        super().__init__(1.0) # IOR irrelevant for cutter (void)
        self.center = nn.Parameter(torch.tensor(center, device=DEVICE))
        self.size = nn.Parameter(torch.tensor(size, device=DEVICE))

    def get_density(self, p: torch.Tensor) -> torch.Tensor:
        # p: [N, 2]
        # Box SDF logic
        d = torch.abs(p - self.center)
        max_d, _ = torch.max(d, dim=1, keepdim=True)
        return (max_d < self.size).float()
    
    def intersect(self, rays: RayBundle):
        # Not implemented for ray tracing, only for Density Composition
        return torch.full((rays.origins.shape[0], 1), float('inf'), device=DEVICE), \
               torch.zeros_like(rays.directions), \
               torch.zeros_like(rays.active_mask)

# --- SECTION 3: THE PHYSICS (Impedance Solver) ---

def solve_refraction(rays: RayBundle, 
                     normals: torch.Tensor, 
                     n1: torch.Tensor, 
                     n2: torch.Tensor, 
                     hit_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized Snell's Law.
    Returns new_directions, origin_offsets
    """
    # Directions and Normals
    I = rays.directions
    N = normals
    
    # Determine Entering vs Exiting
    # cos_i = -dot(N, I)
    cos_i = -torch.sum(N * I, dim=1, keepdim=True)
    
    # If cos_i < 0, normal is pointing away (we are inside). Flip normal.
    entering = cos_i > 0
    N_eff = torch.where(entering, N, -N)
    cos_i_eff = torch.abs(cos_i)
    
    # Ratio of indices (eta)
    # If entering: n1/n2. If exiting: n2/n1 (assuming returning to air=1.0)
    # Simplified model: Assume surrounding is Air (1.0)
    eta = torch.where(entering, 1.0 / n2, n2 / 1.0)
    
    # Fresnel / Critical Angle Check
    # k = 1 - eta^2 * (1 - cos_i^2)
    k = 1.0 - eta**2 * (1.0 - cos_i_eff**2)
    
    # Total Internal Reflection (TIR) if k < 0
    tir_mask = (k < 0)
    
    # Refraction Vector
    # R = eta * I + (eta * cos_i - sqrt(k)) * N
    sqrt_k = torch.sqrt(torch.clamp(k, min=0))
    refract_dir = eta * I + (eta * cos_i_eff - sqrt_k) * N_eff
    
    # Normalize
    refract_dir = refract_dir / (torch.norm(refract_dir, dim=1, keepdim=True) + 1e-8)
    
    # Valid Refraction Mask
    valid_refract = hit_mask & (~tir_mask)
    
    # Output
    final_dir = torch.where(valid_refract, refract_dir, I) # If miss or TIR, keep going (TIR not impl here for brevity)
    
    return final_dir

# --- SECTION 4: THE ORACLE (Execution Loop) ---

def render_manifold_2d_pytorch():
    # 1. Setup Scene (Tensors)
    lens = CircleManifold([0.0, 0.0], 1.0, 1.5) # Glass
    cutter = BoxCutter([0.6, 0.0], 0.6) # Air
    
    # 2. Generate Wave Bundle (100 Rays)
    # Emitter at X=-2, firing right
    rays = RayBundle.create_linear_emitter(
        start=(-2.0, -0.9), 
        end=(-2.0, 0.9), 
        direction=(1.0, 0.0), 
        num_rays=50
    )
    
    # Trace History for Visualization
    path_history = [rays.origins.clone().cpu().numpy()]
    
    # 3. Physics Loop (Bounces)
    max_bounces = 4
    
    for bounce in range(max_bounces):
        # A. Intersection (Hardware Manifold Lookup)
        t_lens, n_lens, mask_lens = lens.intersect(rays)
        
        # B. Composition Operator (Logic)
        # Calculate hit points
        p_lens = rays.origins + rays.directions * t_lens
        
        # "Is this hit inside the Cutter?"
        density_cutter = cutter.get_density(p_lens)
        
        # Valid Hit = Hit Lens AND NOT inside Cutter
        valid_hit_mask = mask_lens & (density_cutter < 0.5)
        
        # C. Impedance Solver (Dynamics)
        # Update positions for valid hits
        # If no hit, move ray forward by arbitrary amount for viz
        step_dist = torch.where(valid_hit_mask, t_lens, torch.tensor(3.0, device=DEVICE))
        new_origins = rays.origins + rays.directions * step_dist
        
        # Calculate Refraction for valid hits
        new_dirs = solve_refraction(rays, n_lens, torch.tensor(1.0, device=DEVICE), lens.ior, valid_hit_mask)
        
        # Update Bundle
        rays.origins = new_origins
        rays.directions = new_dirs
        
        # Nudge forward to avoid self-intersection
        rays.origins = rays.origins + rays.directions * 1e-3
        
        # Invalidate rays that missed (so they stop refracting)
        # In a real engine, they would hit a 'skybox' or terminate.
        # Here we just let them fly straight.
        rays.active_mask = rays.active_mask & valid_hit_mask
        
        path_history.append(rays.origins.clone().cpu().numpy())

    # --- VISUALIZATION (Matplotlib) ---
    # Move data to CPU for plotting
    paths = np.array(path_history) # [Bounces+1, N, 2]
    
    fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
    ax.set_facecolor('#101010')
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')
    
    # Draw Geometry (SDF Contour)
    x = np.linspace(-2.5, 2.5, 400)
    y = np.linspace(-2.5, 2.5, 400)
    X, Y = np.meshgrid(x, y)
    P_grid = torch.tensor(np.stack([X, Y], axis=-1), dtype=torch.float32, device=DEVICE).reshape(-1, 2)
    
    with torch.no_grad():
        den_lens = lens.get_density(P_grid).reshape(400, 400).cpu().numpy()
        den_cut = cutter.get_density(P_grid).reshape(400, 400).cpu().numpy()
    
    final_mask = (den_lens > 0.5) & (den_cut < 0.5)
    
    ax.contourf(X, Y, final_mask, levels=[0.5, 1.5], colors=['#004444'], alpha=0.6)
    ax.contour(X, Y, final_mask, levels=[0.5], colors=['cyan'], linewidths=2)
    
    # Draw Cutter Outline (Dashed) for clarity
    ax.contour(X, Y, den_cut, levels=[0.5], colors=['red'], linewidths=1, linestyles='dashed', alpha=0.5)

    # Draw Rays
    # Iterate over rays (dim 1)
    for i in range(paths.shape[1]):
        # Extract single ray path
        ray_path = paths[:, i, :]
        ax.plot(ray_path[:, 0], ray_path[:, 1], color='white', alpha=0.4, linewidth=1.0)
        ax.scatter(ray_path[1:-1, 0], ray_path[1:-1, 1], color='yellow', s=5, alpha=0.8)

    plt.title("Manifold-2D: PyTorch Tensor Core Implementation")
    plt.text(-2.4, 2.3, "Device: " + str(DEVICE), color='white', fontsize=8)
    plt.text(-2.4, 2.1, "Primitive: Exact Analytic Circle", color='white', fontsize=8)
    plt.text(-2.4, 1.9, "Logic: Boolean Difference", color='white', fontsize=8)
    
    plt.tight_layout()
    plt.show()

# ==============================================================================
# THEOREM IMPLEMENTATIONS - 2D THEORETICAL FRAMEWORK
# ==============================================================================

def discover_manifold_2d(
    primitive,  # CircleManifold or similar with query_manifold method
    retinal_segment: Tuple[float, float],  # (x_min, x_max) at y=0
    focal_dir: torch.Tensor = None,  # [2] - Default [0, 1] (upward)
    epsilon: float = 0.01,
    theta_px: float = 1.0 / 1920.0
) -> dict:
    """
    Phase 1: Discover contribution manifold M^ε via reverse cone-tracing.
    
    Implements Theorem 2.1 in 2D:
    M^ε = {(x,ω) : ω ∈ C_ε from retinal sensor Σ}
    
    Args:
        primitive: Analytic circle or CSG composition with query_manifold()
        retinal_segment: Sensor endpoints (1D retina at y=0)
        focal_dir: Look direction (typically upward [0,1])
        epsilon: Base angular precision (radians)
        theta_px: Pixel angular size (1/resolution)
    
    Returns:
        {
            'positions': [N, 2] - Manifold points,
            'angles': [N, 1] - Incident angles,
            'delta_omega': [N, 1] - Angular divergence at each point,
            'sparsity': float - μ(M^ε) / μ(full_space)
        }
    
    Algorithm:
        1. Sample retinal points: x ∈ [x_min, x_max], N_retina ~ 1/θ_px
        2. For each retinal point, cast backward cone with spread ε²
        3. Intersect cone with primitive intersection
        4. Record hits as M^ε = {(x_hit, ω_hit)}
        5. Validate: sparsity should be O(ε) in 2D
    """
    if focal_dir is None:
        focal_dir = torch.tensor([0.0, 1.0], device=DEVICE)
    
    # Step 1: Retinal sampling
    N_retina = int((retinal_segment[1] - retinal_segment[0]) / theta_px)
    N_retina = max(50, min(N_retina, 500))  # Clamp for reasonable computation
    retinal_x = torch.linspace(retinal_segment[0], retinal_segment[1], N_retina, device=DEVICE)
    retinal_origins = torch.stack([retinal_x, torch.zeros_like(retinal_x)], dim=1)
    
    # Step 2: Backward cone directions (sample around focal_dir)
    # Angular samples per retinal point - based on epsilon^2 coverage
    N_angular = int(np.pi / epsilon)  # Reduced from 2π/ε² to π/ε for tighter cone
    N_angular = max(10, min(N_angular, 100))  # Clamp for performance
    
    # Create cone of directions around focal_dir
    base_angle = torch.atan2(focal_dir[1], focal_dir[0])
    cone_spread = epsilon * 2  # Sample ±2ε cone (reduced from 3ε)
    angular_offsets = torch.linspace(-cone_spread, cone_spread, N_angular, device=DEVICE)
    
    # Expand for all retinal points
    all_origins = retinal_origins.repeat_interleave(N_angular, dim=0)
    all_angles = (base_angle + angular_offsets.repeat(N_retina))
    all_directions = torch.stack([torch.cos(all_angles), torch.sin(all_angles)], dim=1)
    
    # Step 3: Intersect with primitive using WavePacket
    wl = torch.full((len(all_origins), 1), 0.5, device=DEVICE)  # Monochrome
    spread = torch.full((len(all_origins), 1), epsilon**2, device=DEVICE)
    
    packets = WavePacket2D(
        origins=all_origins,
        directions=all_directions,
        spread=spread,
        wavelengths=wl
    )
    
    routing = primitive.query_manifold(packets)
    
    # Step 4: Filter hits → M^ε
    valid_hits = routing.hit_mask
    
    # Extract hit positions (intersection points)
    hit_positions = all_origins[valid_hits] + all_directions[valid_hits] * routing.geometric_depth[valid_hits]
    hit_angles = all_angles[valid_hits].unsqueeze(1)
    hit_delta_omega = routing.delta_omega[valid_hits]
    
    # Step 5: Compute sparsity
    manifold_measure = valid_hits.sum().item()
    full_space_measure = len(all_origins)
    sparsity = manifold_measure / full_space_measure
    
    print(f"[Manifold Discovery] {manifold_measure} / {full_space_measure} = {sparsity:.4f} sparsity")
    print(f"  Expected: O(ε) ~ {epsilon:.4f} - {epsilon*10:.4f}")
    
    if sparsity > 0.5:
        print(f"  ⚠️  Warning: Manifold not sparse (>50% of space)")
    
    return {
        'positions': hit_positions,
        'angles': hit_angles,
        'delta_omega': hit_delta_omega,
        'sparsity': sparsity,
        'N_total': full_space_measure,
        'N_manifold': manifold_measure
    }


def adaptive_sample_manifold_2d(
    manifold: dict,  # From discover_manifold_2d()
    primitive,  # Oracle for ground-truth routing queries
    epsilon: float = 0.01
) -> dict:
    """
    Phase 2: Importance sampling via δΩ × δP (Theorem 3.1).
    
    Allocates samples proportional to angular × spatial complexity.
    
    Args:
        manifold: Discovered M^ε from Phase 1
        primitive: Oracle for ground-truth routing queries
        epsilon: Target error budget
    
    Returns:
        Training set T = {
            'x': [M, 2],
            'theta_in': [M, 1],
            'theta_out_gt': [M, 1],
            'delta_theta_gt': [M, 1],
            'importance': [M, 1]  # ρ_i for weighted loss
        }
        where M = O(ε^{-1} log(1/ε)) in 2D
    """
    positions = manifold['positions']
    angles = manifold['angles']
    
    # Reconstruct direction vectors from angles
    directions = torch.stack([torch.cos(angles.squeeze()), torch.sin(angles.squeeze())], dim=-1)
    
    # Query primitive for routing
    wl = torch.full((len(positions), 1), 0.5, device=positions.device)
    spread = torch.full((len(positions), 1), epsilon**2, device=positions.device)
    
    packets = WavePacket2D(
        origins=positions,
        directions=directions,
        spread=spread,
        wavelengths=wl
    )
    routing = primitive.query_manifold(packets)
    
    # Compute importance weights
    delta_omega = routing.delta_omega.squeeze()  # [N]
    delta_p = primitive.delta_P(positions, directions)  # [N]
    
    importance = delta_omega * delta_p  # Combined ρ_i = δΩ × δP
    importance = importance / (importance.sum() + 1e-8)  # Normalize to PDF
    
    # Stratified sampling - sample count from theory
    N_samples = int((2 * np.pi / epsilon) * np.log(1 / epsilon))  # 2D sample count
    N_samples = min(N_samples, len(positions))  # Can't sample more than we have
    
    print(f"[Importance Sampling] Sampling {N_samples} from {len(positions)} manifold points")
    print(f"  Theoretical target: O(ε⁻¹ log(1/ε)) = {int((2*np.pi/epsilon)*np.log(1/epsilon))}")
    
    sample_indices = torch.multinomial(importance, N_samples, replacement=True)
    
    # Extract ground-truth targets
    sampled_positions = positions[sample_indices]
    sampled_angles_in = angles[sample_indices]
    sampled_directions = directions[sample_indices]
    
    sampled_routing = primitive.query_manifold(
        WavePacket2D(
            origins=sampled_positions,
            directions=sampled_directions,
            spread=torch.full((N_samples, 1), epsilon**2, device=positions.device),
            wavelengths=torch.full((N_samples, 1), 0.5, device=positions.device)
        )
    )
    
    # Convert output direction to angle
    theta_out = torch.atan2(
        sampled_routing.next_direction[:, 1],
        sampled_routing.next_direction[:, 0]
    ).unsqueeze(1)
    
    return {
        'x': sampled_positions.detach(),
        'theta_in': sampled_angles_in.detach(),
        'theta_out_gt': theta_out.detach(),
        'delta_theta_gt': sampled_routing.delta_omega.detach(),
        'importance': importance[sample_indices].unsqueeze(1).detach()
    }


def dist_adapt_epsilon_2d(
    dists: torch.Tensor,
    sizes: torch.Tensor,
    eps_base: float = 0.01,
    theta_px: float = 1.0 / 1920.0
) -> torch.Tensor:
    """
    Distance-adaptive epsilon for 2D multi-primitive scenes.
    
    Formula: ε(d) = ε_base × (θ_px / θ_proj)
    where θ_proj = atan(size / d) (projected angular size in 2D)
    
    Args:
        dists: [N] - Distance to objects
        sizes: [N] - Object diameters
        eps_base: Base angular precision
        theta_px: Pixel angular size
    
    Returns:
        [N] - Per-object epsilon (clipped to ≥ eps_base)
    """
    theta_proj = torch.atan(sizes / (dists + 1e-8))
    epsilon = eps_base * (theta_px / (theta_proj + 1e-8))
    return torch.clamp(epsilon, min=eps_base)


if __name__ == "__main__":
    render_manifold_2d_pytorch()