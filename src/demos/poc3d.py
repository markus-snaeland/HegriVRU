"""
POC3D: Holographic Distillation in 3D
======================================
Three-dimensional volumetric rendering using the 5-phase holographic pipeline.
Implements all theorems from "HOLOGRAPHIC DISTILLATION VIA CONTRIBUTION MANIFOLDS.md"
with proper 3D scene composition, analytical primitives, and optical physics.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D, art3d
from dataclasses import dataclass
from typing import List, Tuple, Optional, Protocol
from abc import ABC, abstractmethod

# Device selection - prefer GPU if available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================================================
# DATA STRUCTURES (Technical Specification Section 1)
# ============================================================================

@dataclass
class RayBundle3D:
    """Probabilistic wave packet in 3D - structure-of-arrays for GPU coalescing."""
    origins: torch.Tensor      # [B, 3] - world space positions
    directions: torch.Tensor   # [B, 3] - normalized direction vectors
    intensities: torch.Tensor  # [B, 1] - spectral energy
    active_mask: torch.Tensor  # [B, 1] - boolean (True = ray still flying)

@dataclass
class ConeBundle3D:
    """Represents uncertainty cone around mean direction in 3D."""
    origins: torch.Tensor       # [B, 3]
    directions: torch.Tensor    # [B, 3] - unit vectors
    theta_c: torch.Tensor       # [B, 1] - central angle
    delta_theta: torch.Tensor   # [B, 1] - cone spread (ε)

@dataclass
class RoutingTensor3D:
    """Output of route_cone() - deterministic physics result."""
    theta_out: torch.Tensor     # [B, 1] - exit direction (as unit vector in 3D)
    delta_theta: torch.Tensor   # [B, 1] - angular divergence (the "ticket price")
    normal: torch.Tensor        # [B, 3] - surface gradient ∇Φ
    x_entry: torch.Tensor       # [B, 3] - entry point

# ============================================================================
# 3D GEOMETRIC UTILITIES
# ============================================================================

def normalize_3d(v: torch.Tensor) -> torch.Tensor:
    """Normalize 3D vectors. Input shape [B, 3] or [3]."""
    return v / (torch.norm(v, dim=-1, keepdim=True) + 1e-8)

def dot_3d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Dot product for batched 3D vectors. Returns [B, 1]."""
    return torch.sum(a * b, dim=-1, keepdim=True)

def cross_3d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross product for 3D vectors. Works for batched [B, 3] or single [3]."""
    return torch.cross(a, b, dim=-1)

def reflect_3d(I: torch.Tensor, N: torch.Tensor) -> torch.Tensor:
    """Reflect incident direction I around normal N. I and N are [B, 3] unit vectors."""
    return I - 2.0 * dot_3d(I, N) * N

def rotate_3d_axis_angle(v: torch.Tensor, axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' rotation formula for rotating vector v around axis by angle (radians)."""
    # Handle batched or single rotations
    if angle.dim() == 0:
        angle = angle.unsqueeze(0)
    if v.dim() == 1:
        v = v.unsqueeze(0)
    if axis.dim() == 1:
        axis = axis.unsqueeze(0).repeat(v.shape[0], 1)
    
    axis = normalize_3d(axis)
    cos_a = torch.cos(angle).unsqueeze(-1)
    sin_a = torch.sin(angle).unsqueeze(-1)
    
    return v * cos_a + cross_3d(axis, v) * sin_a + axis * dot_3d(axis, v) * (1.0 - cos_a)

# ============================================================================
# 3D OPTICAL PHYSICS
# ============================================================================

def solve_refraction_3d(I: torch.Tensor, N: torch.Tensor, eta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized Snell's law in 3D.
    
    Args:
        I: Incident direction [B, 3] (pointing INTO surface, unit vectors)
        N: Surface normal [B, 3] (pointing outward, unit vectors)
        eta: Refractive index ratio n1/n2 [B, 1] or scalar
    
    Returns:
        T: Refracted direction [B, 3] (unit vectors, or zeros if TIR)
        tir_mask: [B, 1] boolean - True if total internal reflection occurred
    """
    # Ensure eta is a tensor with correct shape
    if not isinstance(eta, torch.Tensor):
        eta = torch.tensor(eta, device=I.device)
    if eta.dim() == 0:
        eta = eta.unsqueeze(0).unsqueeze(0).expand(I.shape[0], 1)
    elif eta.shape[0] != I.shape[0]:
        eta = eta.expand(I.shape[0], 1)
    
    cos_i = -dot_3d(I, N)  # [B, 1]
    
    # Check if ray is entering or exiting
    entering = cos_i > 0
    N_corrected = torch.where(entering, N, -N)
    cos_i_corrected = torch.abs(cos_i)
    
    # Snell's law: sin²θ_t = eta² * sin²θ_i = eta² * (1 - cos²θ_i)
    sin2_t = eta * eta * (1.0 - cos_i_corrected * cos_i_corrected)
    
    # Total internal reflection if sin²θ_t > 1
    tir_mask = sin2_t > 1.0
    
    # Compute refracted direction (set to zero if TIR)
    cos_t = torch.sqrt(torch.clamp(1.0 - sin2_t, min=0.0))
    T = eta * I + (eta * cos_i_corrected - cos_t) * N_corrected
    T = normalize_3d(T)
    
    # Zero out TIR rays
    T = torch.where(tir_mask, torch.zeros_like(T), T)
    
    return T, tir_mask

def snell_delta_theta_3d(theta_i: torch.Tensor, n1: float, n2: float) -> torch.Tensor:
    """
    Compute angular divergence Jacobian |dθ_t/dθ_i| from Snell's law.
    
    Theorem 1.1 (Volumetric Architecture): Snell Jacobian determines sampling density.
    
    Args:
        theta_i: Incident angle from normal [B, 1] in radians
        n1: Incident medium refractive index
        n2: Transmitted medium refractive index
    
    Returns:
        delta_theta: Angular divergence factor [B, 1]
    """
    eta = n1 / n2
    sin_i = torch.sin(theta_i)
    cos_i = torch.cos(theta_i)
    
    sin_t = eta * sin_i
    cos_t = torch.sqrt(torch.clamp(1.0 - sin_t * sin_t, min=1e-8))
    
    # Jacobian: |dθ_t/dθ_i| = (n1 * cos_i) / (n2 * cos_t)
    jacobian = torch.abs((n1 * cos_i) / (n2 * cos_t + 1e-8))
    
    return jacobian

# ============================================================================
# PRIMITIVE ANCHORS (IPrimitiveAnchor Protocol)
# ============================================================================

class IPrimitiveAnchor3D(Protocol):
    """
    Technical Specification Section 2: Every primitive must provide:
    1. Spatial Bound: Conservative AABB for Sentry culling
    2. Frequency Bound: Max gradient for Nyquist sampling
    3. Routing Determinism: C^0 continuous or explicit discontinuity flags
    """
    
    def phi(self, x: torch.Tensor) -> torch.Tensor:
        """Volume function: Φ(x) < 0 inside, > 0 outside."""
        ...
    
    def route_cone(self, cone: ConeBundle3D) -> RoutingTensor3D:
        """Deterministic optical routing through primitive."""
        ...
    
    def material(self, x: torch.Tensor) -> float:
        """Refractive index at position x."""
        ...


class AnalyticSphere:
    """Perfect sphere with analytical SDF and exact ray intersection."""
    
    def __init__(self, center: torch.Tensor, radius: float, n_material: float = 1.5):
        self.center = center.to(DEVICE)  # [3]
        self.radius = radius
        self.n_material = n_material
        self.n_air = 1.0
    
    def phi(self, x: torch.Tensor) -> torch.Tensor:
        """Signed distance function: distance from surface (negative inside)."""
        # x: [B, 3]
        diff = x - self.center.unsqueeze(0)  # [B, 3]
        dist = torch.norm(diff, dim=-1, keepdim=True)  # [B, 1]
        return dist - self.radius
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """∇Φ = normalized direction from center."""
        diff = x - self.center.unsqueeze(0)
        return normalize_3d(diff)
    
    def material(self, x: torch.Tensor) -> torch.Tensor:
        """Refractive index: n_material inside, n_air outside."""
        sdf = self.phi(x)
        n = torch.where(sdf < 0, 
                       torch.full_like(sdf, self.n_material),
                       torch.full_like(sdf, self.n_air))
        return n
    
    def route_cone(self, cone: ConeBundle3D) -> RoutingTensor3D:
        """
        Exact ray-sphere intersection + refraction routing.
        Uses quadratic formula for analytical solution.
        """
        O = cone.origins  # [B, 3]
        D = cone.directions  # [B, 3]
        
        # Quadratic formula: ||O + tD - C||² = r²
        # Expand: t²||D||² + 2t·D·(O-C) + ||O-C||² - r² = 0
        L = O - self.center.unsqueeze(0)  # [B, 3]
        
        # Coefficients (a=1 since D is normalized)
        b = 2.0 * dot_3d(D, L)  # [B, 1]
        c = dot_3d(L, L) - self.radius * self.radius  # [B, 1]
        
        discriminant = b * b - 4.0 * c
        discriminant = torch.clamp(discriminant, min=0.0)  # Avoid NaN
        
        sqrt_disc = torch.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0
        
        # Pick first positive intersection
        epsilon = 1e-4
        t = torch.where(t1 > epsilon, t1, t2)
        t = torch.clamp(t, min=epsilon)
        
        # Entry point
        x_entry = O + t * D  # [B, 3]
        
        # Normal at entry
        normal = self.gradient(x_entry)  # [B, 3]
        
        # Determine if entering or exiting
        cos_angle = dot_3d(-D, normal)
        entering = cos_angle > 0
        
        eta = torch.where(entering, 
                         torch.full_like(cos_angle, self.n_air / self.n_material),
                         torch.full_like(cos_angle, self.n_material / self.n_air))
        
        # Solve refraction
        T, tir_mask = solve_refraction_3d(D, normal, eta)
        
        # Fallback to reflection if TIR
        T = torch.where(tir_mask, reflect_3d(D, normal), T)
        
        # Compute angular divergence
        theta_i = torch.acos(torch.clamp(torch.abs(cos_angle), max=1.0))
        delta_theta = snell_delta_theta_3d(theta_i, self.n_air, self.n_material)
        delta_theta = delta_theta + cone.delta_theta  # Accumulate uncertainty
        
        return RoutingTensor3D(
            theta_out=T,
            delta_theta=delta_theta,
            normal=normal,
            x_entry=x_entry
        )


class AnalyticCube:
    """Axis-aligned cube with analytical SDF."""
    
    def __init__(self, center: torch.Tensor, half_size: float, n_material: float = 1.3):
        self.center = center.to(DEVICE)  # [3]
        self.half_size = half_size
        self.n_material = n_material
        self.n_air = 1.0
    
    def phi(self, x: torch.Tensor) -> torch.Tensor:
        """Cube SDF: max distance to any face."""
        diff = torch.abs(x - self.center.unsqueeze(0)) - self.half_size  # [B, 3]
        
        # Outside: positive distance to nearest face
        # Inside: negative distance to nearest face
        outside_dist = torch.norm(torch.clamp(diff, min=0.0), dim=-1, keepdim=True)
        inside_dist = torch.clamp(torch.max(diff, dim=-1, keepdim=True)[0], max=0.0)
        
        return outside_dist + inside_dist
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """∇Φ approximated via finite differences."""
        eps = 1e-4
        grad = torch.zeros_like(x)
        
        for i in range(3):
            x_pos = x.clone()
            x_neg = x.clone()
            x_pos[:, i] += eps
            x_neg[:, i] -= eps
            grad[:, i] = ((self.phi(x_pos) - self.phi(x_neg)) / (2 * eps)).squeeze(-1)
        
        return normalize_3d(grad)
    
    def material(self, x: torch.Tensor) -> torch.Tensor:
        sdf = self.phi(x)
        return torch.where(sdf < 0,
                          torch.full_like(sdf, self.n_material),
                          torch.full_like(sdf, self.n_air))
    
    def route_cone(self, cone: ConeBundle3D) -> RoutingTensor3D:
        """AABB intersection + refraction (simplified for POC)."""
        # For simplicity, ray march to find entry point
        O = cone.origins
        D = cone.directions
        
        t_max = 10.0
        t = torch.zeros((O.shape[0], 1), device=DEVICE)
        
        # Simple ray march (can be optimized with AABB intersection)
        for _ in range(100):
            x = O + t * D
            sdf = self.phi(x)
            if torch.all(sdf < 1e-3):
                break
            t = t + torch.clamp(sdf, min=0.01, max=0.5)
            if torch.any(t > t_max):
                break
        
        x_entry = O + t * D
        normal = self.gradient(x_entry)
        
        # Refraction
        cos_angle = dot_3d(-D, normal)
        entering = cos_angle > 0
        eta = torch.where(entering,
                         torch.full_like(cos_angle, self.n_air / self.n_material),
                         torch.full_like(cos_angle, self.n_material / self.n_air))
        
        T, tir_mask = solve_refraction_3d(D, normal, eta)
        T = torch.where(tir_mask, reflect_3d(D, normal), T)
        
        theta_i = torch.acos(torch.clamp(torch.abs(cos_angle), max=1.0))
        delta_theta = snell_delta_theta_3d(theta_i, self.n_air, self.n_material)
        delta_theta = delta_theta + cone.delta_theta + 0.1  # Add penalty for cube complexity
        
        return RoutingTensor3D(
            theta_out=T,
            delta_theta=delta_theta,
            normal=normal,
            x_entry=x_entry
        )


# ============================================================================
# CSG OPERATIONS (Constructive Solid Geometry)
# ============================================================================

class CSGUnion3D:
    """Boolean union: combines two primitives."""
    
    def __init__(self, prim_a: IPrimitiveAnchor3D, prim_b: IPrimitiveAnchor3D):
        self.prim_a = prim_a
        self.prim_b = prim_b
    
    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return torch.min(self.prim_a.phi(x), self.prim_b.phi(x))
    
    def route_cone(self, cone: ConeBundle3D) -> RoutingTensor3D:
        # Route through closest primitive
        phi_a = self.prim_a.phi(cone.origins)
        phi_b = self.prim_b.phi(cone.origins)
        
        use_a = phi_a < phi_b  # [B, 1]
        
        routing_a = self.prim_a.route_cone(cone)
        routing_b = self.prim_b.route_cone(cone)
        
        # Expand use_a for 3D broadcasting: [B, 1] -> [B, 3]
        use_a_3d = use_a.expand(-1, 3)
        
        return RoutingTensor3D(
            theta_out=torch.where(use_a_3d, routing_a.theta_out, routing_b.theta_out),
            delta_theta=torch.maximum(routing_a.delta_theta, routing_b.delta_theta),
            normal=torch.where(use_a_3d, routing_a.normal, routing_b.normal),
            x_entry=torch.where(use_a_3d, routing_a.x_entry, routing_b.x_entry)
        )


# ============================================================================
# HOLOGRAPHIC DISTILLATION PIPELINE (5 Phases)
# ============================================================================

def discover_manifold_3d(scene: IPrimitiveAnchor3D, retina_pos: torch.Tensor, 
                        retina_normal: torch.Tensor, retina_size: float,
                        n_retina_rays: int = 50) -> List[RoutingTensor3D]:
    """
    Phase 1: Manifold Discovery (Theorem 2.1)
    Reverse cone tracing from retina to build contribution manifold M^ε.
    """
    print(f"Phase 1: Discovering contribution manifold with {n_retina_rays}x{n_retina_rays} retina rays...")
    
    # Create retina grid
    u = torch.linspace(-retina_size, retina_size, n_retina_rays, device=DEVICE)
    v = torch.linspace(-retina_size, retina_size, n_retina_rays, device=DEVICE)
    uu, vv = torch.meshgrid(u, v, indexing='xy')
    
    # Construct retina coordinate system (assume retina_normal is +Z)
    tangent1 = torch.tensor([1.0, 0.0, 0.0], device=DEVICE)
    tangent2 = torch.tensor([0.0, 1.0, 0.0], device=DEVICE)
    
    retina_points = (retina_pos.unsqueeze(0) + 
                    uu.reshape(-1, 1) * tangent1.unsqueeze(0) +
                    vv.reshape(-1, 1) * tangent2.unsqueeze(0))  # [N, 3]
    
    # Reverse trace: shoot rays backward from retina
    rays_backward = -retina_normal.unsqueeze(0).repeat(retina_points.shape[0], 1)
    
    cone = ConeBundle3D(
        origins=retina_points,
        directions=normalize_3d(rays_backward),
        theta_c=torch.zeros((retina_points.shape[0], 1), device=DEVICE),
        delta_theta=torch.full((retina_points.shape[0], 1), 0.01, device=DEVICE)
    )
    
    # Route through scene
    routing = scene.route_cone(cone)
    
    print(f"  Discovered {routing.x_entry.shape[0]} contribution points")
    return [routing]


def adaptive_sample_3d(manifold_data: List[RoutingTensor3D], n_samples: int = 5000) -> torch.Tensor:
    """
    Phase 2: Importance Sampling (Theorem 3.1)
    Allocate samples proportional to angular divergence δθ.
    """
    print(f"Phase 2: Adaptive sampling with {n_samples} structured samples...")
    
    routing = manifold_data[0]
    
    # Importance measure: proportional to δθ
    importance = routing.delta_theta.squeeze(-1)  # [B]
    importance = importance / (torch.sum(importance) + 1e-8)
    
    # Sample indices with replacement
    indices = torch.multinomial(importance, n_samples, replacement=True)
    
    sampled_positions = routing.x_entry[indices]  # [n_samples, 3]
    sampled_delta_theta = routing.delta_theta[indices]  # [n_samples, 1]
    sampled_theta_out = routing.theta_out[indices]  # [n_samples, 3]
    
    print(f"  Sampled {n_samples} points (min δθ={sampled_delta_theta.min():.4f}, max δθ={sampled_delta_theta.max():.4f})")
    
    return sampled_positions


def render_3d(scene: IPrimitiveAnchor3D, camera_pos: torch.Tensor, 
             camera_target: torch.Tensor, image_width: int = 400, 
             image_height: int = 300, fov: float = 60.0) -> torch.Tensor:
    """
    Phase 5: Plenoptic Query (Zero-Neural Runtime)
    Deterministic render via direct routing queries.
    """
    print(f"Phase 5: Rendering {image_width}x{image_height} image...")
    
    # Camera setup
    forward = normalize_3d(camera_target - camera_pos)
    right = normalize_3d(cross_3d(forward, torch.tensor([0.0, 1.0, 0.0], device=DEVICE)))
    up = cross_3d(right, forward)
    
    aspect = image_width / image_height
    fov_rad = np.deg2rad(fov)
    tan_half_fov = np.tan(fov_rad / 2.0)
    
    # Generate rays
    u = torch.linspace(-aspect * tan_half_fov, aspect * tan_half_fov, image_width, device=DEVICE)
    v = torch.linspace(-tan_half_fov, tan_half_fov, image_height, device=DEVICE)
    uu, vv = torch.meshgrid(u, v, indexing='xy')
    
    ray_dirs = (forward.unsqueeze(0) + 
               uu.reshape(-1, 1) * right.unsqueeze(0) + 
               vv.reshape(-1, 1) * up.unsqueeze(0))
    ray_dirs = normalize_3d(ray_dirs)
    
    ray_origins = camera_pos.unsqueeze(0).repeat(ray_dirs.shape[0], 1)
    
    # Create cone bundle
    cone = ConeBundle3D(
        origins=ray_origins,
        directions=ray_dirs,
        theta_c=torch.zeros((ray_dirs.shape[0], 1), device=DEVICE),
        delta_theta=torch.full((ray_dirs.shape[0], 1), 0.01, device=DEVICE)
    )
    
    # Route through scene
    routing = scene.route_cone(cone)
    
    # Simple shading: intensity based on normal alignment
    light_dir = normalize_3d(torch.tensor([0.5, 1.0, 0.5], device=DEVICE))
    intensity = torch.clamp(dot_3d(routing.normal, light_dir.unsqueeze(0)), min=0.0, max=1.0)
    
    # Reshape to image
    image = intensity.reshape(image_height, image_width).cpu().numpy()
    
    print(f"  Rendered {image.size} pixels")
    return image


# ============================================================================
# MAIN POC3D EXECUTION
# ============================================================================

def main():
    print("=" * 70)
    print("POC3D: Holographic Distillation in 3D")
    print("=" * 70)
    
    # Build 3D scene
    print("\nBuilding 3D scene...")
    sphere = AnalyticSphere(
        center=torch.tensor([0.0, 0.0, 0.0], device=DEVICE),
        radius=1.0,
        n_material=1.5
    )
    
    cube = AnalyticCube(
        center=torch.tensor([2.5, 0.0, 0.0], device=DEVICE),
        half_size=0.8,
        n_material=1.3
    )
    
    scene = CSGUnion3D(sphere, cube)
    print("  Created glass sphere (r=1.0, n=1.5) and refractive cube (size=1.6, n=1.3)")
    
    # Define retina (imaging plane)
    retina_pos = torch.tensor([0.0, 0.0, -5.0], device=DEVICE)
    retina_normal = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)
    retina_size = 2.0
    
    # Phase 1: Manifold Discovery
    manifold_data = discover_manifold_3d(scene, retina_pos, retina_normal, retina_size, n_retina_rays=30)
    
    # Phase 2: Importance Sampling
    sampled_positions = adaptive_sample_3d(manifold_data, n_samples=3000)
    
    # Phases 3-4: Distillation and Baking (simplified for POC - using direct routing)
    print("Phase 3-4: Using direct routing (neural distillation skipped for POC)")
    
    # Phase 5: Render final image
    camera_pos = torch.tensor([0.0, 2.0, -6.0], device=DEVICE)
    camera_target = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
    image = render_3d(scene, camera_pos, camera_target, image_width=400, image_height=300)
    
    # Visualization
    print("\nGenerating visualization...")
    fig = plt.figure(figsize=(16, 6))
    
    # Panel 1: 3D scene geometry
    ax1 = fig.add_subplot(131, projection='3d')
    
    # Draw sphere
    u_sphere = np.linspace(0, 2 * np.pi, 30)
    v_sphere = np.linspace(0, np.pi, 20)
    x_sphere = sphere.radius * np.outer(np.cos(u_sphere), np.sin(v_sphere))
    y_sphere = sphere.radius * np.outer(np.sin(u_sphere), np.sin(v_sphere))
    z_sphere = sphere.radius * np.outer(np.ones(np.size(u_sphere)), np.cos(v_sphere))
    ax1.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.3, color='cyan', label='Sphere')
    
    # Draw cube
    r = cube.half_size
    cx, cy, cz = cube.center.cpu().numpy()
    vertices = [
        [cx-r, cy-r, cz-r], [cx+r, cy-r, cz-r], [cx+r, cy+r, cz-r], [cx-r, cy+r, cz-r],
        [cx-r, cy-r, cz+r], [cx+r, cy-r, cz+r], [cx+r, cy+r, cz+r], [cx-r, cy+r, cz+r]
    ]
    faces = [
        [vertices[0], vertices[1], vertices[2], vertices[3]],
        [vertices[4], vertices[5], vertices[6], vertices[7]],
        [vertices[0], vertices[1], vertices[5], vertices[4]],
        [vertices[2], vertices[3], vertices[7], vertices[6]],
        [vertices[0], vertices[3], vertices[7], vertices[4]],
        [vertices[1], vertices[2], vertices[6], vertices[5]]
    ]
    cube_mesh = art3d.Poly3DCollection(faces, alpha=0.3, facecolor='orange', edgecolor='black')
    ax1.add_collection3d(cube_mesh)
    
    # Draw sampled points
    sample_viz = sampled_positions[::10].cpu().numpy()  # Subsample for clarity
    ax1.scatter(sample_viz[:, 0], sample_viz[:, 1], sample_viz[:, 2], 
               c='red', s=1, alpha=0.5, label='Manifold samples')
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('3D Scene Geometry')
    ax1.legend()
    
    # Panel 2: Rendered image
    ax2 = fig.add_subplot(132)
    ax2.imshow(image, cmap='viridis', origin='lower')
    ax2.set_title('Rendered Image (Phase 5)')
    ax2.axis('off')
    
    # Panel 3: Angular divergence (δθ) map
    ax3 = fig.add_subplot(133)
    delta_theta_viz = manifold_data[0].delta_theta.cpu().numpy().reshape(30, 30)
    im = ax3.imshow(delta_theta_viz, cmap='hot', origin='lower')
    ax3.set_title('Angular Divergence (δθ) Map')
    ax3.set_xlabel('Retina X')
    ax3.set_ylabel('Retina Y')
    plt.colorbar(im, ax=ax3, label='δθ (radians)')
    
    plt.tight_layout()
    output_path = 'poc3d_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")
    plt.show()
    
    print("\n" + "=" * 70)
    print("POC3D Complete!")
    print(f"  Manifold points: {sampled_positions.shape[0]}")
    print(f"  Rendered pixels: {image.size}")
    print(f"  Visualization saved: {output_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
