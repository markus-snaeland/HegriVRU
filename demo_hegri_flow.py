"""
HegriVRU "Double-Wave" Architecture Demonstration
=================================================

This script demonstrates the Causal Holographic Flow:
1. Forward Pass (The Cause): Light Source -> Wave Propagation -> Object Cache (Manifold).
2. Backward Pass (The Effect): Eye -> Probe Ray -> Object Hologram -> Query Cache -> Image.

It proves that:
- Shadows are not calculated by the eye; they are the absence of cached light.
- The object "remembers" the light (Causality).
- The rendering is a query of this local state.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import time
from mpl_toolkits.mplot3d import Axes3D

# Use a simple CPU device for this logic demo
device = torch.device('cpu')

class HolographicManifold:
    """
    Represents the 'Neural Hologram' and 'Light Cache' of an object.
    """
    def __init__(self, name):
        self.name = name
        # The Cache (Local Light Manifold)
        self.cached_points = []      # Where light hit [x,y,z]
        self.cached_directions = []  # Incoming direction [dx,dy,dz]
        self.cached_colors = []      # Color energy [r,g,b]
        self.cached_opls = []        # Optical Path Length (Phase)
        self.kdtree = None
        self.is_compiled = False

    def receive_wave_packet(self, positions, directions, colors, opls):
        """
        Forward Pass: The object receives energy from the universe.
        This populates the Causal Cache.
        """
        if len(positions) == 0:
            return
            
        # Store the incoming wave state
        self.cached_points.append(positions.cpu().numpy())
        self.cached_directions.append(directions.cpu().numpy())
        self.cached_colors.append(colors.cpu().numpy())
        self.cached_opls.append(opls.cpu().numpy())

    def compile_manifold(self):
        """Organize the cache for fast querying (simulating neural indexing)."""
        if not self.cached_points:
            print(f"[{self.name}] Manifold is empty (Object is in total darkness).")
            self.is_compiled = False
            return

        all_points = np.vstack(self.cached_points)
        self.all_dirs = np.vstack(self.cached_directions)
        self.all_colors = np.vstack(self.cached_colors)
        self.all_opls = np.concatenate(self.cached_opls)
        
        print(f"[{self.name}] Compiling Manifold with {len(all_points)} light packets...")
        self.kdtree = cKDTree(all_points)
        self.is_compiled = True

    def query_hologram(self, probe_points, view_directions):
        """
        Backward Pass: The Hologram Function.
        H(Local_State, View_Dir) -> Radiance [R, G, B]
        Implements Coherent Wave Summation (Interference).
        """
        N = len(probe_points)
        radiance = np.zeros((N, 3))
        
        if not self.is_compiled:
            return torch.tensor(radiance, dtype=torch.float32, device=probe_points.device)

        # Wavelengths for R, G, B (Scaled for visible interference in this macro scene)
        # Real light is nm, but our scene is meters. We use "demo wavelengths".
        lambdas = np.array([0.15, 0.12, 0.10]) # Red, Green, Blue
        k_vec = 2 * np.pi / lambdas

        # 1. Query Local State
        radius = 0.2
        dists, idxs = self.kdtree.query(probe_points.cpu().numpy(), k=20, distance_upper_bound=radius)
        
        # 2. Compute Holographic Transfer (Wave Interference)
        for i in range(N):
            valid_neighbors = [idx for d, idx in zip(dists[i], idxs[i]) if d != float('inf')]
            
            if not valid_neighbors:
                continue # Shadow
            
            # Coherent Summation: Sum of Complex Amplitudes
            # A_total = Sum( A_j * exp(i * phi_j) )
            # Intensity = |A_total|^2
            
            complex_amplitude = np.zeros(3, dtype=np.complex128)
            
            for idx in valid_neighbors:
                # Amplitude = sqrt(Intensity)
                amp = np.sqrt(self.all_colors[idx])
                
                # Phase = k * OPL
                opl = self.all_opls[idx]
                phase = k_vec * opl
                
                # Phasor
                phasor = amp * np.exp(1j * phase)
                complex_amplitude += phasor
            
            # Resulting Intensity
            # Normalize by N^2 to keep energy consistent with incoherent sum for constructive case
            # Or just normalize by N to average amplitude, then square.
            # Let's normalize by number of neighbors to get "Amplitude Density"
            count = len(valid_neighbors)
            avg_amplitude = complex_amplitude / count
            intensity = np.abs(avg_amplitude)**2
            
            # Boost brightness a bit since interference can be destructive
            radiance[i] = intensity * 5.0

        return torch.tensor(radiance, dtype=torch.float32, device=probe_points.device)

def intersect_sphere(origins, directions, center, radius):
    """Returns distance t to sphere, or inf if miss."""
    L = center - origins
    tca = torch.sum(L * directions, dim=1)
    d2 = torch.sum(L*L, dim=1) - tca*tca
    
    # Radius check
    miss_mask = d2 > radius**2
    
    thc = torch.sqrt(torch.clamp(radius**2 - d2, min=0))
    t0 = tca - thc
    t1 = tca + thc
    
    # We want smallest positive t
    t = t0
    # If t0 is negative (inside), try t1
    t = torch.where(t < 0, t1, t)
    # If still negative, it's behind
    miss_mask = miss_mask | (t < 0)
    
    t[miss_mask] = float('inf')
    return t

def refract(I, N, ior):
    """
    Snell's Law Refraction.
    I: Incident vectors (normalized)
    N: Surface normals (normalized)
    ior: Ratio of indices of refraction (n1 / n2)
    """
    cos_i = -torch.sum(I * N, dim=1, keepdim=True)
    sin2_t = ior**2 * (1 - cos_i**2)
    
    # Total Internal Reflection check
    mask_tir = (sin2_t > 1.0).flatten()
    
    # Compute refraction direction
    cos_t = torch.sqrt(torch.clamp(1 - sin2_t, min=0))
    T = ior * I + (ior * cos_i - cos_t) * N
    
    # If TIR, we should reflect, but for this demo we'll just zero them out
    T[mask_tir] = 0.0 
    return T

def run_hegri_flow_demo():
    print("=== HegriVRU Causal Flow Demonstration (Refractive Physics) ===")
    
    # --- SCENE SETUP ---
    light_pos = torch.tensor([1.8, 5.0, 3.6], device=device)
    
    # Objects
    sphere_blue_pos = torch.tensor([-1.5, 0.5, 0.0], device=device)
    sphere_blue_radius = 1.0
    sphere_blue_color = torch.tensor([0.1, 0.2, 1.0], device=device) # Blue
    
    sphere_red_pos = torch.tensor([1.5, 0.5, 0.0], device=device)
    sphere_red_radius = 1.0
    sphere_red_color = torch.tensor([1.0, 0.1, 0.1], device=device) # Red
    
    ground_y = -0.5
    ground_color = torch.tensor([0.9, 0.9, 0.9], device=device) # White
    
    # Holograms (Manifolds)
    holo_blue = HolographicManifold("Blue Ball")
    holo_red = HolographicManifold("Red Ball")
    holo_ground = HolographicManifold("Ground")
    
    # --- PHASE 1: FORWARD PASS (The Cause) ---
    print("\n[Phase 1] Forward Pass: Light Propagation (Full Wave Function)")
    num_photons = 200000 # More photons for caustics
    print(f"Emitting {num_photons} wave packets...")
    
    # Generate rays
    raw_dirs = torch.randn(num_photons, 3, device=device)
    raw_dirs[:, 1] = -torch.abs(raw_dirs[:, 1]) # Downwards
    raw_dirs = raw_dirs / torch.norm(raw_dirs, dim=1, keepdim=True)
    
    # Origins
    origins = light_pos.unsqueeze(0).expand(num_photons, 3)
    
    # Initialize Photon Colors (White)
    photon_colors = torch.ones(num_photons, 3, device=device)
    
    # Initialize Optical Path Length (Phase)
    photon_opls = torch.zeros(num_photons, device=device)
    
    # Track which rays are still active for ground trace
    active_rays_pos = origins.clone()
    active_rays_dir = raw_dirs.clone()
    
    # --- 1. Blue Sphere Interaction (Glass IOR 1.5) ---
    t_blue = intersect_sphere(origins, raw_dirs, sphere_blue_pos, sphere_blue_radius)
    hits_blue = t_blue != float('inf')
    
    if hits_blue.any():
        # A. Surface Hit (Reflection)
        pts = origins[hits_blue] + t_blue[hits_blue].unsqueeze(1) * raw_dirs[hits_blue]
        # OPL to surface
        d1 = t_blue[hits_blue]
        
        holo_blue.receive_wave_packet(pts, raw_dirs[hits_blue], photon_colors[hits_blue] * 0.1, photon_opls[hits_blue] + d1)
        
        # B. Refraction (Enter)
        N_enter = (pts - sphere_blue_pos) / sphere_blue_radius
        D_enter = raw_dirs[hits_blue]
        D_inside = refract(D_enter, N_enter, 1.0/1.5) # Air -> Glass
        
        # C. Traverse Sphere
        # Distance to exit: 2 * dot(Center - P, D_inside)
        L = sphere_blue_pos - pts
        dist_exit = 2.0 * torch.sum(L * D_inside, dim=1, keepdim=True)
        pts_exit = pts + dist_exit * D_inside
        
        # D. Refraction (Exit)
        N_exit = (pts_exit - sphere_blue_pos) / sphere_blue_radius # Outward normal
        D_exit = refract(D_inside, -N_exit, 1.5/1.0) # Glass -> Air
        
        # Update Active Rays
        active_rays_pos[hits_blue] = pts_exit
        active_rays_dir[hits_blue] = D_exit
        photon_colors[hits_blue] *= sphere_blue_color # Tint
        
        # Update OPL: Air path + Glass path * IOR
        photon_opls[hits_blue] += d1 * 1.0 + dist_exit.squeeze() * 1.5

    # --- 2. Red Sphere Interaction (Glass IOR 1.5) ---
    # Note: Assuming spheres don't overlap for this demo
    t_red = intersect_sphere(origins, raw_dirs, sphere_red_pos, sphere_red_radius)
    hits_red = t_red != float('inf')
    
    if hits_red.any():
        pts = origins[hits_red] + t_red[hits_red].unsqueeze(1) * raw_dirs[hits_red]
        d1 = t_red[hits_red]
        
        holo_red.receive_wave_packet(pts, raw_dirs[hits_red], photon_colors[hits_red] * 0.1, photon_opls[hits_red] + d1)
        
        # Refract Enter
        N_enter = (pts - sphere_red_pos) / sphere_red_radius
        D_inside = refract(raw_dirs[hits_red], N_enter, 1.0/1.5)
        
        # Traverse
        L = sphere_red_pos - pts
        dist_exit = 2.0 * torch.sum(L * D_inside, dim=1, keepdim=True)
        pts_exit = pts + dist_exit * D_inside
        
        # Refract Exit
        N_exit = (pts_exit - sphere_red_pos) / sphere_red_radius
        D_exit = refract(D_inside, -N_exit, 1.5/1.0)
        
        active_rays_pos[hits_red] = pts_exit
        active_rays_dir[hits_red] = D_exit
        photon_colors[hits_red] *= sphere_red_color
        
        photon_opls[hits_red] += d1 * 1.0 + dist_exit.squeeze() * 1.5

    # --- 3. Propagate to Ground ---
    # Now we trace the *modified* rays to the ground
    t_ground = (ground_y - active_rays_pos[:, 1]) / active_rays_dir[:, 1]
    
    valid_ground = (t_ground > 0)
    
    if valid_ground.any():
        pts_potential = active_rays_pos[valid_ground] + t_ground[valid_ground].unsqueeze(1) * active_rays_dir[valid_ground]
        dirs_potential = active_rays_dir[valid_ground]
        cols_potential = photon_colors[valid_ground]
        
        # Update OPL for final leg (Air)
        d_final = t_ground[valid_ground]
        opls_potential = photon_opls[valid_ground] + d_final * 1.0
        
        # Bounds check
        in_bounds = (pts_potential[:, 0] >= -10) & (pts_potential[:, 0] <= 10) & \
                    (pts_potential[:, 2] >= -30) & (pts_potential[:, 2] <= 10)
        
        if in_bounds.any():
            holo_ground.receive_wave_packet(
                pts_potential[in_bounds], 
                dirs_potential[in_bounds], 
                cols_potential[in_bounds],
                opls_potential[in_bounds]
            )

    # Compile
    holo_blue.compile_manifold()
    holo_red.compile_manifold()
    holo_ground.compile_manifold()
    
    # --- VISUALIZATION 1: THE CAUSAL MANIFOLD (3D) ---
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    
    all_pts_list = []
    # Plot all points with their colors
    for holo in [holo_ground, holo_blue, holo_red]:
        if holo.is_compiled:
            pts = np.vstack(holo.cached_points)
            cols = np.vstack(holo.cached_colors)
            cols = np.clip(cols, 0, 1)
            # Map: X->X, Z->Y, Y->Z for standard 3D plot orientation
            ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=1, c=cols, alpha=0.5)
            all_pts_list.append(pts)
            
    # Draw Lamp (Wireframe Sphere)
    u, v = np.mgrid[0:2*np.pi:10j, 0:np.pi:10j]
    lamp_r = 0.2
    lx_c, ly_c, lz_c = light_pos.cpu().numpy()
    
    lx = lx_c + lamp_r * np.cos(u) * np.sin(v)
    lz = lz_c + lamp_r * np.sin(u) * np.sin(v) # Z maps to Y
    ly = ly_c + lamp_r * np.cos(v)             # Y maps to Z
    
    ax.plot_wireframe(lx, lz, ly, color='yellow', alpha=0.8)
    ax.text(lx_c, lz_c, ly_c+0.5, "Lamp", color='black')

    # Draw P->Hologram Vectors (Photons)
    if all_pts_list:
        all_pts = np.vstack(all_pts_list)
        # Subsample for visualization
        if len(all_pts) > 50:
            indices = np.random.choice(len(all_pts), 50, replace=False)
            subset = all_pts[indices]
        else:
            subset = all_pts
            
        for pt in subset:
            # Line from Light to Point
            ax.plot([lx_c, pt[0]], [lz_c, pt[2]], [ly_c, pt[1]], 
                    color='yellow', alpha=0.2, linewidth=0.5)
            
    ax.set_title("The Causal Flow (3D Manifold)\nYellow Lines = P->Hologram Vectors")
    ax.set_xlabel("X")
    ax.set_ylabel("Z (Depth)")
    ax.set_zlabel("Y (Height)")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_zlim(-1, 5)
    ax.view_init(elev=30, azim=-60)
    
    # --- PHASE 2: BACKWARD PASS (The Effect) ---
    print("\n[Phase 2] Backward Pass: Holographic Query")
    
    # Camera Setup (Top-Down Orthographic)
    res = 256
    x = torch.linspace(-5, 5, res)
    z = torch.linspace(-5, 5, res)
    X, Z = torch.meshgrid(x, z, indexing='xy')
    
    # Ray Origins (High up)
    ray_origins = torch.stack([X.flatten(), torch.full_like(X.flatten(), 10.0), Z.flatten()], dim=1).to(device)
    # Ray Dirs (Straight down)
    ray_dirs = torch.tensor([0.0, -1.0, 0.0], device=device).expand_as(ray_origins)
    
    # 1. Visibility Solve (Geometric)
    # Who do we see?
    t_blue = intersect_sphere(ray_origins, ray_dirs, sphere_blue_pos, sphere_blue_radius)
    t_red = intersect_sphere(ray_origins, ray_dirs, sphere_red_pos, sphere_red_radius)
    
    # Always trace to ground (Background)
    t_ground = (ground_y - ray_origins[:, 1]) / ray_dirs[:, 1]
    pts_ground = ray_origins + t_ground.unsqueeze(1) * ray_dirs
    
    # 2. Query Ground Hologram (Background Layer)
    ground_image = holo_ground.query_hologram(pts_ground, ray_dirs)
    final_image = ground_image.clone()
    
    # 3. Composite Glass Spheres (Foreground Layer)
    # Blue Sphere
    mask_blue = t_blue != float('inf')
    if mask_blue.any():
        # Tint background
        final_image[mask_blue] *= sphere_blue_color
        # Add surface reflection (from manifold)
        pts = ray_origins[mask_blue] + t_blue[mask_blue].unsqueeze(1) * ray_dirs[mask_blue]
        reflection = holo_blue.query_hologram(pts, ray_dirs[mask_blue])
        final_image[mask_blue] += reflection
        
    # Red Sphere
    mask_red = t_red != float('inf')
    if mask_red.any():
        # Tint background
        final_image[mask_red] *= sphere_red_color
        # Add surface reflection
        pts = ray_origins[mask_red] + t_red[mask_red].unsqueeze(1) * ray_dirs[mask_red]
        reflection = holo_red.query_hologram(pts, ray_dirs[mask_red])
        final_image[mask_red] += reflection

    # Reshape
    image = final_image.reshape(res, res, 3).cpu().numpy()
    image = np.clip(image, 0, 1)
    
    # --- VISUALIZATION 2: THE RENDERED VIEW ---
    plt.subplot(1, 2, 2)
    plt.imshow(image, extent=[-5, 5, -5, 5], origin='lower')
    plt.title("The Eye's View (Holographic Query)")
    plt.xlabel("X")
    plt.ylabel("Z")
    
    plt.tight_layout()
    plt.savefig('hegri_flow_proof.png')
    print("\n✓ Proof generated: hegri_flow_proof.png")

if __name__ == "__main__":
    run_hegri_flow_demo()
