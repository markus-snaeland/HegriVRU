import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import argparse
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.getcwd())

# Import pipeline components
from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D
from src.primitives.composite import CompositePrimitive
from src.primitives.csg_training_oracle import CSGTrainingOracle, RigidPose
from src.manifold_engine.core.data_structures import WavePacket3D
from src.manifold_engine.rendering.renderer import Camera
from src.physics.dyadic_greens import DyadicGreensSolver
# We will import other components as needed for different render modes

STATE_FILE = "bench_state.json"

class HegriBench:
    def __init__(self):
        self.state = self.load_state()
        self.setup_scene()

    def load_state(self):
        # Apple scale: Radius ~4cm (0.04m)
        # Scene scale: ~30cm (0.3m)
        default_state = {
            "eye_pos": [0.0, 0.15, 0.4],       # 15cm up, 40cm back
            "light_pos": [0.2, 0.5, 0.2],      # 20cm right, 50cm up, 20cm fwd
            "blue_ball_pos": [-0.06, 0.04, 0.0], # 6cm left, sitting on y=0
            "red_ball_pos": [0.06, 0.04, 0.0],   # 6cm right
            "ground_y": 0.0
        }
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, 'r') as f:
                    return json.load(f)
            except:
                return default_state
        return default_state

    def save_state(self):
        with open(STATE_FILE, 'w') as f:
            json.dump(self.state, f, indent=4)

    def setup_scene(self):
        # Reconstruct scene from state
        # Radius 0.04 = 4cm (Apple size)
        self.blue_ball = AnalyticSphere3D(
            center=torch.tensor(self.state["blue_ball_pos"]), 
            radius=0.04, material_id=1, ior=1.5
        )
        self.red_ball = AnalyticSphere3D(
            center=torch.tensor(self.state["red_ball_pos"]), 
            radius=0.04, material_id=2, ior=1.5
        )
        # Ground plane at y=0
        self.ground = AnalyticBox3D(
            min_point=torch.tensor([-1.0, -0.1, -1.0]), 
            max_point=torch.tensor([1.0, self.state["ground_y"], 1.0]), 
            material_id=3, ior=1.5
        )
        self.scene = CompositePrimitive([self.blue_ball, self.red_ball, self.ground])
        
        self.camera = Camera(
            position=torch.tensor(self.state["eye_pos"]),
            look_at=torch.tensor([0.0, 0.04, 0.0]), # Look at apples
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=40.0,
            aspect_ratio=1.0
        )

    def cmd_set_eye(self, x, y, z):
        self.state["eye_pos"] = [float(x), float(y), float(z)]
        self.save_state()
        print(f"Eye moved to {self.state['eye_pos']}")

    def cmd_set_light(self, x, y, z):
        self.state["light_pos"] = [float(x), float(y), float(z)]
        self.save_state()
        print(f"Light moved to {self.state['light_pos']}")

    def cmd_move_object(self, obj_name, x, y, z):
        key = f"{obj_name}_pos"
        if key in self.state:
            self.state[key] = [float(x), float(y), float(z)]
            self.save_state()
            print(f"{obj_name} moved to {self.state[key]}")
        else:
            print(f"Unknown object: {obj_name}")

    def _get_shimmer_points(self):
        """Helper to get surface hits from Eye perspective."""
        width, height = 64, 64
        ray_directions = self.camera.get_ray_directions(width, height)
        ray_origins = self.camera.position.unsqueeze(0).unsqueeze(0).expand(height, width, 3)
        
        origins_flat = ray_origins.reshape(-1, 3)
        dirs_flat = ray_directions.reshape(-1, 3)
        
        t_min = torch.full((len(origins_flat),), float('inf'))
        hit_mask_final = torch.zeros((len(origins_flat),), dtype=torch.bool)
        
        for prim in self.scene.primitives:
            res = prim.get_intervals(origins_flat, dirs_flat)
            mask = res.hit_mask.squeeze()
            t = res.t_enter.squeeze()
            
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            if t.dim() == 0: t = t.unsqueeze(0)
            
            valid_hit = mask & (t > 0) & (t < t_min)
            t_min = torch.where(valid_hit, t, t_min)
            hit_mask_final = hit_mask_final | valid_hit

        hit_indices = torch.where(hit_mask_final)[0]
        hit_t = t_min[hit_indices]
        hit_origins = origins_flat[hit_indices]
        hit_dirs = dirs_flat[hit_indices]
        return hit_origins + hit_dirs * hit_t.unsqueeze(1)

    def render_shimmer(self):
        print("Rendering Shimmer Box visualization...")
        self.setup_scene()
        intersection_points = self._get_shimmer_points()
        
        # 3. Plot
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot Objects
        self._plot_wireframe(ax, self.blue_ball, 'blue')
        self._plot_wireframe(ax, self.red_ball, 'red')
        self._plot_box(ax, self.ground, 'gray')
        
        # Plot Eye
        eye = self.state["eye_pos"]
        ax.scatter(eye[0], eye[1], eye[2], c='black', s=100, label='Eye')
        
        # Plot Light
        light = self.state["light_pos"]
        ax.scatter(light[0], light[1], light[2], c='yellow', s=200, marker='*', label='Light')
        
        # Plot Shimmer Points
        pts = intersection_points.detach().numpy()
        if len(pts) > 0:
            # Downsample for speed
            if len(pts) > 500:
                indices = np.random.choice(len(pts), 500, replace=False)
                pts = pts[indices]
            ax.scatter(pts[:,0], pts[:,1], pts[:,2], c='red', s=5, alpha=0.5, label='Shimmer Hits')
            
            # Draw a few rays
            for i in range(0, len(pts), 20):
                ax.plot([eye[0], pts[i,0]], [eye[1], pts[i,1]], [eye[2], pts[i,2]], c='orange', alpha=0.1)

        ax.set_title("Bench: Shimmer Box View")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.legend()
        
        # Auto-center view
        ax.set_xlim(-5, 5); ax.set_ylim(-2, 5); ax.set_zlim(-5, 5)
        ax.view_init(elev=30, azim=-60)
        
        plt.savefig('bench_shimmer.png')
        print("Saved to bench_shimmer.png")
        plt.close()

    def render_light_pass(self):
        print("Rendering Light Pass (Backside Activation)...")
        self.setup_scene()
        
        # Setup "Light Camera" to generate rays from light perspective
        # This simulates the Dwarf emitting light towards the scene center
        light_cam = Camera(
            position=torch.tensor(self.state["light_pos"]),
            look_at=torch.tensor([0.0, 0.0, 0.0]),
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=60.0, # Wider FOV for light coverage
            aspect_ratio=1.0
        )
        
        # 1. Cast Rays
        width, height = 64, 64
        ray_directions = light_cam.get_ray_directions(width, height)
        ray_origins = light_cam.position.unsqueeze(0).unsqueeze(0).expand(height, width, 3)
        
        origins_flat = ray_origins.reshape(-1, 3)
        dirs_flat = ray_directions.reshape(-1, 3)
        
        # 2. Intersect (Same logic as shimmer)
        t_min = torch.full((len(origins_flat),), float('inf'))
        hit_mask_final = torch.zeros((len(origins_flat),), dtype=torch.bool)
        
        for prim in self.scene.primitives:
            res = prim.get_intervals(origins_flat, dirs_flat)
            mask = res.hit_mask.squeeze()
            t = res.t_enter.squeeze()
            
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            if t.dim() == 0: t = t.unsqueeze(0)
            
            valid_hit = mask & (t > 0) & (t < t_min)
            t_min = torch.where(valid_hit, t, t_min)
            hit_mask_final = hit_mask_final | valid_hit

        hit_indices = torch.where(hit_mask_final)[0]
        hit_t = t_min[hit_indices]
        hit_origins = origins_flat[hit_indices]
        hit_dirs = dirs_flat[hit_indices]
        intersection_points = hit_origins + hit_dirs * hit_t.unsqueeze(1)
        
        # 3. Plot
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        self._plot_wireframe(ax, self.blue_ball, 'blue')
        self._plot_wireframe(ax, self.red_ball, 'red')
        self._plot_box(ax, self.ground, 'gray')
        
        # Plot Eye (for reference)
        eye = self.state["eye_pos"]
        ax.scatter(eye[0], eye[1], eye[2], c='black', s=50, label='Eye')
        
        # Plot Light
        light = self.state["light_pos"]
        ax.scatter(light[0], light[1], light[2], c='yellow', s=200, marker='*', label='Light (Dwarf)')
        
        # Plot Light Hits (Backside Activation)
        pts = intersection_points.detach().numpy()
        if len(pts) > 0:
            if len(pts) > 500:
                indices = np.random.choice(len(pts), 500, replace=False)
                pts = pts[indices]
            ax.scatter(pts[:,0], pts[:,1], pts[:,2], c='gold', s=10, alpha=0.8, label='Light Hits')
            
            # Draw rays from Light
            for i in range(0, len(pts), 20):
                ax.plot([light[0], pts[i,0]], [light[1], pts[i,1]], [light[2], pts[i,2]], c='yellow', alpha=0.1)

        ax.set_title("Bench: Light Pass (Backside Activation)")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.legend()
        
        # View from the side to see the "back" of the objects relative to the eye
        ax.set_xlim(-5, 5); ax.set_ylim(-2, 5); ax.set_zlim(-5, 5)
        ax.view_init(elev=30, azim=120) 
        
        plt.savefig('bench_light.png')
        print("Saved to bench_light.png")
        plt.close()

    def render_flow(self):
        print("Rendering Flow (Green's Function Integration)...")
        self.setup_scene()
        
        # 1. Eye Pass (Demand) -> Shimmer Box
        # We need exact pixel mapping here, not just points
        width, height = 64, 64
        ray_directions = self.camera.get_ray_directions(width, height)
        ray_origins = self.camera.position.unsqueeze(0).unsqueeze(0).expand(height, width, 3)
        
        origins_flat = ray_origins.reshape(-1, 3)
        dirs_flat = ray_directions.reshape(-1, 3)
        
        # Intersect to find r_surf
        t_min = torch.full((len(origins_flat),), float('inf'))
        hit_mask_final = torch.zeros((len(origins_flat),), dtype=torch.bool)
        
        for prim in self.scene.primitives:
            res = prim.get_intervals(origins_flat, dirs_flat)
            mask = res.hit_mask.squeeze()
            t = res.t_enter.squeeze()
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            if t.dim() == 0: t = t.unsqueeze(0)
            valid_hit = mask & (t > 0) & (t < t_min)
            t_min = torch.where(valid_hit, t, t_min)
            hit_mask_final = hit_mask_final | valid_hit

        hit_indices = torch.where(hit_mask_final)[0]
        r_surf = origins_flat[hit_indices] + dirs_flat[hit_indices] * t_min[hit_indices].unsqueeze(1)
        
        print(f"  Demand: {len(r_surf)} pixels hit surface")
        
        if len(r_surf) == 0:
            print("  No surface hits. Image will be empty.")
            return

        # 2. Light Pass (Supply) -> Virtual Sources
        device = torch.device('cpu')
        oracle = CSGTrainingOracle(root=self.scene, pose=RigidPose.identity(device), device=device)
        
        light_cam = Camera(
            position=torch.tensor(self.state["light_pos"]),
            look_at=torch.tensor([0.0, 0.0, 0.0]),
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=60.0, aspect_ratio=1.0
        )
        # INCREASED RESOLUTION: 64x64 = 4096 sources
        l_w, l_h = 64, 64
        l_dirs = light_cam.get_ray_directions(l_w, l_h).reshape(-1, 3)
        l_orgs = light_cam.position.unsqueeze(0).expand(len(l_dirs), 3)
        
        # Random polarization for non-zero current
        pol = torch.randn_like(l_dirs)
        pol = pol / torch.norm(pol, dim=1, keepdim=True)
        
        # VISIBLE LIGHT: 550nm (Green)
        target_wavelength = 550e-9
        
        wp = WavePacket3D(
            origins=l_orgs,
            directions=l_dirs,
            spread_omega=torch.zeros(len(l_orgs), 1),
            wavelengths=torch.full((len(l_orgs), 1), target_wavelength), 
            optical_depth=torch.zeros(len(l_orgs), 1),
            phase=torch.zeros(len(l_orgs), 1),
            amplitude=torch.ones(len(l_orgs), 1),
            coherence_mask=torch.ones(len(l_orgs), 1),
            lumen_accum=torch.ones(len(l_orgs), 1),
            lumen_threshold=0.01,
            device=device,
            polarization=pol
        )
        
        print("  Querying Oracle...")
        routing = oracle.query_manifold(wp, lod_budget=torch.ones(len(l_orgs)))
        
        valid_mask = routing.hit_mask.squeeze()
        r_pred = routing.next_position[valid_mask]
        
        # Construct Source Current J
        pol_out = routing.next_polarization[valid_mask]
        if pol_out is None: pol_out = pol[valid_mask] # Fallback
        
        amp_out = routing.fresnel_coeff[valid_mask]
        opl_out = routing.optical_path_length[valid_mask]
        
        k = 2 * np.pi / target_wavelength
        phase = k * opl_out
        J = amp_out * pol_out * torch.exp(1j * phase)
        
        print(f"  Supply: {len(r_pred)} Virtual Sources")
        
        # 3. Green's Propagation
        print("  Integrating Green's Function...")
        solver = DyadicGreensSolver(device=device)
        
        E_surf = solver.propagate(r_pred, J, r_surf, k)
        
        # 4. Image Formation (Coherent)
        Intensity_Coherent = torch.sum(torch.abs(E_surf)**2, dim=1)
        
        # Map back to image
        img_tensor = torch.zeros(height * width)
        img_tensor[hit_indices] = Intensity_Coherent
        img = img_tensor.reshape(height, width).numpy()
        
        # Normalize for display
        if img.max() > 0:
            img = img / img.max()
            
        plt.figure(figsize=(8, 8))
        plt.imshow(img, cmap='inferno', origin='upper') 
        plt.colorbar(label='Intensity')
        plt.title(f"Holographic (lambda={target_wavelength}, N={len(r_pred)})")
        plt.savefig('bench_flow.png')
        print("Saved to bench_flow.png")
        plt.close()

    def render_flow_rgb(self):
        print("Rendering RGB Holographic Flow...")
        self.setup_scene()
        
        # 1. Eye Pass (Demand)
        width, height = 64, 64
        ray_directions = self.camera.get_ray_directions(width, height)
        ray_origins = self.camera.position.unsqueeze(0).unsqueeze(0).expand(height, width, 3)
        
        origins_flat = ray_origins.reshape(-1, 3)
        dirs_flat = ray_directions.reshape(-1, 3)
        
        # Intersect
        t_min = torch.full((len(origins_flat),), float('inf'))
        hit_mask_final = torch.zeros((len(origins_flat),), dtype=torch.bool)
        
        for prim in self.scene.primitives:
            res = prim.get_intervals(origins_flat, dirs_flat)
            mask = res.hit_mask.squeeze()
            t = res.t_enter.squeeze()
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            if t.dim() == 0: t = t.unsqueeze(0)
            valid_hit = mask & (t > 0) & (t < t_min)
            t_min = torch.where(valid_hit, t, t_min)
            hit_mask_final = hit_mask_final | valid_hit

        hit_indices = torch.where(hit_mask_final)[0]
        r_surf = origins_flat[hit_indices] + dirs_flat[hit_indices] * t_min[hit_indices].unsqueeze(1)
        print(f"  Demand: {len(r_surf)} pixels hit surface")

        # 2. Loop over RGB Wavelengths
        wavelengths = {
            'red': 635e-9,
            'green': 532e-9,
            'blue': 450e-9
        }
        
        rgb_channels = {}
        
        device = torch.device('cpu')
        oracle = CSGTrainingOracle(root=self.scene, pose=RigidPose.identity(device), device=device)
        solver = DyadicGreensSolver(device=device)
        
        # Light Setup
        light_cam = Camera(
            position=torch.tensor(self.state["light_pos"]),
            look_at=torch.tensor([0.0, 0.0, 0.0]),
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=60.0, aspect_ratio=1.0
        )
        l_w, l_h = 64, 64
        l_dirs = light_cam.get_ray_directions(l_w, l_h).reshape(-1, 3)
        l_orgs = light_cam.position.unsqueeze(0).expand(len(l_dirs), 3)
        
        # Base polarization
        pol_base = torch.randn_like(l_dirs)
        pol_base = pol_base / torch.norm(pol_base, dim=1, keepdim=True)

        for color_name, wl in wavelengths.items():
            print(f"  Processing {color_name.upper()} channel (lambda={wl:.2e})...")
            
            # Supply Pass
            wp = WavePacket3D(
                origins=l_orgs,
                directions=l_dirs,
                spread_omega=torch.zeros(len(l_orgs), 1),
                wavelengths=torch.full((len(l_orgs), 1), wl), 
                optical_depth=torch.zeros(len(l_orgs), 1),
                phase=torch.zeros(len(l_orgs), 1),
                amplitude=torch.ones(len(l_orgs), 1),
                coherence_mask=torch.ones(len(l_orgs), 1),
                lumen_accum=torch.ones(len(l_orgs), 1),
                lumen_threshold=0.01,
                device=device,
                polarization=pol_base
            )
            
            routing = oracle.query_manifold(wp, lod_budget=torch.ones(len(l_orgs)))
            valid_mask = routing.hit_mask.squeeze()
            r_pred = routing.next_position[valid_mask]
            
            pol_out = routing.next_polarization[valid_mask]
            if pol_out is None: pol_out = pol_base[valid_mask]
            
            amp_out = routing.fresnel_coeff[valid_mask]
            opl_out = routing.optical_path_length[valid_mask]
            
            k = 2 * np.pi / wl
            phase = k * opl_out
            J = amp_out * pol_out * torch.exp(1j * phase)
            
            # Green's Propagation
            E_surf = solver.propagate(r_pred, J, r_surf, k)
            
            # Intensity
            I = torch.sum(torch.abs(E_surf)**2, dim=1)
            
            # Map to image
            img_ch = torch.zeros(height * width)
            img_ch[hit_indices] = I
            rgb_channels[color_name] = img_ch.reshape(height, width)

        # Combine to RGB
        print("  Compositing RGB Image...")
        rgb_img = torch.stack([
            rgb_channels['red'],
            rgb_channels['green'],
            rgb_channels['blue']
        ], dim=-1).numpy()
        
        # Normalize globally or per channel?
        # Per channel maximizes dynamic range for visualization
        for c in range(3):
            if rgb_img[..., c].max() > 0:
                rgb_img[..., c] /= rgb_img[..., c].max()
                
        plt.figure(figsize=(8, 8))
        plt.imshow(rgb_img, origin='upper')
        plt.title("RGB Holographic Reconstruction")
        plt.savefig('bench_flow_rgb.png')
        print("Saved to bench_flow_rgb.png")
        plt.close()

    def render_hologram(self):
        print("Rendering Hologram Query (The Bridge)...")
        self.setup_scene()
        
        # 1. Eye Pass (Demand) -> Shimmer Box
        shimmer_points = self._get_shimmer_points()
        print(f"  Demand: {len(shimmer_points)} Shimmer Points")
        
        # 2. Light Pass (Supply) -> Virtual Sources
        # Setup Oracle
        device = torch.device('cpu')
        oracle = CSGTrainingOracle(root=self.scene, pose=RigidPose.identity(device), device=device)
        
        # Generate Light Rays
        light_cam = Camera(
            position=torch.tensor(self.state["light_pos"]),
            look_at=torch.tensor([0.0, 0.0, 0.0]),
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=60.0, aspect_ratio=1.0
        )
        width, height = 32, 32 # Lower res for hologram query
        l_dirs = light_cam.get_ray_directions(width, height).reshape(-1, 3)
        l_orgs = light_cam.position.unsqueeze(0).expand(len(l_dirs), 3)
        
        wp = WavePacket3D(
            origins=l_orgs,
            directions=l_dirs,
            spread_omega=torch.zeros(len(l_orgs), 1),
            wavelengths=torch.full((len(l_orgs), 1), 0.5),
            optical_depth=torch.zeros(len(l_orgs), 1),
            phase=torch.zeros(len(l_orgs), 1),
            amplitude=torch.ones(len(l_orgs), 1),
            coherence_mask=torch.ones(len(l_orgs), 1),
            lumen_accum=torch.ones(len(l_orgs), 1),
            lumen_threshold=0.01,
            device=device
        )
        
        print("  Querying Oracle for Light Paths...")
        routing = oracle.query_manifold(wp, lod_budget=torch.ones(len(l_orgs)))
        
        valid_mask = routing.hit_mask.squeeze()
        exit_points = routing.next_position[valid_mask]
        # exit_dirs = routing.next_direction[valid_mask] # Not strictly needed for Green's pos-to-pos
        
        print(f"  Supply: {len(exit_points)} Virtual Sources")
        
        # 3. Visualize
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        self._plot_wireframe(ax, self.blue_ball, 'blue')
        self._plot_wireframe(ax, self.red_ball, 'red')
        self._plot_box(ax, self.ground, 'gray')
        
        # Plot Eye & Light
        eye = self.state["eye_pos"]
        light = self.state["light_pos"]
        ax.scatter(eye[0], eye[1], eye[2], c='black', s=100, label='Eye')
        ax.scatter(light[0], light[1], light[2], c='yellow', s=200, marker='*', label='Light')
        
        # Plot View Frustum (Eye Box)
        # Get corner rays
        width, height = 64, 64
        ray_dirs = self.camera.get_ray_directions(width, height) # [H, W, 3]
        
        # Corners: TL, TR, BL, BR
        corners_idx = [(0, 0), (0, width-1), (height-1, 0), (height-1, width-1)]
        frustum_len = 5.0 # Length of frustum lines
        
        for r, c in corners_idx:
            d = ray_dirs[r, c].numpy()
            # Draw line from Eye to Eye + d * len
            end = np.array(eye) + d * frustum_len
            ax.plot([eye[0], end[0]], [eye[1], end[1]], [eye[2], end[2]], c='black', linestyle='--', alpha=0.5)
            
        # Draw "Film Plane" rectangle at some distance (e.g. 2.0)
        film_dist = 2.0
        film_corners = []
        for r, c in corners_idx:
            d = ray_dirs[r, c].numpy()
            film_corners.append(np.array(eye) + d * film_dist)
            
        # Connect corners to form rectangle
        # TL -> TR -> BR -> BL -> TL
        order = [0, 1, 3, 2, 0]
        xs = [film_corners[i][0] for i in order]
        ys = [film_corners[i][1] for i in order]
        zs = [film_corners[i][2] for i in order]
        ax.plot(xs, ys, zs, c='black', alpha=0.5, label='Film Plane')

        # Plot Shimmer Points (Red)
        pts_s = shimmer_points.detach().numpy()
        if len(pts_s) > 0:
            # Subsample
            if len(pts_s) > 300:
                idx = np.random.choice(len(pts_s), 300, replace=False)
                pts_s = pts_s[idx]
            ax.scatter(pts_s[:,0], pts_s[:,1], pts_s[:,2], c='red', s=10, alpha=0.6, label='Shimmer Box (Demand)')
            
        # Plot Virtual Sources (Green)
        pts_v = exit_points.detach().numpy()
        if len(pts_v) > 0:
            # Subsample
            if len(pts_v) > 300:
                idx = np.random.choice(len(pts_v), 300, replace=False)
                pts_v = pts_v[idx]
            ax.scatter(pts_v[:,0], pts_v[:,1], pts_v[:,2], c='lime', s=10, alpha=0.8, label='Virtual Sources (Supply)')
            
            # Draw Green's Connections (The Bridge)
            # Connect a few random Virtual Sources to a few random Shimmer Points
            # to illustrate the "All-to-All" nature (just drawing a few lines)
            if len(pts_s) > 0:
                for i in range(20): # Draw 20 random connections
                    v = pts_v[np.random.randint(len(pts_v))]
                    s = pts_s[np.random.randint(len(pts_s))]
                    ax.plot([v[0], s[0]], [v[1], s[1]], [v[2], s[2]], c='cyan', alpha=0.3, linewidth=0.5)

        ax.set_title("Bench: Hologram Query (Green's Function Bridge)")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.legend()
        
        ax.set_xlim(-5, 5); ax.set_ylim(-2, 5); ax.set_zlim(-5, 5)
        ax.view_init(elev=30, azim=-60)
        
        plt.savefig('bench_hologram.png')
        print("Saved to bench_hologram.png")
        plt.close()

    def _plot_wireframe(self, ax, sphere, color):
        u, v = np.mgrid[0:2*np.pi:10j, 0:np.pi:10j]
        x = sphere.center[0].item() + sphere.radius.item() * np.cos(u) * np.sin(v)
        y = sphere.center[1].item() + sphere.radius.item() * np.sin(u) * np.sin(v)
        z = sphere.center[2].item() + sphere.radius.item() * np.cos(v)
        ax.plot_wireframe(x, y, z, color=color, alpha=0.2)

    def _plot_box(self, ax, box, color):
        min_p = box.min_point.numpy()
        max_p = box.max_point.numpy()
        # Simple box corners
        corners = np.array([
            [min_p[0], min_p[1], min_p[2]],
            [max_p[0], min_p[1], min_p[2]],
            [max_p[0], max_p[1], min_p[2]],
            [min_p[0], max_p[1], min_p[2]],
            [min_p[0], min_p[1], max_p[2]],
            [max_p[0], min_p[1], max_p[2]],
            [max_p[0], max_p[1], max_p[2]],
            [min_p[0], max_p[1], max_p[2]]
        ])
        # Just plot vertices for speed/clarity
        ax.scatter(corners[:,0], corners[:,1], corners[:,2], c=color, alpha=0.5)

def main():
    parser = argparse.ArgumentParser(description="HegriVRU Test Bench")
    subparsers = parser.add_subparsers(dest="command")

    # Set Eye
    eye_parser = subparsers.add_parser("set_eye")
    eye_parser.add_argument("x", type=float); eye_parser.add_argument("y", type=float); eye_parser.add_argument("z", type=float)

    # Set Light
    light_parser = subparsers.add_parser("set_light")
    light_parser.add_argument("x", type=float); light_parser.add_argument("y", type=float); light_parser.add_argument("z", type=float)

    # Move Object
    move_parser = subparsers.add_parser("move_object")
    move_parser.add_argument("name", type=str)
    move_parser.add_argument("x", type=float); move_parser.add_argument("y", type=float); move_parser.add_argument("z", type=float)

    # Render
    render_parser = subparsers.add_parser("render")
    render_parser.add_argument("mode", type=str, choices=["shimmer", "light", "hologram", "flow", "rgb"], default="shimmer")

    args = parser.parse_args()
    bench = HegriBench()

    if args.command == "set_eye":
        bench.cmd_set_eye(args.x, args.y, args.z)
    elif args.command == "set_light":
        bench.cmd_set_light(args.x, args.y, args.z)
    elif args.command == "move_object":
        bench.cmd_move_object(args.name, args.x, args.y, args.z)
    elif args.command == "render":
        if args.mode == "shimmer":
            bench.render_shimmer()
        elif args.mode == "light":
            bench.render_light_pass()
        elif args.mode == "hologram":
            bench.render_hologram()
        elif args.mode == "flow":
            bench.render_flow()
        elif args.mode == "rgb":
            bench.render_flow_rgb()
        else:
            print(f"Mode {args.mode} not yet implemented in bench.")
    else:
        # Default action if no args: render shimmer
        bench.render_shimmer()

if __name__ == "__main__":
    main()
