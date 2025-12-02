"""
Hopfield-SIREN Simple Debugger
==============================

Interactive matplotlib-based debugger for single input/output visualization.
No Gradio dependency - uses matplotlib widgets for interaction.

ARCHITECTURE BREAKDOWN:
==========================================
Input (10D):
  - position[3]      : where ray starts
  - direction[3]     : ray direction vector
  - wavelength[1]    : light wavelength (nm)
  - polarization[3]  : polarization state

SIREN TRUNK (Encoder):
  - Encodes full 10D input → latent space
  - Preserves spatial + directional context

HOPFIELD LAYER (Context-Aware Spatial Router):
  - Input: latent encoding (contains position+direction+λ+pol)
  - Learns: "Given this full ray state, which surface point?"
  - Output: latent pattern → decoded to next_pos[3]
  - Why full context? Hit position depends on:
    * Starting position (spatial)
    * Ray direction (which surface?)
    * Wavelength (wavelength-dependent routing)
    * Polarization (transmission vs reflection)

SIREN HEAD (Decoder):
  - Input: Hopfield-routed latent state
  - Learns: Physics at the hit point
  - Output: next_dir[3], spread[1], pol[3], opl[1], amplitude[1]

Combined Output (12D):
  [0:3]   next_pos     - From Hopfield routing
  [3:6]   next_dir     - From SIREN physics
  [6]     spread       - From SIREN physics
  [7:10]  polarization - From SIREN physics
  [10]    opl          - From SIREN physics
  [11]    amplitude    - From SIREN physics

Key Insight:
  Hopfield learns WHICH surface point (spatial routing)
  SIREN learns WHAT HAPPENS at that point (local physics)
==========================================

Run with: python debug_hopfield_simple.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
import sys
import os

# Add project root to path
sys.path.insert(0, os.getcwd())

from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D
from src.primitives.composite import CompositePrimitive
from src.primitives.csg_training_oracle import CSGTrainingOracle, RigidPose
from src.manifold_engine.core.data_structures import WavePacket3D
from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D


class SimpleDebugger:
    """Simple matplotlib-based debugger."""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Initializing on {self.device}...")
        
        # Scene setup
        self.blue_ball = AnalyticSphere3D(
            center=torch.tensor([-0.06, 0.04, 0.0]), 
            radius=0.04, material_id=1, ior=1.5
        )
        self.red_ball = AnalyticSphere3D(
            center=torch.tensor([0.06, 0.04, 0.0]), 
            radius=0.04, material_id=2, ior=1.5
        )
        self.ground = AnalyticBox3D(
            min_point=torch.tensor([-1.0, -0.1, -1.0]), 
            max_point=torch.tensor([1.0, 0.0, 1.0]), 
            material_id=3, ior=1.5
        )
        self.scene = CompositePrimitive([self.blue_ball, self.red_ball, self.ground])
        
        # Oracle
        self.oracle = CSGTrainingOracle(
            root=self.scene, 
            pose=RigidPose.identity(torch.device('cpu')), 
            device=torch.device('cpu')
        )
        
        # Model (optional)
        self.model = None
        
        # Training state
        self.training_active = False
        self.current_epoch = 0
        self.training_losses = []
        self.last_loss = None
        
        # Current state
        self.pos = [0.0, 0.08, 0.0]
        self.direction = [0.0, -1.0, 0.0]
        self.wavelength_nm = 635
        self.polarization = [1.0, 0.0, 0.0]
        
        # Bundle settings
        self.bundle_rays = 10
        self.bundle_radius = 0.01  # Angular spread in radians
        
        # UI state
        self.auto_update = True
        
        self.setup_ui()
        
    def load_checkpoint(self, path):
        """Load trained model."""
        if not os.path.exists(path):
            print(f"❌ Checkpoint not found: {path}")
            return
        
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.model = HopfieldRayTransfer3D(
                hidden_dim=256,
                num_layers_trunk=4,
                num_layers_head=3,
                num_patterns=1024,
                omega_0=30.0
            ).to(self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            epoch = checkpoint.get('epoch', 'unknown')
            loss = checkpoint.get('loss', 'unknown')
            print(f"✅ Loaded checkpoint epoch {epoch} (loss: {loss:.6f})")
            
        except Exception as e:
            print(f"❌ Error loading: {str(e)}")
    
    def train_model(self, num_epochs=50, batch_size=512, lr=1e-4):
        """Train the model with live visualization updates."""
        print(f"\n{'='*60}")
        print(f"Starting Training: {num_epochs} epochs")
        print(f"{'='*60}")
        
        # Initialize model if not exists
        if self.model is None:
            self.model = HopfieldRayTransfer3D(
                hidden_dim=256,
                num_layers_trunk=4,
                num_layers_head=3,
                num_patterns=1024,
                omega_0=30.0
            ).to(self.device)
        
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        # Per-wavelength normalization
        max_by_wl = {635: None, 532: None, 450: None}
        
        # Training loop
        for epoch in range(num_epochs):
            if not self.training_active:
                print("\n⏸️ Training paused by user")
                break
            
            self.current_epoch += 1
            
            # Generate training batch
            positions = torch.rand(batch_size, 3) * 0.2 - 0.1
            positions[:, 1] = torch.rand(batch_size) * 0.15  # Y: [0, 0.15]
            
            directions = torch.randn(batch_size, 3)
            directions = directions / (torch.norm(directions, dim=1, keepdim=True) + 1e-8)
            
            wavelengths = torch.randint(0, 3, (batch_size,))
            wl_map = {0: 635e-9, 1: 532e-9, 2: 450e-9}
            wl_tensor = torch.tensor([wl_map[w.item()] for w in wavelengths])
            
            polarizations = torch.randn(batch_size, 3)
            polarizations = polarizations / (torch.norm(polarizations, dim=1, keepdim=True) + 1e-8)
            
            # Get oracle targets
            targets = []
            for i in range(batch_size):
                wp = WavePacket3D(
                    position=positions[i].numpy(),
                    direction=directions[i].numpy(),
                    wavelength=wl_tensor[i].item(),
                    polarization=polarizations[i].numpy()
                )
                result = self.oracle.query_simple(wp)
                
                if result['hit']:
                    # BUILD TRAINING TARGET (12D output):
                    # ==========================================
                    # HOPFIELD TARGET (Internal Wormhole Path):
                    #   - Input:  Entry state (where ray enters object)
                    #   - Learns: Internal path through object material
                    #   - Output: result['next_pos'] (where ray exits object)
                    #   - This is the "potato wormhole" - complex internal
                    #     refraction/scattering compressed into associative memory
                    #   - NOT ray tracing! Oracle does surface intersection,
                    #     Hopfield learns what happens INSIDE the object
                    #
                    # SIREN TARGET (Exit Physics):
                    #   - Input:  Same entry state
                    #   - Learns: Physics at wormhole exit point
                    #   - Output: result['next_dir']   (exit direction)
                    #            result['spread_omega'] (exit spread)
                    #            result['polarization'] (exit polarization)
                    #            result['opl']         (path length through object)
                    #            result['fresnel']     (exit amplitude)
                    # ==========================================
                    
                    target = torch.cat([
                        torch.tensor(result['next_pos']),      # [0:3]   Hopfield output
                        torch.tensor(result['next_dir']),      # [3:6]   SIREN output
                        torch.tensor([result['spread_omega']]),# [6]     SIREN output
                        torch.tensor(result['polarization']),  # [7:10]  SIREN output
                        torch.tensor([result['opl']]),         # [10]    SIREN output
                        torch.tensor([result['fresnel']])      # [11]    SIREN output
                    ])
                    targets.append(target)
            
            if len(targets) < batch_size // 2:
                continue
            
            # Normalize targets per wavelength
            target_batch = torch.stack(targets)
            wl_subset = wavelengths[:len(targets)]
            
            for wl_idx in [0, 1, 2]:
                mask = wl_subset == wl_idx
                if mask.sum() > 0:
                    wl_amplitudes = target_batch[mask, -1]
                    current_max = wl_amplitudes.max().item()
                    wl_nm = int(list(wl_map.values())[wl_idx] * 1e9)
                    if max_by_wl[wl_nm] is None:
                        max_by_wl[wl_nm] = current_max
                    else:
                        max_by_wl[wl_nm] = max(max_by_wl[wl_nm], current_max)
            
            # Normalize
            for i, wl_idx in enumerate(wl_subset):
                wl_nm = int(list(wl_map.values())[wl_idx] * 1e9)
                if max_by_wl[wl_nm] is not None and max_by_wl[wl_nm] > 1e-8:
                    target_batch[i, -1] = target_batch[i, -1] / max_by_wl[wl_nm]
            
            # Forward pass
            # MODEL INPUT (10D):
            # ==========================================
            # For BOTH Hopfield and SIREN:
            #   [0:3]   positions    - input ray origin
            #   [3:6]   directions   - input ray direction  
            #   [6]     wavelength   - light wavelength
            #   [7:10]  polarization - input polarization state
            # ==========================================
            input_batch = torch.cat([
                positions[:len(targets)],
                directions[:len(targets)],
                wl_tensor[:len(targets)].unsqueeze(1),
                polarizations[:len(targets)]
            ], dim=1).to(self.device)
            
            # MODEL OUTPUT (12D):
            # ==========================================
            # From Hopfield-SIREN hybrid:
            #   [0:3]   next_pos     - Hopfield: where ray hits
            #   [3:6]   next_dir     - SIREN: reflection direction
            #   [6]     spread_omega - SIREN: angular spread
            #   [7:10]  polarization - SIREN: output polarization
            #   [10]    opl          - SIREN: optical path length
            #   [11]    amplitude    - SIREN: Fresnel reflectance
            # ==========================================
            pred_batch = self.model(input_batch)
            target_batch = target_batch.to(self.device)
            
            # Loss
            loss = torch.nn.functional.mse_loss(pred_batch, target_batch)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
            self.last_loss = loss.item()
            self.training_losses.append(self.last_loss)
            
            # Print progress
            if epoch % 10 == 0:
                print(f"Epoch {self.current_epoch}: Loss = {self.last_loss:.6f}")
            
            # Update visualization every 50 epochs
            if (epoch + 1) % 50 == 0 and hasattr(self, 'fig'):
                self.model.eval()
                with torch.no_grad():
                    print(f"\n🔄 Updating visualization at epoch {self.current_epoch}...")
                    self.update_plot()
                    plt.pause(0.1)
                self.model.train()
        
        # Final update
        if hasattr(self, 'fig'):
            self.model.eval()
            with torch.no_grad():
                print(f"\n🔄 Final visualization update...")
                self.update_plot()
                plt.pause(0.1)
        
        # Save checkpoint
        self.model.eval()
        checkpoint_path = f"checkpoint_epoch_{self.current_epoch}.pt"
        torch.save({
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': self.last_loss,
            'max_by_wl': max_by_wl
        }, checkpoint_path)
        
        print(f"\n✅ Training complete! Saved {checkpoint_path}")
        print(f"Final loss: {self.last_loss:.6f}")
        print(f"\nWhat was trained:")
        print(f"  • Hopfield: Entry state → Internal wormhole → Exit position")
        print(f"  • SIREN: Entry state → Exit physics (dir, wave params)")
        print(f"  • End-to-end: 10D entry → 12D exit via MSE loss")
        
        if hasattr(self, 'fig'):
            self.update_plot()
    
    def generate_bundle_rays(self):
        """Generate a bundle of rays around the central direction."""
        central_dir = np.array(self.direction, dtype=np.float32)
        central_dir = central_dir / (np.linalg.norm(central_dir) + 1e-8)
        
        if self.bundle_rays <= 1:
            return [central_dir]
        
        # Find perpendicular vectors to create a cone
        # Choose arbitrary perpendicular vector
        if abs(central_dir[0]) < 0.9:
            perp1 = np.cross(central_dir, np.array([1, 0, 0]))
        else:
            perp1 = np.cross(central_dir, np.array([0, 1, 0]))
        perp1 = perp1 / (np.linalg.norm(perp1) + 1e-8)
        
        perp2 = np.cross(central_dir, perp1)
        perp2 = perp2 / (np.linalg.norm(perp2) + 1e-8)
        
        # Generate rays in a cone pattern
        rays = [central_dir]
        
        # Distribute remaining rays in circles around central direction
        num_circles = int(np.sqrt(self.bundle_rays - 1)) + 1
        for circle_idx in range(1, num_circles + 1):
            radius_fraction = circle_idx / num_circles
            angle_spread = self.bundle_radius * radius_fraction
            
            rays_in_circle = max(1, int(2 * np.pi * circle_idx))
            for i in range(rays_in_circle):
                if len(rays) >= self.bundle_rays:
                    break
                
                theta = 2 * np.pi * i / rays_in_circle
                
                # Offset direction in cone
                offset = np.sin(angle_spread) * (np.cos(theta) * perp1 + np.sin(theta) * perp2)
                direction = central_dir * np.cos(angle_spread) + offset
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                
                rays.append(direction)
                
                if len(rays) >= self.bundle_rays:
                    break
        
        return rays[:self.bundle_rays]
    
    def query_oracle(self):
        """Query physics oracle using simple ray-sphere intersection."""
        # Convert to numpy first
        pos_np = np.array(self.pos, dtype=np.float32)
        direction_np = np.array(self.direction, dtype=np.float32)
        direction_np = direction_np / (np.linalg.norm(direction_np) + 1e-8)
        
        # Manual ray-sphere intersection for blue and red balls
        # This avoids the composite primitive tensor shape issues
        
        def ray_sphere_intersect(ray_origin, ray_dir, sphere_center, sphere_radius):
            """Simple ray-sphere intersection."""
            oc = ray_origin - sphere_center
            a = np.dot(ray_dir, ray_dir)
            b = 2.0 * np.dot(oc, ray_dir)
            c = np.dot(oc, oc) - sphere_radius**2
            discriminant = b**2 - 4*a*c
            
            if discriminant < 0:
                return None, None
            
            t = (-b - np.sqrt(discriminant)) / (2.0*a)
            if t < 0:
                t = (-b + np.sqrt(discriminant)) / (2.0*a)
                if t < 0:
                    return None, None
            
            hit_pos = ray_origin + t * ray_dir
            normal = (hit_pos - sphere_center) / sphere_radius
            return t, (hit_pos, normal)
        
        # Check blue sphere
        blue_center = np.array([-0.06, 0.04, 0.0])
        t_blue, blue_hit = ray_sphere_intersect(pos_np, direction_np, blue_center, 0.04)
        
        # Check red sphere
        red_center = np.array([0.06, 0.04, 0.0])
        t_red, red_hit = ray_sphere_intersect(pos_np, direction_np, red_center, 0.04)
        
        # Find closest hit
        hit_pos = None
        normal = None
        hit_distance = float('inf')
        
        if t_blue is not None and t_blue < hit_distance:
            hit_distance = t_blue
            hit_pos, normal = blue_hit
        
        if t_red is not None and t_red < hit_distance:
            hit_distance = t_red
            hit_pos, normal = red_hit
        
        if hit_pos is None:
            # No hit
            return {
                'hit': False,
                'next_pos': pos_np,
                'next_dir': direction_np,
                'fresnel': 0.0,
                'opl': 0.0
            }
        
        # Simple reflection (Fresnel coefficient approximation for glass IOR=1.5)
        # Angle between incident and normal
        cos_theta_i = -np.dot(direction_np, normal)
        cos_theta_i = np.clip(cos_theta_i, -1, 1)
        
        # Reflection direction
        reflect_dir = direction_np + 2 * cos_theta_i * normal
        reflect_dir = reflect_dir / (np.linalg.norm(reflect_dir) + 1e-8)
        
        # Approximate Fresnel for unpolarized light at glass interface (IOR=1.5)
        n1, n2 = 1.0, 1.5  # air to glass
        sin_theta_i = np.sqrt(1 - cos_theta_i**2)
        sin_theta_t = (n1/n2) * sin_theta_i
        
        if sin_theta_t > 1.0:
            # Total internal reflection
            fresnel = 1.0
        else:
            cos_theta_t = np.sqrt(1 - sin_theta_t**2)
            
            # Fresnel equations (average of s and p polarization)
            rs = abs((n1*cos_theta_i - n2*cos_theta_t) / (n1*cos_theta_i + n2*cos_theta_t))**2
            rp = abs((n1*cos_theta_t - n2*cos_theta_i) / (n1*cos_theta_t + n2*cos_theta_i))**2
            fresnel = (rs + rp) / 2.0
        
        # Optical path length (just the distance traveled)
        opl = hit_distance
        
        return {
            'hit': True,
            'next_pos': hit_pos,
            'next_dir': reflect_dir,
            'fresnel': fresnel,
            'opl': opl
        }
    
    def query_model(self):
        """Query trained model if loaded.
        
        EVALUATION QUERY:
        ==========================================
        Input (10D) - Entry state into object:
          - self.pos:         [3D] entry position on surface
          - self.direction:   [3D] entry direction
          - self.wavelength:  [1D] wavelength (nm)
          - self.polarization:[3D] entry polarization
        
        Output (12D) - Exit state from object:
          [0:3]  exit_pos  - HOPFIELD: where ray exits (wormhole)
          [3:6]  exit_dir  - SIREN: exit direction
          [6]    omega     - SIREN: exit angular spread
          [7:10] pol       - SIREN: exit polarization
          [10]   opl       - SIREN: optical path length INSIDE object
          [11]   amplitude - SIREN: exit amplitude
        ==========================================
        """
        if self.model is None:
            return None
        
        # Convert to numpy first
        pos_np = np.array(self.pos, dtype=np.float32).reshape(1, 3)
        pos = torch.from_numpy(pos_np).to(self.device)
        
        direction_np = np.array(self.direction, dtype=np.float32)
        direction_np = direction_np / (np.linalg.norm(direction_np) + 1e-8)
        direction = torch.from_numpy(direction_np.reshape(1, 3)).to(self.device)
        
        wavelength = torch.tensor([[self.wavelength_nm * 1e-9]], dtype=torch.float32, device=self.device)
        
        polarization_np = np.array(self.polarization, dtype=np.float32)
        polarization_np = polarization_np / (np.linalg.norm(polarization_np) + 1e-8)
        polarization = torch.from_numpy(polarization_np.reshape(1, 3)).to(self.device)
        
        with torch.no_grad():
            pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp = self.model(
                positions=pos,
                directions=direction,
                wavelengths=wavelength,
                polarizations=polarization,
                return_attn=False
            )
        
        return {
            'next_pos': pred_origins[0].cpu().numpy(),
            'next_dir': pred_dirs[0].cpu().numpy(),
            'amplitude': pred_amp[0].cpu().numpy()[0],
            'opl': pred_opl[0].cpu().numpy()[0]
        }
    
    def update_plot(self, event=None):
        """Update the 3D visualization."""
        self.ax.clear()
        
        # Draw scene
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        
        # Blue sphere
        x = 0.04 * np.cos(u) * np.sin(v) - 0.06
        y = 0.04 * np.sin(u) * np.sin(v) + 0.04
        z = 0.04 * np.cos(v)
        self.ax.plot_surface(x, y, z, color='blue', alpha=0.3)
        
        # Red sphere
        x = 0.04 * np.cos(u) * np.sin(v) + 0.06
        y = 0.04 * np.sin(u) * np.sin(v) + 0.04
        z = 0.04 * np.cos(v)
        self.ax.plot_surface(x, y, z, color='red', alpha=0.3)
        
        # Ground plane
        xx, zz = np.meshgrid([-0.15, 0.15], [-0.15, 0.15])
        yy = np.zeros_like(xx)
        self.ax.plot_surface(xx, yy, zz, color='gray', alpha=0.2)
        
        pos = np.array(self.pos)
        wl_colors = {635: 'red', 532: 'green', 450: 'blue'}
        ray_color = wl_colors.get(self.wavelength_nm, 'yellow')
        
        # Generate bundle of rays
        bundle_directions = self.generate_bundle_rays()
        
        print(f"\n{'='*60}")
        print(f"Tracing Bundle: {len(bundle_directions)} rays (λ={self.wavelength_nm}nm)")
        print(f"Bundle spread: {np.degrees(self.bundle_radius):.2f}°")
        print(f"{'='*60}")
        
        oracle_hits = 0
        model_hits = 0
        pos_errors = []  # Hopfield errors (position mapping)
        angle_errors = []  # SIREN errors (direction)
        amp_errors = []  # SIREN errors (wave parameters)
        hopfield_errors = []  # Position-only errors
        siren_errors = []  # Direction + wave parameter errors
        
        # Trace each ray in bundle
        for ray_idx, direction in enumerate(bundle_directions):
            # Make direction current for oracle query
            original_dir = self.direction.copy()
            self.direction = direction.tolist()
            
            # Input ray
            end = pos + direction * 0.15
            alpha = 1.0 if ray_idx == 0 else 0.3  # Highlight central ray
            linewidth = 3 if ray_idx == 0 else 1
            
            self.ax.plot([pos[0], end[0]], [pos[1], end[1]], [pos[2], end[2]], 
                         color=ray_color, linewidth=linewidth, alpha=alpha,
                         label='Input Bundle' if ray_idx == 0 else '')
            
            # Oracle output
            try:
                oracle_result = self.query_oracle()
                
                if oracle_result['hit']:
                    oracle_hits += 1
                    next_pos = oracle_result['next_pos']
                    next_dir = oracle_result['next_dir']
                    end_oracle = next_pos + next_dir * 0.15
                    
                    self.ax.plot([next_pos[0], end_oracle[0]], 
                                [next_pos[1], end_oracle[1]], 
                                [next_pos[2], end_oracle[2]], 
                                color='gold', linewidth=linewidth, linestyle='--', alpha=alpha,
                                label='Oracle' if ray_idx == 0 else '')
                    
                    # Print details for central ray only
                    if ray_idx == 0:
                        print(f"\nCentral Ray Oracle:")
                        print(f"  Hit Position: {next_pos}")
                        print(f"  Output Direction: {next_dir}")
                        print(f"  Fresnel: {oracle_result['fresnel']:.4f}")
                        print(f"  OPL: {oracle_result['opl']:.6f} m")
                    
                    # Model output
                    try:
                        model_result = self.query_model()
                        if model_result is not None:
                            model_hits += 1
                            next_pos_m = model_result['next_pos']
                            next_dir_m = model_result['next_dir']
                            end_model = next_pos_m + next_dir_m * 0.15
                            
                            # Use magenta/purple for model to distinguish from oracle gold
                            self.ax.plot([next_pos_m[0], end_model[0]], 
                                        [next_pos_m[1], end_model[1]], 
                                        [next_pos_m[2], end_model[2]], 
                                        color='magenta', linewidth=linewidth, alpha=alpha,
                                        label='Model (Hopfield-SIREN)' if ray_idx == 0 else '')
                            
                            # Compute errors for all rays
                            # ==========================================
                            # ERROR BREAKDOWN:
                            # 
                            # HOPFIELD ERROR (Internal Path / Wormhole):
                            #   Compare: oracle exit_pos vs model exit_pos
                            #   Metric:  Euclidean distance in meters
                            #   Tests:   "Did Hopfield learn the internal path?"
                            #   Note:    This is NOT ray tracing error!
                            #            It's the wormhole exit point error
                            # ==========================================
                            pos_error = np.linalg.norm(next_pos - next_pos_m)
                            hopfield_errors.append(pos_error)
                            
                            # ==========================================
                            # SIREN ERRORS (Exit Physics):
                            #   Compare: oracle exit_dir vs model exit_dir
                            #   Metric:  Angular error in degrees
                            #   Tests:   "Did SIREN learn exit direction/wave params?"
                            # ==========================================
                            cos_angle = np.clip(np.dot(next_dir, next_dir_m), -1, 1)
                            angle_error = np.arccos(cos_angle) * 180 / np.pi
                            
                            # ==========================================
                            # SIREN WAVE PARAMETER ERROR:
                            #   Compare: oracle fresnel vs model amplitude
                            #   Metric:  Absolute difference [0-1]
                            #   Tests:   Did SIREN learn light intensity?
                            # ==========================================
                            amp_error = abs(oracle_result['fresnel'] - model_result['amplitude'])
                            
                            # Combined SIREN error (direction + amplitude)
                            siren_error = angle_error + amp_error * 100  # Scale amplitude to degrees
                            siren_errors.append(siren_error)
                            
                            pos_errors.append(pos_error)
                            angle_errors.append(angle_error)
                            amp_errors.append(amp_error)
                            
                            # Print details for central ray
                            if ray_idx == 0:
                                print(f"\nCentral Ray Model vs Oracle:")
                                print(f"  Hopfield (Position):")
                                print(f"    Error: {pos_error*1000:.2f} mm")
                                print(f"  SIREN (Direction + Wave):")
                                print(f"    Angular error: {angle_error:.3f}°")
                                print(f"    Amplitude error: {amp_error:.4f}")
                                
                                if pos_error < 0.001 and angle_error < 1.0:
                                    print(f"  ✅ Both components excellent!")
                                elif pos_error < 0.01 and angle_error < 5.0:
                                    print(f"  ⚠️ Both components good")
                                elif pos_error < 0.01:
                                    print(f"  ⚠️ Hopfield good, SIREN needs work")
                                elif angle_error < 5.0:
                                    print(f"  ⚠️ SIREN good, Hopfield needs work")
                                else:
                                    print(f"  ❌ Both need more training")
                    except Exception as e:
                        if ray_idx == 0:
                            print(f"\n⚠️ Model query failed: {e}")
            
            except Exception as e:
                if ray_idx == 0:
                    print(f"\n❌ Oracle query failed: {e}")
            
            # Restore original direction
            self.direction = original_dir
        
        print(f"\nBundle Statistics:")
        print(f"  Oracle hits: {oracle_hits}/{len(bundle_directions)}")
        if self.model is not None:
            print(f"  Model hits: {model_hits}/{len(bundle_directions)}")
        
        # Update info panel with statistics
        self.ax_info.clear()
        self.ax_info.axis('off')
        
        info_text = f"""SCENE QUERY RESULTS
{'='*40}

Wavelength: {self.wavelength_nm} nm
Bundle: {len(bundle_directions)} rays
Spread: {np.degrees(self.bundle_radius):.2f}°

Input Position:
  X: {pos[0]:.4f} m
  Y: {pos[1]:.4f} m  
  Z: {pos[2]:.4f} m

Input Direction:
  X: {direction[0]:.4f}
  Y: {direction[1]:.4f}
  Z: {direction[2]:.4f}

Bundle Statistics:
  Oracle hits: {oracle_hits}/{len(bundle_directions)}"""
        
        if self.model is not None:
            info_text += f"\n  Model hits: {model_hits}/{len(bundle_directions)}"
            
            if len(pos_errors) > 0:
                # Hopfield statistics (position mapping)
                avg_hopfield = np.mean(hopfield_errors) * 1000
                max_hopfield = np.max(hopfield_errors) * 1000
                
                # SIREN statistics (direction + wave)
                avg_siren_angle = np.mean(angle_errors)
                max_siren_angle = np.max(angle_errors)
                avg_siren_amp = np.mean(amp_errors)
                
                info_text += f"""\n
Hopfield Component (Wormhole):
  Exit pos error (avg): {avg_hopfield:.3f} mm
  Exit pos error (max): {max_hopfield:.3f} mm
  Status: """
                
                if avg_hopfield < 1.0:
                    info_text += "✅ Excellent"
                elif avg_hopfield < 10.0:
                    info_text += "⚠️  Good"
                else:
                    info_text += "❌ Needs work"
                
                info_text += f"""\n
SIREN Component (Exit Physics):
  Angle (avg): {avg_siren_angle:.3f}°
  Angle (max): {max_siren_angle:.3f}°
  Amplitude (avg): {avg_siren_amp:.4f}
  Status: """
                
                if avg_siren_angle < 1.0:
                    info_text += "✅ Excellent"
                elif avg_siren_angle < 5.0:
                    info_text += "⚠️  Good"
                else:
                    info_text += "❌ Needs work"
        else:
            info_text += "\n\n(No model loaded)"
        
        self.ax_info.text(0.05, 0.95, info_text, transform=self.ax_info.transAxes,
                         fontsize=9, verticalalignment='top', family='monospace',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')
        self.ax.set_xlim([-0.15, 0.15])
        self.ax.set_ylim([-0.05, 0.15])
        self.ax.set_zlim([-0.1, 0.1])
        self.ax.legend(loc='upper left', fontsize=9)
        
        title = f'Bundle Trace: {len(bundle_directions)} rays (λ={self.wavelength_nm}nm)'
        if self.model is not None and len(pos_errors) > 0:
            avg_hopfield = np.mean(hopfield_errors) * 1000
            avg_siren = np.mean(angle_errors)
            title += f' | H:{avg_hopfield:.1f}mm S:{avg_siren:.1f}°'
        self.ax.set_title(title)
        
        plt.draw()
    
    def setup_ui(self):
        """Setup matplotlib interface."""
        self.fig = plt.figure(figsize=(16, 10))
        
        # Create subplot with better proportions
        self.ax = self.fig.add_subplot(121, projection='3d')
        
        # Info panel on right
        self.ax_info = self.fig.add_subplot(122)
        self.ax_info.axis('off')
        
        # Make room for controls
        self.fig.subplots_adjust(left=0.05, bottom=0.30, right=0.95, top=0.95, wspace=0.3)
        
        # Position sliders
        ax_pos_x = self.fig.add_axes([0.10, 0.22, 0.35, 0.02])
        ax_pos_y = self.fig.add_axes([0.10, 0.19, 0.35, 0.02])
        ax_pos_z = self.fig.add_axes([0.10, 0.16, 0.35, 0.02])
        
        self.slider_pos_x = Slider(ax_pos_x, 'Pos X', -0.1, 0.1, valinit=self.pos[0])
        self.slider_pos_y = Slider(ax_pos_y, 'Pos Y', -0.05, 0.15, valinit=self.pos[1])
        self.slider_pos_z = Slider(ax_pos_z, 'Pos Z', -0.1, 0.1, valinit=self.pos[2])
        
        # Direction sliders
        ax_dir_x = self.fig.add_axes([0.10, 0.11, 0.35, 0.02])
        ax_dir_y = self.fig.add_axes([0.10, 0.08, 0.35, 0.02])
        ax_dir_z = self.fig.add_axes([0.10, 0.05, 0.35, 0.02])
        
        self.slider_dir_x = Slider(ax_dir_x, 'Dir X', -1.0, 1.0, valinit=self.direction[0])
        self.slider_dir_y = Slider(ax_dir_y, 'Dir Y', -1.0, 1.0, valinit=self.direction[1])
        self.slider_dir_z = Slider(ax_dir_z, 'Dir Z', -1.0, 1.0, valinit=self.direction[2])
        
        # Bundle control sliders
        ax_bundle_rays = self.fig.add_axes([0.55, 0.22, 0.35, 0.02])
        ax_bundle_radius = self.fig.add_axes([0.55, 0.19, 0.35, 0.02])
        
        self.slider_bundle_rays = Slider(ax_bundle_rays, 'Bundle Rays', 1, 50, valinit=self.bundle_rays, valstep=1)
        self.slider_bundle_radius = Slider(ax_bundle_radius, 'Spread (deg)', 0.1, 10.0, valinit=np.degrees(self.bundle_radius))
        
        # Wavelength radio buttons
        ax_wl = self.fig.add_axes([0.55, 0.11, 0.15, 0.06])
        self.radio_wl = RadioButtons(ax_wl, ('635 (Red)', '532 (Green)', '450 (Blue)'))
        
        # Control buttons
        ax_button_refresh = self.fig.add_axes([0.55, 0.05, 0.08, 0.04])
        self.button_refresh = Button(ax_button_refresh, 'Refresh')
        self.button_refresh.on_clicked(self.update_plot)
        
        ax_button_reset = self.fig.add_axes([0.64, 0.05, 0.08, 0.04])
        self.button_reset = Button(ax_button_reset, 'Reset View')
        self.button_reset.on_clicked(self.reset_view)
        
        ax_button_auto = self.fig.add_axes([0.73, 0.05, 0.08, 0.04])
        self.button_auto = Button(ax_button_auto, 'Auto: ON')
        self.button_auto.on_clicked(self.toggle_auto_update)
        
        ax_button_train = self.fig.add_axes([0.82, 0.05, 0.11, 0.04])
        self.button_train = Button(ax_button_train, 'Train', color='lightgreen')
        self.button_train.on_clicked(self.start_training)
        
        # Connect sliders
        def update_pos_x(val):
            self.pos[0] = val
        def update_pos_y(val):
            self.pos[1] = val
        def update_pos_z(val):
            self.pos[2] = val
        def update_dir_x(val):
            self.direction[0] = val
        def update_dir_y(val):
            self.direction[1] = val
        def update_dir_z(val):
            self.direction[2] = val
        def update_wl(label):
            self.wavelength_nm = int(label.split()[0])
        def update_bundle_rays(val):
            self.bundle_rays = int(val)
        def update_bundle_radius(val):
            self.bundle_radius = np.radians(val)
        
        def slider_changed(val):
            if self.auto_update:
                self.update_plot()
        
        self.slider_pos_x.on_changed(lambda val: (update_pos_x(val), slider_changed(val)))
        self.slider_pos_y.on_changed(lambda val: (update_pos_y(val), slider_changed(val)))
        self.slider_pos_z.on_changed(lambda val: (update_pos_z(val), slider_changed(val)))
        self.slider_dir_x.on_changed(lambda val: (update_dir_x(val), slider_changed(val)))
        self.slider_dir_y.on_changed(lambda val: (update_dir_y(val), slider_changed(val)))
        self.slider_dir_z.on_changed(lambda val: (update_dir_z(val), slider_changed(val)))
        self.slider_bundle_rays.on_changed(lambda val: (update_bundle_rays(val), slider_changed(val)))
        self.slider_bundle_radius.on_changed(lambda val: (update_bundle_radius(val), slider_changed(val)))
        self.radio_wl.on_clicked(lambda label: (update_wl(label), self.update_plot() if self.auto_update else None))
        
        # Enable mouse interaction on 3D plot
        self.ax.mouse_init()
        
        # Add keyboard shortcuts
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        # Initial plot
        self.update_plot()
    
    def reset_view(self, event=None):
        """Reset camera to default view."""
        self.ax.view_init(elev=20, azim=45)
        plt.draw()
    
    def toggle_auto_update(self, event=None):
        """Toggle auto-update mode."""
        self.auto_update = not self.auto_update
        self.button_auto.label.set_text(f'Auto: {"ON" if self.auto_update else "OFF"}')
        if self.auto_update:
            self.update_plot()
        plt.draw()
    
    def start_training(self, event=None):
        """Start or stop training process."""
        if self.training_active:
            # Stop training
            self.training_active = False
            self.button_train.label.set_text('Train')
            self.button_train.color = 'lightgreen'
            print("\n⏸️ Training stopped by user")
        else:
            # Start training
            self.training_active = True
            self.button_train.label.set_text('Stop')
            self.button_train.color = 'lightcoral'
            plt.draw()
            
            # Run training in separate thread
            import threading
            threading.Thread(target=self._train_worker, daemon=True).start()
    
    def _train_worker(self):
        """Training worker thread - runs continuously until stopped."""
        try:
            while self.training_active:
                self.train_model(num_epochs=50)
                if self.training_active:
                    print(f"\n{'='*60}")
                    print(f"Completed 50 epochs. Total: {self.current_epoch} epochs")
                    print(f"Click 'Stop' to pause, or wait for next batch...")
                    print(f"{'='*60}\n")
        except Exception as e:
            print(f"\n❌ Training error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.training_active = False
            if hasattr(self, 'button_train'):
                self.button_train.label.set_text('Train')
                self.button_train.color = 'lightgreen'
                plt.draw()
    
    def on_key_press(self, event):
        """Handle keyboard shortcuts."""
        if event.key == 'r':
            self.reset_view()
        elif event.key == 'a':
            self.toggle_auto_update()
        elif event.key == ' ':  # spacebar
            self.update_plot()
        elif event.key == '+' or event.key == '=':
            self.bundle_rays = min(50, self.bundle_rays + 5)
            self.slider_bundle_rays.set_val(self.bundle_rays)
        elif event.key == '-':
            self.bundle_rays = max(1, self.bundle_rays - 5)
            self.slider_bundle_rays.set_val(self.bundle_rays)
        elif event.key == '1':
            self.radio_wl.set_active(0)  # Red
        elif event.key == '2':
            self.radio_wl.set_active(1)  # Green
        elif event.key == '3':
            self.radio_wl.set_active(2)  # Blue
    
    def run(self):
        """Show the interface."""
        print("\n💡 Mouse Controls:")
        print("   • Click and drag to rotate the scene")
        print("   • Mouse wheel to zoom in/out")
        print("\n⌨️  Keyboard Shortcuts:")
        print("   • [Space] - Refresh scene")
        print("   • [R] - Reset camera view")
        print("   • [A] - Toggle auto-update")
        print("   • [+/-] - Increase/decrease bundle rays")
        print("   • [1/2/3] - Switch wavelength (Red/Green/Blue)")
        print("\n🎛️  Interface:")
        print("   • Auto-update refreshes scene as you move sliders")
        print("   • Turn off auto-update for faster slider adjustments")
        print("\n🧬 Model Comparison:")
        print("   • Oracle (gold dashed) = Ground truth physics")
        print("   • Model (magenta solid) = Hopfield-SIREN prediction")
        print("\n📊 Error Tracking:")
        print("   • Hopfield Error = Internal wormhole path (entry→exit)")
        print("   • SIREN Error = Exit physics (direction, amplitude)")
        print("   • Oracle does ray-to-surface, Hopfield = INSIDE object\n")
        plt.show()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Hopfield-SIREN Hologram Debugger & Trainer")
    print("="*60)
    print("\nArchitecture:")
    print("  Input (10D): entry_pos, entry_dir, wavelength, polarization")
    print("  • Hopfield → Internal path (wormhole through object)")
    print("  • SIREN → Exit physics (direction, wave params)")
    print("  • Ray-to-surface done by oracle, Hopfield = INSIDE object")
    print("  Output (12D): exit_pos, exit_dir, spread, pol, opl, amplitude")
    print("\nVisualization Colors:")
    print("  🔴 Red/Green/Blue - Input ray bundle")
    print("  🟡 Gold (dashed)  - Oracle physics output")
    print("  🟣 Magenta (solid) - Model prediction")
    print("\nWorkflow:")
    print("  1. Click 'Train' to start continuous training")
    print("  2. Model updates visualization every 50 epochs")
    print("  3. Click 'Stop' to pause training")
    print("  4. Adjust sliders to test different scenarios")
    print("  5. Click 'Train' again to resume")
    print("="*60)
    
    debugger = SimpleDebugger()
    
    # Optional: Auto-load latest checkpoint if it exists
    import glob
    checkpoints = glob.glob('checkpoint_epoch_*.pt')
    if checkpoints:
        latest = max(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        print(f"\n🔍 Found checkpoint: {latest}")
        response = input("Load it? [Y/n]: ").strip().lower()
        if response != 'n':
            debugger.load_checkpoint(latest)
    
    debugger.setup_ui()
    debugger.run()

