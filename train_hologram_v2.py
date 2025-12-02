import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import json
import time

# Add project root to path
sys.path.insert(0, os.getcwd())

from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D
from src.primitives.composite import CompositePrimitive
from src.primitives.csg_training_oracle import CSGTrainingOracle, RigidPose
from src.manifold_engine.core.data_structures import WavePacket3D
from src.manifold_engine.rendering.renderer import Camera
from src.physics.dyadic_greens import DyadicGreensSolver
from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D

# --- 1. Define the Holographic Field Network ---

class HolographicField(nn.Module):
    """
    Hopfield-SIREN Hybrid for learning interference patterns.
    
    Architecture:
    - SIREN Trunk (Encoder): 10D input → latent space
    - Hopfield Layer: Associative memory for multi-modal routing
    - SIREN Head (Decoder): latent → 12D output
    
    Input: (x, y, z, dir_x, dir_y, dir_z, wavelength, pol_x, pol_y, pol_z) - 10D
    Output: Intensity extracted from 12D wave state (origins, dirs, omega, pol, opl, amp)
    """
    def __init__(self, hidden_dim=256, num_patterns=1024, omega_0=30.0):
        super().__init__()
        self.model = HopfieldRayTransfer3D(
            hidden_dim=hidden_dim,
            num_layers_trunk=4,
            num_layers_head=3,
            num_patterns=num_patterns,
            omega_0=omega_0
        )
        
    def forward(self, pos, view_dir, wavelength, polarization=None):
        """
        Forward pass through Hopfield-SIREN hybrid.
        
        Returns intensity (amplitude) from 12D output.
        """
        if polarization is None:
            polarization = torch.zeros_like(pos)
            
        # Forward through hybrid model
        pred_origins, pred_dirs, pred_omega, pred_pol, pred_opl, pred_amp = self.model(
            positions=pos,
            directions=view_dir,
            wavelengths=wavelength,
            polarizations=polarization,
            return_attn=False
        )
        
        # Extract intensity from amplitude (already sigmoid-bounded [0,1])
        return pred_amp

# --- 2. Scene Setup (Apple Scale) ---

class HologramTrainer:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.setup_scene()
        self.model = HolographicField(
            hidden_dim=256,
            num_patterns=1024,
            omega_0=30.0
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        print(f"Model: Hopfield-SIREN Hybrid (256 hidden, 1024 patterns)")
        
    def setup_scene(self):
        # Apple scale: Radius ~4cm (0.04m)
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
        
        # Light Setup
        self.light_pos = torch.tensor([0.2, 0.5, 0.2])
        
        # Camera Setup (for validation view)
        self.camera = Camera(
            position=torch.tensor([0.0, 0.15, 0.4]),
            look_at=torch.tensor([0.0, 0.04, 0.0]),
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=40.0, aspect_ratio=1.0
        )
        
        # Pre-compute Supply (Virtual Sources) once per wavelength?
        # No, let's do it on the fly or cache it.
        # For training, we assume static light, so we can pre-compute Supply.
        self.supply_cache = {}
        
        # Compute per-wavelength normalization factors
        # This preserves full [0,1] dynamic range for each color channel
        print("Computing per-wavelength normalization factors...")
        self.max_by_wl = {}
        wl_names = {635e-9: 'red', 532e-9: 'green', 450e-9: 'blue'}
        for wl in [635e-9, 532e-9, 450e-9]:
            r_pred, J = self.get_supply(wl)
            J_mag_sq = torch.sum(torch.abs(J)**2, dim=1)
            # Estimate max possible intensity (source at distance of 1 apple radius)
            max_I = torch.sum(J_mag_sq) / (4 * np.pi * 0.04**2)
            self.max_by_wl[wl] = max_I.item()
            print(f"  {wl_names[wl]}: max intensity = {max_I.item():.4e}")

    def get_supply(self, wavelength):
        """Get Virtual Sources (Supply) for a given wavelength."""
        wl_key = f"{wavelength:.2e}"
        if wl_key in self.supply_cache:
            return self.supply_cache[wl_key]
            
        print(f"  Computing Supply for lambda={wl_key}...")
        
        # Light Camera
        light_cam = Camera(
            position=self.light_pos,
            look_at=torch.tensor([0.0, 0.0, 0.0]),
            up=torch.tensor([0.0, 1.0, 0.0]),
            fov=60.0, aspect_ratio=1.0
        )
        
        # Resolution: 64x64 = 4096 sources
        l_w, l_h = 64, 64
        l_dirs = light_cam.get_ray_directions(l_w, l_h).reshape(-1, 3)
        l_orgs = light_cam.position.unsqueeze(0).expand(len(l_dirs), 3)
        
        # Polarization
        pol = torch.randn_like(l_dirs)
        pol = pol / torch.norm(pol, dim=1, keepdim=True)
        
        # Wavelength-dependent amplitude (Red=1.0, Green=0.7, Blue=0.4)
        # This gives the light source a color bias
        if wavelength > 6.0e-7: # Red
            amp = 1.0
        elif wavelength > 5.0e-7: # Green
            amp = 0.7
        else: # Blue
            amp = 0.4
        
        wp = WavePacket3D(
            origins=l_orgs,
            directions=l_dirs,
            spread_omega=torch.zeros(len(l_orgs), 1),
            wavelengths=torch.full((len(l_orgs), 1), wavelength), 
            optical_depth=torch.zeros(len(l_orgs), 1),
            phase=torch.zeros(len(l_orgs), 1),
            amplitude=torch.full((len(l_orgs), 1), amp),
            coherence_mask=torch.ones(len(l_orgs), 1),
            lumen_accum=torch.ones(len(l_orgs), 1),
            lumen_threshold=0.01,
            device=torch.device('cpu'), # Oracle runs on CPU for now
            polarization=pol
        )
        
        oracle = CSGTrainingOracle(root=self.scene, pose=RigidPose.identity(torch.device('cpu')), device=torch.device('cpu'))
        routing = oracle.query_manifold(wp, lod_budget=torch.ones(len(l_orgs)))
        
        valid_mask = routing.hit_mask.squeeze()
        r_pred = routing.next_position[valid_mask].to(self.device)
        
        pol_out = routing.next_polarization[valid_mask]
        if pol_out is None: pol_out = pol[valid_mask]
        pol_out = pol_out.to(self.device)
        
        amp_out = routing.fresnel_coeff[valid_mask].to(self.device)
        opl_out = routing.optical_path_length[valid_mask].to(self.device)
        
        k = 2 * np.pi / wavelength
        phase = k * opl_out
        J = amp_out * pol_out * torch.exp(1j * phase)
        
        self.supply_cache[wl_key] = (r_pred, J)
        return r_pred, J

    def generate_batch(self, batch_size=1024, wavelength=550e-9):
        """Generate a batch of (pos, dir, wl) -> intensity pairs using INCOHERENT summation."""
        
        # 1. Sample random pixels on screen (Demand)
        # We use the camera to generate valid rays that hit the surface
        width, height = 64, 64 # Virtual screen size for sampling
        
        # Random indices
        idx = torch.randperm(width * height)[:batch_size]
        
        ray_dirs = self.camera.get_ray_directions(width, height).reshape(-1, 3)[idx].to(self.device)
        ray_orgs = self.camera.position.unsqueeze(0).expand(batch_size, 3).to(self.device)
        
        # Intersect with scene to find surface points
        ray_dirs_cpu = ray_dirs.cpu()
        ray_orgs_cpu = ray_orgs.cpu()
        
        t_min = torch.full((batch_size,), float('inf'))
        hit_mask_final = torch.zeros((batch_size,), dtype=torch.bool)
        
        for prim in self.scene.primitives:
            res = prim.get_intervals(ray_orgs_cpu, ray_dirs_cpu)
            mask = res.hit_mask.squeeze()
            t = res.t_enter.squeeze()
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            if t.dim() == 0: t = t.unsqueeze(0)
            valid_hit = mask & (t > 0) & (t < t_min)
            t_min = torch.where(valid_hit, t, t_min)
            hit_mask_final = hit_mask_final | valid_hit
            
        # Filter hits
        hit_indices = torch.where(hit_mask_final)[0]
        if len(hit_indices) == 0:
            return None
            
        r_surf = ray_orgs[hit_indices] + ray_dirs[hit_indices] * t_min[hit_indices].unsqueeze(1).to(self.device)
        view_dirs = -ray_dirs[hit_indices] # View direction is opposite to ray
        
        # 2. Get Virtual Sources (Supply)
        r_pred, J = self.get_supply(wavelength)
        
        # 3. Compute INCOHERENT intensity (sum of |J|^2 / distance^2)
        # This is like summing light bulbs, not waves - clean geometry without speckle
        
        # Precompute source magnitudes |J|^2
        J_mag_sq = torch.sum(torch.abs(J)**2, dim=1) # [N_src]
        
        # Compute intensity via inverse square law
        target_intensity = torch.zeros(len(r_surf), 1, device=self.device)
        
        chunk_size = 512
        for i in range(0, len(r_surf), chunk_size):
            end = min(i + chunk_size, len(r_surf))
            r_obs_chunk = r_surf[i:end] # [Chunk, 3]
            
            # Distances [Chunk, N_src]
            dists = torch.cdist(r_obs_chunk, r_pred)
            
            # Inverse square law: 1 / (4pi * R)^2
            dists = torch.clamp(dists, min=1e-6)
            falloff = 1.0 / (4 * np.pi * dists)**2
            
            # Sum over sources: [Chunk, N_src] @ [N_src] -> [Chunk]
            I_chunk = torch.matmul(falloff, J_mag_sq)
            target_intensity[i:end, 0] = I_chunk
        
        # Normalize using per-wavelength max to preserve full [0,1] dynamic range
        target_intensity = target_intensity / self.max_by_wl[wavelength]
        
        # DEBUG
        if torch.rand(1).item() < 0.01:
             print(f"DEBUG: Target stats: min={target_intensity.min().item():.4f}, max={target_intensity.max().item():.4f}, mean={target_intensity.mean().item():.4f}")
        
        # Inputs: 10D (pos, dir, wavelength, polarization)
        wl_tensor = torch.full((len(hit_indices), 1), wavelength, device=self.device)
        # Default polarization (zeros for now, could be randomized)
        pol_tensor = torch.zeros_like(r_surf)
        
        return r_surf, view_dirs, wl_tensor, pol_tensor, target_intensity

    def train(self, epochs=1000):
        print(f"Starting training for {epochs} epochs...")
        
        loss_history = []
        wavelengths = [635e-9, 532e-9, 450e-9] # RGB
        wl_names = {635e-9: 'red', 532e-9: 'green', 450e-9: 'blue'}
        
        # Per-wavelength loss tracking
        loss_by_wl = {'red': [], 'green': [], 'blue': []}
        
        # Early stopping tracking
        best_loss = float('inf')
        epochs_without_improvement = 0
        patience = 50
        
        # Fixed validation points for wavelength discrimination test
        val_positions = None
        val_view_dirs = None
        
        start_time = time.time()
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            epoch_losses = {}
            epoch_pred_stats = {}
            epoch_target_stats = {}
            
            # Train on each wavelength
            for wl in wavelengths:
                batch = self.generate_batch(batch_size=512, wavelength=wl)
                if batch is None: continue
                
                pos, view, wl_in, pol, target = batch
                
                # Store validation points on first epoch
                if epoch == 0 and val_positions is None:
                    val_positions = pos[:100].clone()
                    val_view_dirs = view[:100].clone()
                    val_polarizations = pol[:100].clone()
                
                # Forward
                pred = self.model(pos, view, wl_in, pol)
                
                # Loss
                loss = torch.nn.functional.mse_loss(pred, target)
                
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient norm monitoring
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float('inf'))
                
                self.optimizer.step()
                
                # Track per-wavelength metrics
                color = wl_names[wl]
                total_loss += loss.item()
                epoch_losses[color] = loss.item()
                epoch_pred_stats[color] = {
                    'min': pred.min().item(),
                    'max': pred.max().item(),
                    'mean': pred.mean().item(),
                    'std': pred.std().item()
                }
                epoch_target_stats[color] = {
                    'min': target.min().item(),
                    'max': target.max().item(),
                    'mean': target.mean().item(),
                    'std': target.std().item()
                }
            
            avg_loss = total_loss / len(wavelengths)
            loss_history.append(avg_loss)
            
            # Store per-wavelength losses
            for color in ['red', 'green', 'blue']:
                if color in epoch_losses:
                    loss_by_wl[color].append(epoch_losses[color])
            
            # Dense logging every epoch
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f} | Grad: {grad_norm:.2e} | Time: {time.time()-start_time:.1f}s")
            
            # Per-wavelength statistics every 10 epochs
            if (epoch + 1) % 10 == 0:
                print(f"  Per-wavelength losses:")
                for color in ['red', 'green', 'blue']:
                    if color in epoch_losses:
                        print(f"    {color}: {epoch_losses[color]:.6f} | pred=[{epoch_pred_stats[color]['min']:.4f}, {epoch_pred_stats[color]['max']:.4f}] μ={epoch_pred_stats[color]['mean']:.4f} σ={epoch_pred_stats[color]['std']:.4f}")
                        print(f"           target=[{epoch_target_stats[color]['min']:.4f}, {epoch_target_stats[color]['max']:.4f}] μ={epoch_target_stats[color]['mean']:.4f} σ={epoch_target_stats[color]['std']:.4f}")
            
            # Wavelength discrimination test every 50 epochs
            if (epoch + 1) % 50 == 0 and val_positions is not None:
                self.model.eval()
                with torch.no_grad():
                    pred_by_wl = {}
                    for wl in wavelengths:
                        wl_tensor = torch.full((len(val_positions), 1), wl, device=self.device)
                        pred = self.model(val_positions, val_view_dirs, wl_tensor, val_polarizations)
                        pred_by_wl[wl_names[wl]] = pred.cpu().numpy().flatten()
                    
                    # Compute discrimination score: std(predictions) / std(targets)
                    pred_std = np.std([pred_by_wl['red'].mean(), pred_by_wl['green'].mean(), pred_by_wl['blue'].mean()])
                    # Expected target variance based on amplitude ratios (1.0, 0.7, 0.4)
                    target_std = np.std([1.0, 0.7, 0.4])
                    discrimination_score = pred_std / (target_std + 1e-8)
                    
                    print(f"  Wavelength Discrimination Test:")
                    print(f"    Red mean: {pred_by_wl['red'].mean():.4f}, Green mean: {pred_by_wl['green'].mean():.4f}, Blue mean: {pred_by_wl['blue'].mean():.4f}")
                    print(f"    Discrimination score: {discrimination_score:.4f} (>0.5=good, <0.1=mode collapse)")
                    
                    # Early stopping check for wavelength discrimination
                    if epoch >= 100 and discrimination_score < 0.1:
                        print(f"  WARNING: Wavelength discrimination failure detected! Score {discrimination_score:.4f} < 0.1")
                        print(f"  Network is outputting wavelength-agnostic predictions (mode collapse).")
                self.model.train()
            
            # Checkpointing every 50 epochs
            if (epoch + 1) % 50 == 0:
                checkpoint_path = f'checkpoint_epoch_{epoch+1}.pt'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'loss': avg_loss,
                    'loss_by_wl': loss_by_wl,
                    'loss_history': loss_history
                }, checkpoint_path)
                print(f"  Saved checkpoint: {checkpoint_path}")
            
            # Early stopping check
            if avg_loss < best_loss - 1e-6:  # Small threshold for improvement
                best_loss = avg_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping triggered: No improvement for {patience} epochs.")
                print(f"Best loss: {best_loss:.6f}")
                break
                
        return loss_history

    def render_validation(self):
        print("Rendering Validation Image...")
        self.model.eval()
        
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
        r_surf = r_surf.to(self.device)
        view_dirs = -dirs_flat[hit_indices].to(self.device)
        polarizations = torch.zeros_like(r_surf)
        
        wavelengths = {
            'red': 635e-9,
            'green': 532e-9,
            'blue': 450e-9
        }
        
        rgb_channels = {}
        
        with torch.no_grad():
            for color, wl in wavelengths.items():
                wl_tensor = torch.full((len(r_surf), 1), wl, device=self.device)
                pred = self.model(r_surf, view_dirs, wl_tensor, polarizations)
                
                print(f"  {color}: pred range = [{pred.min().item():.6f}, {pred.max().item():.6f}]")
                
                img_ch = torch.zeros(height * width, device=self.device)
                img_ch[hit_indices] = pred.squeeze()
                rgb_channels[color] = img_ch.reshape(height, width).cpu()

        # Composite
        rgb_img = torch.stack([
            rgb_channels['red'],
            rgb_channels['green'],
            rgb_channels['blue']
        ], dim=-1).numpy()
        
        print(f"  RGB composite range: [{rgb_img.min():.6e}, {rgb_img.max():.6e}]")
        
        # Normalize globally or per channel
        # Global normalization to preserve relative brightness
        max_val = rgb_img.max()
        if max_val > 0:
            rgb_img = rgb_img / max_val
        
        # Gamma correction for better visibility
        rgb_img = np.power(np.clip(rgb_img, 0, 1), 1.0/2.2)
                
        plt.figure(figsize=(8, 8))
        plt.imshow(rgb_img, origin='upper')
        plt.title("Neural Hologram Prediction (Incoherent)")
        plt.savefig('trained_hologram.png')
        print("Saved to trained_hologram.png")
        plt.close()

if __name__ == "__main__":
    trainer = HologramTrainer()
    trainer.train(epochs=500) # Short run for demo
    trainer.render_validation()
