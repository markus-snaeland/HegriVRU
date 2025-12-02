#!/usr/bin/env python
"""
Universal Sphere Trainer - 4D Light Field Coverage + Full Wave State
====================================================================

Trains a Neural Ray Transfer Field (NRTF) on the COMPLETE 4D input domain of a sphere,
including full wave properties: Polarization, Phase/OPL, and Amplitude.

As requested: "180x180 degrees of entry angles and 180x180 points" + "wavefunctions with a plethora of baggage"

This script implements a `Uniform4DSampler` that generates rays covering:
1. Spatial Domain: Full surface area of the hemisphere
2. Angular Domain: Full 2π steradian hemisphere of incident angles
3. Wave Domain: Random Polarization states
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path
import time

# Add project root to path
sys.path.insert(0, str(Path.cwd()))

from src.primitives.analytic_3d import AnalyticSphere3D
from src.manifold_engine.distillery.neural_hologram import NeuralRayTransfer3D, HopfieldRayTransfer3D
from src.manifold_engine.core.data_structures import WavePacket3D

class Uniform4DSampler:
    """
    Generates uniform random rays across the 4D light field of a sphere.
    
    Domain:
    - Spatial: Surface of unit sphere (theta_pos, phi_pos)
    - Angular: Hemisphere of directions pointing INWARD at each surface point
    - Polarization: Random unit vectors orthogonal to direction
    """
    def __init__(self, radius: float = 1.0, device: torch.device = None):
        self.radius = radius
        self.device = device if device else torch.device('cpu')
        
    def sample(self, batch_size: int):
        """
        Generate a batch of rays uniformly distributed in Position, Angle, and Polarization.
        """
        # 1. Sample Surface Positions (Uniform on Sphere)
        p_raw = torch.randn(batch_size, 3, device=self.device)
        p_raw = p_raw / (torch.norm(p_raw, dim=1, keepdim=True) + 1e-8)
        origins = p_raw * self.radius
        
        # Surface normals at these points (pointing OUTWARD)
        normals = p_raw 
        
        # 2. Sample Incident Directions (Uniform Hemisphere pointing INWARD)
        d_raw = torch.randn(batch_size, 3, device=self.device)
        d_raw = d_raw / (torch.norm(d_raw, dim=1, keepdim=True) + 1e-8)
        
        # Check alignment with normal
        dot = torch.sum(d_raw * normals, dim=1, keepdim=True)
        
        # If dot > 0 (pointing same way as normal/outward), flip it to point inward
        directions = torch.where(dot > 0, -d_raw, d_raw)
        
        # 3. Sample Polarization (Random unit vector orthogonal to direction)
        # Generate random vector
        rand_vec = torch.randn(batch_size, 3, device=self.device)
        # Project out component parallel to direction
        pol = rand_vec - torch.sum(rand_vec * directions, dim=1, keepdim=True) * directions
        # Normalize
        polarizations = pol / (torch.norm(pol, dim=1, keepdim=True) + 1e-8)
        
        # 4. Wavelengths (Fixed for now, or uniform range)
        wavelengths = torch.full((batch_size, 1), 0.47e-6, device=self.device)
        
        return origins, directions, wavelengths, polarizations

def train_universal_primitive(sphere: AnalyticSphere3D, 
                             device: torch.device = None, 
                             epochs: int = 1000,
                             batch_size: int = 4096):
    """
    Train the Universal Neural Ray Transfer Field with Full Wave State.
    """
    print(f"[Universal Training] Initializing 4D Light Field Trainer (Full Wave)...")
    print(f"  Target Domain: Full Sphere Surface x Full Incident Hemisphere")
    print(f"  Batch Size: {batch_size}")
    
    sampler = Uniform4DSampler(radius=sphere.radius.item(), device=device)
    
    # Model: 10D Input -> 12D Output (Using Hopfield Hybrid)
    # model = NeuralRayTransfer3D(hidden_dim=256, num_layers=8).to(device)
    model = HopfieldRayTransfer3D(hidden_dim=256, num_patterns=1024).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    loss_history = []
    
    # Setup Visualization
    plt.ion()
    fig = plt.figure(figsize=(12, 6))
    ax_loss = fig.add_subplot(121)
    ax_vis = fig.add_subplot(122, projection='3d')
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # 1. Generate Batch
        origins, directions, wavelengths, polarizations = sampler.sample(batch_size)
        
        # 2. Oracle Trace (Ground Truth)
        wp = WavePacket3D(
            origins=origins,
            directions=directions,
            spread_omega=torch.zeros(batch_size, 1, device=device),
            wavelengths=wavelengths,
            optical_depth=torch.zeros(batch_size, 1, device=device),
            phase=torch.zeros(batch_size, 1, device=device),
            amplitude=torch.ones(batch_size, 1, device=device),
            coherence_mask=torch.ones(batch_size, 1, device=device),
            lumen_accum=torch.ones(batch_size, 1, device=device),
            lumen_threshold=0.01,
            polarization=polarizations, # Pass polarization
            device=device
        )
        
        # Trace Volume: Entry -> Internal -> Exit
        # Returns: (pos, dir, pol, opl, amp, mask)
        gt_pos, gt_dir, gt_pol, gt_opl, gt_amp, gt_mask = sphere.trace_volume(wp)
        
        # Filter valid rays
        valid_mask = gt_mask.bool()
        if valid_mask.sum() == 0: continue
            
        t_origins = origins[valid_mask]
        t_dirs = directions[valid_mask]
        t_waves = wavelengths[valid_mask]
        t_pols = polarizations[valid_mask]
        
        t_gt_pos = gt_pos[valid_mask]
        t_gt_dir = gt_dir[valid_mask]
        t_gt_pol = gt_pol[valid_mask]
        t_gt_opl = gt_opl[valid_mask]
        t_gt_amp = gt_amp[valid_mask]
        
        # 3. Neural Forward Pass
        model.train()
        pred_pos, pred_dir, pred_omega, pred_pol, pred_opl, pred_amp = model(t_origins, t_dirs, t_waves, t_pols)
        
        # 4. Loss Calculation
        pos_loss = torch.nn.functional.mse_loss(pred_pos, t_gt_pos)
        
        # Direction loss (Cosine)
        cos_sim = torch.nn.functional.cosine_similarity(pred_dir, t_gt_dir, dim=1)
        dir_loss = (1 - cos_sim).mean()
        
        # Polarization loss (Cosine)
        # Polarization is a vector, direction matters (phase flip is 180 deg)
        # But for intensity, -P is same as P. For interference, sign matters.
        # We want exact vector match.
        pol_cos_sim = torch.nn.functional.cosine_similarity(pred_pol, t_gt_pol, dim=1)
        pol_loss = (1 - pol_cos_sim).mean()
        
        # OPL Loss (MSE)
        opl_loss = torch.nn.functional.mse_loss(pred_opl, t_gt_opl)
        
        # Amplitude Loss (MSE)
        amp_loss = torch.nn.functional.mse_loss(pred_amp, t_gt_amp)
        
        # Total Loss
        # Weighting: Pos is meters (~1.0), Dir is unitless (~0.1), Pol is unitless (~0.1), OPL is meters (~1.0), Amp is scalar (~1.0)
        loss = (pos_loss * 10.0) + dir_loss + pol_loss + (opl_loss * 5.0) + (amp_loss * 5.0)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        loss_history.append(loss.item())
        
        # 5. Visualization (Every 50 epochs)
        if epoch % 50 == 0:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch:4d}/{epochs} | Loss: {loss.item():.6f} | "
                  f"Pos: {pos_loss.item():.4f} | Dir: {dir_loss.item():.4f} | "
                  f"Pol: {pol_loss.item():.4f} | OPL: {opl_loss.item():.4f} | "
                  f"Amp: {amp_loss.item():.4f}")
            
            # Update Plots
            ax_loss.clear()
            ax_loss.plot(loss_history, 'b-')
            ax_loss.set_title("Training Loss")
            ax_loss.set_yscale('log')
            
            ax_vis.clear()
            # Plot a few random rays from this batch
            idx = torch.randint(0, len(t_origins), (10,))
            
            # Sphere wireframe
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_s = np.outer(np.cos(u), np.sin(v))
            y_s = np.outer(np.sin(u), np.sin(v))
            z_s = np.outer(np.ones(np.size(u)), np.cos(v))
            ax_vis.plot_wireframe(x_s, y_s, z_s, color='cyan', alpha=0.1)
            
            p_in = t_origins[idx].detach().cpu().numpy()
            p_out_gt = t_gt_pos[idx].detach().cpu().numpy()
            p_out_pred = pred_pos[idx].detach().cpu().numpy()
            
            for i in range(len(idx)):
                # Draw chord (approx path)
                ax_vis.plot([p_in[i,0], p_out_gt[i,0]],
                           [p_in[i,1], p_out_gt[i,1]],
                           [p_in[i,2], p_out_gt[i,2]], 'g-', alpha=0.3)
                
                # Draw prediction endpoint
                ax_vis.scatter(p_out_pred[i,0], p_out_pred[i,1], p_out_pred[i,2], c='r', marker='x')
                
            ax_vis.set_title("Universal Rays (Green=GT, Red=Pred)")
            
            plt.pause(0.01)
            
    plt.ioff()
    return model

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Setup Sphere
    sphere = AnalyticSphere3D(center=[0,0,0], radius=1.0, ior=1.5, device=device)
    
    # Run Training
    model = train_universal_primitive(sphere, device=device, epochs=500, batch_size=4096)
    
    # Save Model
    torch.save(model.state_dict(), "universal_sphere_nrtf_fullwave.pth")
    print("✓ Model saved to universal_sphere_nrtf_fullwave.pth")
