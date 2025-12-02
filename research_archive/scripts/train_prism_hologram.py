"""
Prism Hologram Training
=======================

Distills the AnalyticPrism3D primitive into a NeuralHologram3D.

Workflow:
1. Create AnalyticPrism3D (Teacher Oracle)
2. Wrap in CSGTrainingOracle with world-space pose
3. Generate training data by querying the oracle
4. Train NeuralHologram3D to mimic the prism's routing
5. Save the trained hologram as .hegri file

The trained hologram can then replace the expensive analytic primitive
in production rendering scenarios.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.primitives.analytic_prism import AnalyticPrism3D
from src.primitives.csg_training_oracle import CSGTrainingOracle, RigidPose
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.manifold_engine.core.data_structures import WavePacket3D, AABB

def create_prism_oracle(device):
    """Create the prism teacher oracle in world space."""
    # Create prism primitive (local space)
    prism_local = AnalyticPrism3D(
        radius=1.0,
        height=2.0,
        cauchy_A=1.5046,  # BK7 glass
        cauchy_B=0.0042,  # BK7 dispersion
        device=device
    )
    
    # Rotate prism 90° around X axis so triangular cross-section
    # is in XZ plane (light travels +X, disperses in Z)
    R = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0]
    ], device=device, dtype=torch.float32)
    
    t = torch.zeros(3, device=device, dtype=torch.float32)
    
    pose = RigidPose(R=R, t=t)
    oracle = CSGTrainingOracle(root=prism_local, pose=pose, device=device)
    
    return oracle

def generate_training_batch(oracle, batch_size, device):
    """Generate a batch of training samples from the oracle."""
    # Sample incoming rays uniformly over the prism's bounding box
    # AABB in local space (after rotation):
    # Triangular cross-section in XZ, extruded in Y
    # Approx bounds: x ~ [-1.5, 1.5], y ~ [-1, 1], z ~ [-1.5, 1.5]
    
    # Sample origins on a sphere/hemisphere around the prism
    # Or sample from a slab on one side
    # Let's use approach from targeted_rendering_demo: sample entry face
    
    # Sample points in front of prism (negative X side)
    origins = torch.zeros((batch_size, 3), device=device)
    origins[:, 0] = -2.5 + torch.rand(batch_size, device=device) * 0.5  # Slight spread
    origins[:, 1] = (torch.rand(batch_size, device=device) - 0.5) * 1.5
    origins[:, 2] = (torch.rand(batch_size, device=device) - 0.5) * 1.5
    
    # Direction: toward prism center with slight spread
    target = torch.zeros(3, device=device)
    dirs = target - origins
    dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
    
    # Add angular jitter
    jitter = (torch.rand(batch_size, 3, device=device) - 0.5) * 0.1
    dirs = dirs + jitter
    dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
    
    # Sample wavelengths (visible spectrum)
    wavelengths = torch.rand(batch_size, 1, device=device) * (0.7e-6 - 0.4e-6) + 0.4e-6
    
    # Create WavePacket
    wp = WavePacket3D(
        origins=origins,
        directions=dirs,
        wavelengths=wavelengths,
        spread_omega=torch.zeros((batch_size, 1), device=device),
        optical_depth=torch.zeros((batch_size, 1), device=device),
        phase=torch.zeros((batch_size, 1), device=device),
        amplitude=torch.ones((batch_size, 1), device=device),
        coherence_mask=torch.ones((batch_size, 1), device=device),
        lumen_accum=torch.ones((batch_size, 1), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    # Query oracle
    lod_budget = torch.ones(batch_size, device=device)
    with torch.no_grad():
        routing = oracle.query_manifold(wp, lod_budget)
    
    return wp, routing

def train_hologram(oracle, bounds, epochs=1000, batch_size=2048, device=None):
    """Train a neural hologram to mimic the oracle."""
    device = device or torch.device('cpu')
    
    print(f"[Training] Starting hologram training for {epochs} epochs...")
    print(f"  Batch size: {batch_size}")
    print(f"  Bounds: {bounds.min_corner} to {bounds.max_corner}")
    
    # Create hologram network
    model = NeuralHologram3D(hidden_dim=256, num_layers=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)
    
    loss_history = []
    start_time = time.time()
    
    for epoch in range(epochs):
        # Generate training batch
        wp, routing = generate_training_batch(oracle, batch_size, device)
        
        # Filter to hits only
        hit_mask = routing.hit_mask
        if hit_mask.sum() == 0:
            print(f"  Epoch {epoch}: No hits, skipping...")
            continue
        
        origins_hit = wp.origins[hit_mask]
        dirs_hit = wp.directions[hit_mask]
        wavelengths_hit = wp.wavelengths[hit_mask]
        
        gt_next_dir = routing.next_direction[hit_mask]
        gt_delta_omega = routing.delta_omega[hit_mask]
        
        # Train
        model.train()
        pred_dir, pred_delta_omega = model(origins_hit, dirs_hit, wavelengths_hit)
        
        # Loss: Cosine similarity for direction + MSE for divergence
        cosine_sim = torch.nn.functional.cosine_similarity(pred_dir, gt_next_dir, dim=1)
        dir_loss = (1 - cosine_sim).mean()
        
        omega_loss = torch.nn.functional.mse_loss(pred_delta_omega, gt_delta_omega)
        
        loss = dir_loss + 0.1 * omega_loss
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        loss_history.append(loss.item())
        scheduler.step(loss)
        
        if epoch % 50 == 0:
            angular_error = torch.acos(torch.clamp(cosine_sim, -1, 1)).mean() * 180 / np.pi
            print(f"  Epoch {epoch:4d} | Loss: {loss.item():.6f} | Dir: {dir_loss.item():.6f} | Omega: {omega_loss.item():.6f} | Angular Error: {angular_error:.2f}°")
    
    elapsed = time.time() - start_time
    print(f"[OK] Training complete in {elapsed:.1f}s")
    
    # Plot loss
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Prism Hologram Training')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.savefig('prism_hologram_training.png', dpi=150)
    print("[OK] Saved training plot to prism_hologram_training.png")
    
    return model

def save_hologram(model, bounds, filename='prism.hegri'):
    """Save the trained hologram to disk."""
    # Package the hologram in format expected by NeuralHologramPrimitive.load()
    data = {
        'weights': model.state_dict(),  # Network weights
        'architecture': {
            'hidden_dim': 256,
            'num_layers': 8
        },
        'bounds': {
            'min': bounds.min_corner.cpu().numpy().tolist(),
            'max': bounds.max_corner.cpu().numpy().tolist()
        },
        'material': 'BK7',
        'version': '1.0',
        'training': {
            'object_type': 'prism',
            'dispersion': 'cauchy'
        }
    }
    
    torch.save(data, filename)
    print(f"[OK] Saved hologram to {filename}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print("="*70)
    print("Prism Hologram Training Pipeline")
    print("="*70)
    
    # 1. Create Teacher Oracle
    print("\n[1] Creating Teacher Oracle (AnalyticPrism3D + CSG)")
    oracle = create_prism_oracle(device)
    
    # Define bounds (conservative AABB around rotated prism)
    bounds = AABB(
        min_corner=torch.tensor([-1.5, -1.5, -1.5], device=device),
        max_corner=torch.tensor([1.5, 1.5, 1.5], device=device)
    )
    print(f"  Oracle bounds: {bounds.min_corner} to {bounds.max_corner}")
    
    # 2. Train Hologram
    print("\n[2] Training Neural Hologram (Student)")
    model = train_hologram(oracle, bounds, epochs=1000, batch_size=2048, device=device)
    
    # 3. Save Hologram
    print("\n[3] Saving Hologram")
    save_hologram(model, bounds, filename='prism.hegri')
    
    print("\n" + "="*70)
    print("[OK] Pipeline Complete!")
    print("  Trained hologram saved as: prism.hegri")
    print("  This hologram can now replace the expensive AnalyticPrism3D")
    print("  in production scenes for ~100x speedup.")
    print("="*70)

if __name__ == "__main__":
    main()
