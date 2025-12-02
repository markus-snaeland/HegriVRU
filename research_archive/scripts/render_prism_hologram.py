"""
Render Prism Hologram
=====================

Renders the trained prism hologram with white light and a detector screen.
This demonstrates the production use of the neural hologram replacing the
expensive analytic primitive.

Setup:
- Load trained prism.hegri
- White light source (multiple wavelengths)
- Detector screen (acts as white wall)
- Forward ray tracing through OracleScheduler
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys
import logging

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.manifold_engine.oracle import OracleScheduler
from src.primitives.retinal_sensor import RetinalSensor
from src.manifold_engine.core.data_structures import WavePacket3D
from src.primitives.composite import CompositePrimitive
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.render_prism")

def render_prism_hologram():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Rendering Prism Hologram on {device}")
    
    # 1. Load Trained Hologram
    logger.info("Loading prism hologram...")
    if not Path("prism.hegri").exists():
        logger.error("prism.hegri not found! Run train_prism_hologram.py first.")
        return
    
    prism_hologram = NeuralHologramPrimitive.load("prism.hegri", device=device)
    logger.info(f"  Loaded hologram with bounds: {prism_hologram.bounds.min_corner} to {prism_hologram.bounds.max_corner}")
    
    # 2. Create Detector (White Wall/Screen)
    # Place detector behind prism to catch dispersed light
    detector = RetinalSensor(
        origin=(3.0, 0.0, 0.0),  # Right side
        normal=(-1.0, 0.0, 0.0),  # Facing left (toward prism)
        up=(0.0, 1.0, 0.0),
        resolution=(512, 512),
        physical_size=(3.0, 3.0),
        device=device
    )
    logger.info("  Created detector screen (512x512)")
    
    # 3. Build Scene
    manifold = CompositePrimitive([prism_hologram, detector])
    scheduler = OracleScheduler(manifold, device=device)
    scheduler.max_bounces = 10
    
    # 4. Create White Light Source
    # Multiple wavelengths from 400nm to 700nm
    N_rays = 3000
    N_wavelengths = 30  # Sample visible spectrum
    
    wavelengths_nm = torch.linspace(400, 700, N_wavelengths, device=device)
    wavelengths_m = wavelengths_nm * 1e-9
    
    logger.info(f"Creating white light source ({N_rays} rays, {N_wavelengths} wavelengths)...")
    
    # For each wavelength, create a vertical slit of rays
    origins_list = []
    directions_list = []
    wavelengths_list = []
    
    for wl in wavelengths_m:
        n_per_wl = N_rays // N_wavelengths
        
        # Vertical slit at x=-2.5, y varies, z=0
        y_vals = torch.linspace(-0.4, 0.4, n_per_wl, device=device)
        origins = torch.zeros((n_per_wl, 3), device=device)
        origins[:, 0] = -2.5
        origins[:, 1] = y_vals
        origins[:, 2] = 0.0
        
        # Direction: +X (toward prism)
        directions = torch.zeros((n_per_wl, 3), device=device)
        directions[:, 0] = 1.0
        
        # Wavelength
        wl_tensor = torch.full((n_per_wl, 1), wl.item(), device=device)
        
        origins_list.append(origins)
        directions_list.append(directions)
        wavelengths_list.append(wl_tensor)
    
    # Concatenate all rays
    origins_all = torch.cat(origins_list, dim=0)
    directions_all = torch.cat(directions_list, dim=0)
    wavelengths_all = torch.cat(wavelengths_list, dim=0)
    
    N_total = origins_all.shape[0]
    
    # 5. Create WavePacket
    packet = WavePacket3D(
        origins=origins_all,
        directions=directions_all,
        wavelengths=wavelengths_all,
        spread_omega=torch.zeros((N_total, 1), device=device),
        optical_depth=torch.zeros((N_total, 1), device=device),
        phase=torch.zeros((N_total, 1), device=device),
        amplitude=torch.ones((N_total, 1), device=device),
        coherence_mask=torch.ones((N_total, 1), device=device),
        lumen_accum=torch.ones((N_total, 1), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    # 6. Propagate
    logger.info(f"Propagating {N_total} rays through hologram...")
    scheduler.propagate(packet)
    
    # 7. Get Image
    img = detector.get_image().cpu().numpy()
    logger.info(f"Detector image shape: {img.shape}")
    
    # 8. Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Left: Intensity
    intensity = img.mean(axis=-1) if img.ndim == 3 else img
    im1 = axes[0].imshow(intensity, cmap='hot', origin='lower', extent=[-1.5, 1.5, -1.5, 1.5])
    axes[0].set_title("Prism Hologram - Intensity (Neural Network)", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Horizontal Position")
    axes[0].set_ylabel("Vertical Position")
    plt.colorbar(im1, ax=axes[0])
    
    # Right: Rainbow colormap
    im2 = axes[1].imshow(intensity, cmap='rainbow', origin='lower', extent=[-1.5, 1.5, -1.5, 1.5])
    axes[1].set_title("Prism Hologram - Spectral (Colorized)", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Horizontal Position")
    axes[1].set_ylabel("Vertical Position")
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig("prism_hologram_render.png", dpi=150)
    logger.info("✓ Saved prism_hologram_render.png")
    
    plt.show()
    
    # 9. Compare with Training Loss
    if Path("prism_hologram_training.png").exists():
        logger.info("\n" + "="*70)
        logger.info("✓ Rendering Complete!")
        logger.info("  - prism_hologram_render.png: Final rainbow image")
        logger.info("  - prism_hologram_training.png: Training convergence")
        logger.info("="*70)

if __name__ == "__main__":
    render_prism_hologram()
