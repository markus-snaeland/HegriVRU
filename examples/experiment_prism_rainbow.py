"""
Prism Rainbow Experiment
========================

Validates the AnalyticPrism3D primitive with spectral dispersion.
White light enters the prism and separates into a rainbow.

Tests:
- AnalyticPrism3D geometry (triangular prism with exact ray-plane intersections)
- Cauchy dispersion model (wavelength-dependent refraction)
- Snell's law at prism faces
- Multi-wavelength propagation through OracleScheduler
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys
import logging

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.manifold_engine.oracle import OracleScheduler
from src.primitives.retinal_sensor import RetinalSensor
from src.manifold_engine.core.data_structures import WavePacket3D
from src.primitives.composite import CompositePrimitive
from src.primitives.analytic_prism import AnalyticPrism3D

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.experiments.prism_rainbow")

def wavelength_to_rgb(wavelength_m):
    """Convert wavelength (meters) to approximate RGB color for visualization."""
    wl = wavelength_m * 1e9  # to nm
    
    if wl < 380: return (0.5, 0.5, 0.5)
    if wl >= 380 and wl < 440:
        R = -(wl - 440) / (440 - 380)
        G = 0.0
        B = 1.0
    elif wl >= 440 and wl < 490:
        R = 0.0
        G = (wl - 440) / (490 - 440)
        B = 1.0
    elif wl >= 490 and wl < 510:
        R = 0.0
        G = 1.0
        B = -(wl - 510) / (510 - 490)
    elif wl >= 510 and wl < 580:
        R = (wl - 510) / (580 - 510)
        G = 1.0
        B = 0.0
    elif wl >= 580 and wl < 645:
        R = 1.0
        G = -(wl - 645) / (645 - 580)
        B = 0.0
    elif wl >= 645 and wl <= 780:
        R = 1.0
        G = 0.0
        B = 0.0
    else:
        return (0.5, 0.5, 0.5)
        
    # Intensity falloff at edges
    if wl > 700:
        factor = 0.3 + 0.7 * (780 - wl) / (780 - 700)
    elif wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380)
    else:
        factor = 1.0
        
    return (R * factor, G * factor, B * factor)

def run_prism_rainbow_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running Prism Rainbow Experiment on {device}")
    
    # Create Prism (directly, no CSG wrapper - experiments allowed to use primitives)
    # Prism is in local space, we just place it at origin
    prism = AnalyticPrism3D(
        radius=1.0,
        height=2.0,
        cauchy_A=1.5046,  # BK7 glass
        cauchy_B=0.0042,  # BK7 dispersion
        device=device
    )
    
    # Create Detector (placed to catch refracted/dispersed light)
    # Prism is at origin, light comes from -X
    # Detector placed at +X to catch exit rays
    detector = RetinalSensor(
        origin=(3.0, 0.0, 0.0),
        normal=(-1.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        resolution=(512, 512),
        physical_size=(3.0, 3.0),
        device=device
    )
    
    # Build Scene
    manifold = CompositePrimitive([prism, detector])
    scheduler = OracleScheduler(manifold, device=device)
    scheduler.max_bounces = 10
    
    # White Light Source
    # Create rays at multiple wavelengths
    N_rays = 2000
    N_wavelengths = 20  # Sample visible spectrum
    
    # Wavelengths from 400nm to 700nm
    wavelengths_nm = torch.linspace(400, 700, N_wavelengths, device=device)
    wavelengths_m = wavelengths_nm * 1e-9
    
    # For each wavelength, create a beam
    # Origin: Left side, narrow vertical slit
    origins_list = []
    directions_list = []
    wavelengths_list = []
    
    for wl in wavelengths_m:
        # Create N_rays/N_wavelengths rays per wavelength
        n_per_wl = N_rays // N_wavelengths
        
        # Vertical slit at x=-2.5, y varies, z=0
        y_vals = torch.linspace(-0.3, 0.3, n_per_wl, device=device)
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
    
    # Create WavePacket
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
    
    logger.info(f"Propagating {N_total} rays through prism...")
    scheduler.propagate(packet)
    
    # Get detector image
    img = detector.get_image().cpu().numpy()
    
    logger.info(f"Detector image shape: {img.shape}")
    
    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Grayscale intensity
    intensity = img.mean(axis=-1) if img.ndim == 3 else img
    ax1.imshow(intensity, cmap='hot', origin='lower', extent=[-1.5, 1.5, -1.5, 1.5])
    ax1.set_title("Prism Rainbow - Intensity")
    ax1.set_xlabel("Horizontal Position")
    ax1.set_ylabel("Vertical Position")
    
    # Plot 2: Spectral visualization
    # Try to reconstruct RGB from wavelength channels if possible
    # For now, just show intensity with rainbow colormap
    ax2.imshow(intensity, cmap='rainbow', origin='lower', extent=[-1.5, 1.5, -1.5, 1.5])
    ax2.set_title("Prism Rainbow - Spectral (Colorized)")
    ax2.set_xlabel("Horizontal Position")
    ax2.set_ylabel("Vertical Position")
    
    plt.tight_layout()
    plt.savefig("prism_rainbow_demo.png", dpi=150)
    logger.info("✓ Saved prism_rainbow_demo.png")
    
    plt.show()

if __name__ == "__main__":
    run_prism_rainbow_experiment()
