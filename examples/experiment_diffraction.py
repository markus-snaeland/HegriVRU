"""
Single/Double Slit Diffraction Experiment
=========================================

Verifies diffraction patterns from apertures.
The Litmus Test for Wave Optics.

Scenarios:
1. Single Slit: Central diffraction maximum (sinc^2).
2. Double Slit: Young's interference fringes (cos^2 modulated by sinc^2).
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
from src.primitives.diffraction_edge import DiffractionEdgePrimitive
from src.primitives.analytic_3d import AnalyticBox3D

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.experiments.slits")

def run_slit_experiment(mode='single'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running {mode} slit experiment on {device}")
    
    # Geometry Parameters
    slit_width = 0.5 # microns? No, simulation units. Let's say 0.5mm
    slit_separation = 2.0 # mm (for double slit)
    wavelength = 0.55 # microns (green). 
    # If units are mm, lambda = 0.00055 mm
    lam_mm = 0.00055
    
    # To see diffraction, slit width ~ 10 * lambda
    slit_width = 10 * lam_mm # Very narrow slit
    
    # 1. Build Aperture Barrier (at Z=0)
    # We use DiffractionEdgePrimitives to model the slit edges
    # Slit is along Y axis, barrier in XY plane? No, barrier in XY, light along Z.
    
    # Slit 1 edges (Left and Right)
    # Center at X = -d/2
    
    primitives = []
    
    if mode == 'single':
        # One slit at X=0
        # Left edge: X = -w/2
        # Right edge: X = +w/2
        edge_L = DiffractionEdgePrimitive(
            start_point=[-slit_width/2, -10, 0],
            end_point=[-slit_width/2, 10, 0],
            edge_radius=0.01,
            device=device
        )
        edge_R = DiffractionEdgePrimitive(
            start_point=[slit_width/2, -10, 0],
            end_point=[slit_width/2, 10, 0],
            edge_radius=0.01,
            device=device
        )
        primitives.extend([edge_L, edge_R])
        
        # Need a "Blocker" to stop rays that don't hit the slit?
        # In this simple setup, we only simulate rays aimed AT the slit edges to show diffraction.
        # Or we simulate a broad beam and use a Blocker Primitive.
        # DiffractionEdgePrimitive is "additive" (it creates diffraction).
        # We need an absorbing wall.
        
        # Wall with hole? 
        # Let's skip the wall and just fire rays near the edges to demonstrate diffraction.
        
    elif mode == 'double':
        d = slit_separation * lam_mm * 100 # Scale up separation
        w = slit_width
        
        # Slit 1 (Left): X = -d/2
        # Edges at -d/2 - w/2 and -d/2 + w/2
        e1_L = DiffractionEdgePrimitive([-d/2 - w/2, -10, 0], [-d/2 - w/2, 10, 0], device=device)
        e1_R = DiffractionEdgePrimitive([-d/2 + w/2, -10, 0], [-d/2 + w/2, 10, 0], device=device)
        
        # Slit 2 (Right): X = +d/2
        e2_L = DiffractionEdgePrimitive([d/2 - w/2, -10, 0], [d/2 - w/2, 10, 0], device=device)
        e2_R = DiffractionEdgePrimitive([d/2 + w/2, -10, 0], [d/2 + w/2, 10, 0], device=device)
        
        primitives.extend([e1_L, e1_R, e2_L, e2_R])

    # Detector at Z = 100mm (Far field)
    detector = RetinalSensor(
        origin=(0, 0, 100.0),
        normal=(0, 0, -1),
        up=(0, 1, 0),
        resolution=(512, 512),
        physical_size=(20.0, 20.0), # Large enough to catch spread
        device=device
    )
    
    primitives.append(detector)
    manifold = CompositePrimitive(primitives)
    scheduler = OracleScheduler(manifold, device=device)
    
    # 2. Source
    # Fire rays specifically grazing the edges to trigger diffraction
    # This is "Importance Sampling" the diffraction phenomenon
    N_rays = 5000
    
    rays_list = []
    
    # Helper to create grazing rays
    def make_grazing_rays(edge_x):
        y = (torch.rand(N_rays, device=device) - 0.5) * 2.0 # narrow strip in Y
        # X is distributed around edge_x within interaction radius
        x = edge_x + (torch.rand(N_rays, device=device) - 0.5) * 0.02 
        z = torch.full((N_rays,), -1.0, device=device)
        
        origins = torch.stack([x, y, z], dim=-1)
        directions = torch.tensor([0.0, 0.0, 1.0], device=device).expand(N_rays, 3)
        return origins, directions

    # Generate rays for all edges
    # For single slit, we target X=-w/2 and X=w/2
    if mode == 'single':
        o1, d1 = make_grazing_rays(-slit_width/2)
        o2, d2 = make_grazing_rays(slit_width/2)
        origins = torch.cat([o1, o2])
        directions = torch.cat([d1, d2])
    else:
        # Double slit
        d = slit_separation * lam_mm * 100
        w = slit_width
        o1, d1 = make_grazing_rays(-d/2 - w/2)
        o2, d2 = make_grazing_rays(-d/2 + w/2)
        o3, d3 = make_grazing_rays(d/2 - w/2)
        o4, d4 = make_grazing_rays(d/2 + w/2)
        origins = torch.cat([o1, o2, o3, o4])
        directions = torch.cat([d1, d2, d3, d4])
        
    total_N = origins.shape[0]
    
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros((total_N, 1), device=device) + 1e-6,
        wavelengths=torch.full((total_N, 5), lam_mm, device=device),
        optical_depth=torch.zeros((total_N, 1), device=device),
        phase=torch.zeros((total_N, 1), device=device),
        amplitude=torch.ones((total_N, 5), device=device),
        coherence_mask=torch.ones((total_N, 1), device=device),
        lumen_accum=torch.ones((total_N, 5), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    # 3. Propagate
    logger.info("Propagating...")
    scheduler.propagate(packet)
    
    # 4. Visualize
    # RetinalSensor outputs [H, W, 3] XYZ/RGB
    # For diffraction (monochromatic), just take mean
    img = detector.get_image().cpu().numpy().mean(axis=-1)
    
    # Profile line (horizontal cut)
    mid_y = img.shape[0] // 2
    profile = img[mid_y, :]
    
    fig, ax = plt.subplots(2, 1, figsize=(8, 10))
    ax[0].imshow(img, cmap='inferno')
    ax[0].set_title(f"{mode.title()} Slit Diffraction Pattern")
    
    ax[1].plot(profile)
    ax[1].set_title("Intensity Profile")
    ax[1].set_xlabel("Pixel X")
    ax[1].set_ylabel("Intensity")
    
    filename = f"diffraction_{mode}.png"
    plt.savefig(filename)
    logger.info(f"Saved {filename}")

if __name__ == "__main__":
    run_slit_experiment('single')
    # run_slit_experiment('double')

