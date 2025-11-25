"""
Lloyd's Mirror Experiment
=========================

Verifies interference fringes from a source near a reflector.
This is a fundamental test of phase-coherent wave propagation.

Scenario:
- A point source emits spherical waves.
- A mirror (AnalyticBox3D) reflects half the wavefront.
- Direct and reflected waves interfere on a detector screen.
- Constructive/Destructive fringes should appear.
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
from src.primitives.analytic_3d import AnalyticBox3D, AnalyticSphere3D

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.experiments.lloyd")

def run_lloyd_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running on {device}")
    
    # 1. Setup Geometry
    # Mirror: Flat surface at Y=0, extending in XZ
    # We use a thin box
    mirror = AnalyticBox3D(
        min_point=[-5, -0.1, -5],
        max_point=[5, 0, 5],
        ior=1.5, # Glass mirror (Fresnel reflection)
        device=device
    )
    
    # Detector: Vertical screen at X=5
    detector = RetinalSensor(
        origin=(5, 2, 0),
        normal=(-1, 0, 0),
        up=(0, 1, 0),
        resolution=(512, 512),
        physical_size=(4.0, 4.0),
        device=device
    )
    
    manifold = CompositePrimitive([mirror, detector])
    scheduler = OracleScheduler(manifold, device=device)
    
    # 2. Setup Source
    # Point source at (0, 0.5, 0) - very close to mirror
    # Emits rays in a cone towards the detector
    N = 10000 # Reduced count for memory safety
    
    src_pos = torch.tensor([0.0, 0.1, 0.0], device=device) # 10cm above mirror
    
    # Generate cone of directions
    # Cone angle roughly covering the detector + reflection zone
    # Azimuth: -0.5 to 0.5 rad (Y)
    # Elevation: -0.5 to 0.5 rad (Z)
    # Main axis: +X
    
    # Simple random sampling in cone
    theta = (torch.rand(N, device=device) - 0.5) * 1.0 # Y spread
    phi = (torch.rand(N, device=device) - 0.5) * 1.0   # Z spread
    
    # Convert to direction vector (approx small angle)
    # dir = (cos(theta), sin(theta), sin(phi))
    dx = torch.cos(theta) * torch.cos(phi)
    dy = torch.sin(theta)
    dz = torch.sin(phi)
    
    directions = torch.stack([dx, dy, dz], dim=-1)
    directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    
    origins = src_pos.unsqueeze(0).expand(N, 3)
    
    # Monochromatic Green (550nm)
    wavelengths = torch.full((N, 5), 0.55, device=device)
    
    initial_packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros((N, 1), device=device),
        wavelengths=wavelengths,
        optical_depth=torch.zeros((N, 1), device=device),
        phase=torch.zeros((N, 1), device=device),
        amplitude=torch.ones((N, 5), device=device),
        coherence_mask=torch.ones((N, 1), device=device),
        lumen_accum=torch.ones((N, 5), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    # 3. Propagate
    logger.info("Propagating...")
    scheduler.propagate(initial_packet)
    
    # 4. Visualize
    logger.info("Accumulating...")
    
    # RetinalSensor output is already spectral accumulation [H, W, 3]
    img_result = detector.get_image().cpu().numpy().mean(axis=-1)
    
    # Plot
    plt.figure(figsize=(6, 6))
    plt.imshow(img_result, cmap='inferno', origin='lower')
    plt.title("Lloyd's Mirror Interference")
    
    plt.savefig("lloyds_mirror_result.png")
    logger.info("Saved result to lloyds_mirror_result.png")

if __name__ == "__main__":
    run_lloyd_experiment()

