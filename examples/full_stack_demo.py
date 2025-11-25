"""
Full Stack Integration Demo
===========================

Demonstrates the complete Hegri pipeline:
Alchemy (Ingest) -> Oracle (Schedule) -> Physical (Sense)

Scenario:
A beam of light hits a split-cube (convex compound) and is captured by a detector.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import trimesh
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.demo")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.alchemy.experiment import BenchExperiment, LightSourceConfig, DetectorConfig
from src.manifold_engine.oracle import OracleScheduler
from src.primitives.retinal_sensor import RetinalSensor
from src.manifold_engine.core.data_structures import WavePacket3D
from src.primitives.composite import CompositePrimitive

def create_sample_asset(filename="split_cube.3mf"):
    """Create a sample 3MF file for testing."""
    # Create split cube
    c1 = trimesh.creation.box(extents=[1, 2, 2], transform=trimesh.transformations.translation_matrix([-0.5, 0, 0]))
    c2 = trimesh.creation.box(extents=[1, 2, 2], transform=trimesh.transformations.translation_matrix([0.5, 0, 0]))
    
    scene = trimesh.Scene([c1, c2])
    scene.export(filename)
    logger.info(f"Created sample asset: {filename}")
    return filename

def run_demo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running on device: {device}")
    
    # 0. Setup Assets
    asset_path = create_sample_asset()
    
    # 1. Alchemy: Define Experiment
    experiment = BenchExperiment(
        name="Split Cube Transmission",
        geometry_files=[asset_path],
        light_source=LightSourceConfig(
            type="planar",
            origin=(-3, 0, 0),
            direction=(1, 0, 0), # +X direction
            size=1.5
        ),
        detector=DetectorConfig(
            origin=(3, 0, 0),
            normal=(-1, 0, 0), # Facing -X (looking at object)
            up=(0, 1, 0),
            resolution=(256, 256),
            physical_size=(4.0, 4.0)
        )
    )
    
    # 2. Alchemy: Transmute
    # This loads the 3MF, decomposes it, and builds a MaterialCompoundPrimitive
    object_primitive = experiment.transmute(device=device)
    
    # 3. Physical: Build Detector
    detector = RetinalSensor(
        origin=experiment.detector.origin,
        normal=experiment.detector.normal,
        up=experiment.detector.up,
        resolution=experiment.detector.resolution,
        physical_size=experiment.detector.physical_size,
        device=device
    )
    
    # Combine into a Manifold
    # Note: Detector should be checked last if using simple Composite (painter's algo issue?)
    # CompositePrimitive routes to NEAREST. So order doesn't matter for correctness,
    # as long as the detector is actually behind the object.
    
    # However, CompositePrimitive assumes all children are "solid" or returns closest hit.
    # If detector is behind object, we want ray to pass through object THEN hit detector.
    # But `route_cone` returns the *nearest* intersection.
    # The Oracle Loop handles the "pass through" by updating the ray origin.
    # So we just need to put everything in the composite.
    
    manifold = CompositePrimitive([object_primitive, detector])
    
    # 4. Oracle: Schedule
    scheduler = OracleScheduler(manifold, device=device)
    
    # Create Initial WavePackets (Source)
    # Planar source: Grid of rays
    N = 10000 # Number of rays
    
    # Random points on source plane
    # Source at -3, looking +X. Plane is YZ.
    src_y = (torch.rand(N, device=device) - 0.5) * experiment.light_source.size
    src_z = (torch.rand(N, device=device) - 0.5) * experiment.light_source.size
    src_x = torch.full((N,), experiment.light_source.origin[0], device=device)
    
    origins = torch.stack([src_x, src_y, src_z], dim=-1)
    directions = torch.tensor([experiment.light_source.direction], device=device, dtype=torch.float32).expand(N, 3)
    
    initial_packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros((N, 1), device=device),
        wavelengths=torch.zeros((N, 5), device=device),
        optical_depth=torch.zeros((N, 1), device=device),
        phase=torch.zeros((N, 1), device=device),
        amplitude=torch.ones((N, 5), device=device),
        coherence_mask=torch.ones((N, 1), device=device),
        lumen_accum=torch.ones((N, 5), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    logger.info("Starting propagation...")
    final_packet = scheduler.propagate(initial_packet)
    logger.info("Propagation finished.")
    
    # 5. Visualize
    image = detector.get_image().cpu().numpy()
    
    # Sum spectral channels to RGB (simple mean)
    rgb = image.mean(axis=-1)
    
    # Normalize for display
    if rgb.max() > 0:
        rgb = rgb / rgb.max()
        
    plt.figure(figsize=(10, 10))
    plt.imshow(rgb, cmap='inferno', origin='lower')
    plt.title("Detector Output: Split Cube Transmission")
    plt.colorbar(label="Intensity")
    output_file = "full_stack_demo_result.png"
    plt.savefig(output_file)
    logger.info(f"Saved result to {output_file}")

if __name__ == "__main__":
    run_demo()

