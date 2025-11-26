"""
Shark Training Data Generation Demo
====================================

Generates training data for the shark.3mf asset using the Oracle.
NOTE: This is for TRAINING DATA GENERATION, not rendering.
Actual rendering is done by Neural Holograms after training.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.demo")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.alchemy.experiment import BenchExperiment, LightSourceConfig, DetectorConfig
from src.manifold_engine.oracle import OracleScheduler
from src.manifold_engine.sensors import PlanarDetector
from src.manifold_engine.core.data_structures import WavePacket3D
from src.primitives.composite import CompositePrimitive

def run_demo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running on device: {device}")
    
    # 0. Setup Assets
    asset_path = "shark.3mf"
    if not Path(asset_path).exists():
        logger.error(f"Asset not found: {asset_path}")
        return

    # 1. Alchemy: Define Experiment
    # Object Center: [128, 128, 24]
    # Object Size: [82, 130, 48]
    experiment = BenchExperiment(
        name="Shark Transmission",
        geometry_files=[asset_path],
        light_source=LightSourceConfig(
            type="planar",
            origin=(-50, 128, 24),
            direction=(1, 0, 0), # +X direction
            size=200.0
        ),
        detector=DetectorConfig(
            origin=(250, 128, 24),
            normal=(-1, 0, 0), # Facing -X (looking at object)
            up=(0, 1, 0),
            resolution=(512, 512),
            physical_size=(200.0, 200.0)
        )
    )
    
    # 2. Alchemy: Transmute
    logger.info("Transmuting asset (loading & decomposing)...")
    object_primitive = experiment.transmute(device=device)

    # Debug: Print bounds
    bounds = object_primitive.get_spatial_bound()
    bounds_min = bounds.min_corner.cpu().numpy()
    bounds_max = bounds.max_corner.cpu().numpy()
    logger.info(f"Object Bounds: Min={bounds_min}, Max={bounds_max}")
    center = (bounds_min + bounds_max) / 2
    size = bounds_max - bounds_min
    logger.info(f"Object Center: {center}")
    logger.info(f"Object Size: {size}")
    
    # 3. Physical: Build Detector
    detector = PlanarDetector(
        origin=experiment.detector.origin,
        normal=experiment.detector.normal,
        up=experiment.detector.up,
        resolution=experiment.detector.resolution,
        physical_size=experiment.detector.physical_size,
        device=device
    )
    
    # Debug: Test one ray
    test_origin = torch.tensor([[-50.0, 128.0, 24.0]], device=device)
    test_dir = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    test_packet = WavePacket3D(
        origins=test_origin,
        directions=test_dir,
        spread_omega=torch.zeros((1, 1), device=device),
        wavelengths=torch.zeros((1, 5), device=device),
        optical_depth=torch.zeros((1, 1), device=device),
        phase=torch.zeros((1, 1), device=device),
        amplitude=torch.ones((1, 5), device=device),
        coherence_mask=torch.ones((1, 1), device=device),
        lumen_accum=torch.ones((1, 5), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    logger.info("Testing single wave packet intersection...")
    routing = object_primitive.query_manifold(test_packet, torch.ones(1, device=device))
    logger.info(f"Hit: {routing.hit_mask}")
    logger.info(f"Depth: {routing.geometric_depth}")
    logger.info(f"Normal: {routing.surface_normal}")

    manifold = CompositePrimitive([object_primitive, detector])
    
    # 4. Oracle: Schedule
    scheduler = OracleScheduler(manifold, device=device)
    
    # Create Initial WavePackets (Source)
    N = 50000 # More wave packets for better training data coverage
    
    # Random points on source plane
    # Center sampling window around configured origin rather than the world origin
    src_y = (
        (torch.rand(N, device=device) - 0.5) * experiment.light_source.size
        + experiment.light_source.origin[1]
    )
    src_z = (
        (torch.rand(N, device=device) - 0.5) * experiment.light_source.size
        + experiment.light_source.origin[2]
    )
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
    plt.title("Oracle Training Data: Shark Transmission (Ground Truth)")
    plt.colorbar(label="Intensity")
    output_file = "shark_training_data.png"
    plt.savefig(output_file)
    logger.info(f"Saved training data visualization to {output_file}")

if __name__ == "__main__":
    run_demo()
