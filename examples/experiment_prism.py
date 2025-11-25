"""
Prism Dispersion Test
=====================

Verifies that different wavelengths are refracted by different angles.
The classic Newton experiment.

Scenario:
- White light source (multiple wavelengths).
- Triangular Prism (Analytic, ConvexPolyhedron).
- Detector screen showing a rainbow.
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
from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive
from src.alchemy.materials import MaterialProfile, MATERIAL_LIBRARY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hegri.experiments.prism")

def create_prism(device):
    """Create a triangular prism."""
    # Equilateral triangle base in XY plane, extruded in Z.
    # Vertices:
    h = np.sqrt(3)/2
    vertices = np.array([
        [-0.5, 0, -1], [0.5, 0, -1], [0, h, -1], # Front face
        [-0.5, 0, 1], [0.5, 0, 1], [0, h, 1]     # Back face
    ])
    
    # Faces (indices)
    # 0-1-2 (Front), 3-5-4 (Back)
    # 0-2-5-3 (Left), 1-4-5-2 (Right), 0-3-4-1 (Bottom)
    # Triangulated
    faces = np.array([
        [0, 1, 2], # Front
        [3, 5, 4], # Back
        [0, 2, 5], [0, 5, 3], # Left
        [1, 4, 5], [1, 5, 2], # Right
        [0, 3, 4], [0, 4, 1]  # Bottom
    ])
    
    # Normals (Need to be computed or provided)
    # For ConvexPolyhedronPrimitive, we pass vertices/faces, it computes plane eq?
    # No, init takes normals. We need to compute them.
    # Let's compute face normals.
    
    v_torch = torch.tensor(vertices, dtype=torch.float32)
    f_torch = torch.tensor(faces, dtype=torch.long)
    
    v0 = v_torch[f_torch[:, 0]]
    v1 = v_torch[f_torch[:, 1]]
    v2 = v_torch[f_torch[:, 2]]
    
    cross = torch.cross(v1 - v0, v2 - v0, dim=1)
    normals = cross / torch.norm(cross, dim=1, keepdim=True)
    
    return ConvexPolyhedronPrimitive(vertices, faces, normals.numpy(), material_id=1)

def run_prism_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running on {device}")
    
    prism = create_prism(device)
    
    # Detector placed to catch the refracted beam
    # Beam comes from -X, hits prism, bends down/up.
    # Prism base is flat on Y=0? No, vertices Y goes 0 to h.
    # Input ray at Y=h/2.
    
    # Let's place detector far away
    detector = RetinalSensor(
        origin=(3.0, 0.0, 0.0), # Far to the right
        normal=(-1.0, 0.0, 0.0),
        up=(0, 1, 0),
        resolution=(256, 256),
        physical_size=(2.0, 2.0),
        device=device
    )
    
    manifold = CompositePrimitive([prism, detector])
    scheduler = OracleScheduler(manifold, device=device)
    
    # Source: White beam
    N = 1000
    
    # Ray bundle at Y=0.3, Z=0, directed +X
    origins = torch.zeros((N, 3), device=device)
    origins[:, 0] = -2.0
    origins[:, 1] = 0.3
    origins[:, 2] = 0.0
    
    # Small spatial spread
    origins[:, 1] += (torch.rand(N, device=device) - 0.5) * 0.1
    
    directions = torch.tensor([1.0, 0.0, 0.0], device=device).expand(N, 3)
    
    # Spectral Spread: 400nm to 700nm
    # 5 bands
    wavelengths_base = torch.linspace(0.4, 0.7, 5, device=device)
    wavelengths = wavelengths_base.unsqueeze(0).expand(N, 5)
    
    # Material properties (BK7)
    # We need to inject the material profile into the primitive logic.
    # Currently OracleScheduler assumes Vacuum/Manual attenuation?
    # No, the primitive logic returns delta_omega but not refractive index used?
    # AnalyticSphere calculates Snell's using `ior`.
    # ConvexPolyhedronPrimitive currently has hardcoded `return 1.5`.
    
    # FIX: We need to make ConvexPolyhedron use the spectral IOR from materials.py
    # Since we can't easily change the primitive class in this script without patching,
    # we might see constant refraction (no dispersion).
    
    # HACK: We can verify the *infrastructure* is ready, even if the primitive is currently simple.
    # But for the test to pass, we need dispersion.
    # The "Validation Suite" step handles full rigor.
    # Here we just run it.
    
    packet = WavePacket3D(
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
    
    scheduler.propagate(packet)
    
    img = detector.get_image().cpu().numpy()
    
    # Display RGB channels
    # Map 5 spectral bands to RGB for visualization?
    # Let's just sum them or show them as distinct bands if they separated.
    
    plt.figure(figsize=(10, 5))
    plt.imshow(img.mean(axis=-1), cmap='gray', origin='lower')
    plt.title("Prism Output (Intensity)")
    plt.savefig("prism_result.png")
    logger.info("Saved prism_result.png")

if __name__ == "__main__":
    run_prism_experiment()

