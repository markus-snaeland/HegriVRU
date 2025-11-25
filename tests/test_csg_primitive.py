"""
Test CSG Primitives
===================

Verifies the correctness of CSG operations.
"""

import torch
import sys
from pathlib import Path
import pytest
import numpy as np

# Add path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D
from src.primitives.csg import CSGSphereSubtraction
from src.manifold_engine.core.data_structures import WavePacket3D

def test_csg_subtraction_logic():
    device = torch.device("cpu")
    
    # Sphere A: (0,0,0), R=1
    # Sphere B: (0,1,0), R=1
    sphere_a = AnalyticSphere3D(center=[0.0, 0.0, 0.0], radius=1.0, ior=1.5, device=device)
    sphere_b = AnalyticSphere3D(center=[0.0, 1.0, 0.0], radius=1.0, ior=1.5, device=device)
    
    csg = CSGSphereSubtraction(sphere_a, sphere_b, device=device)
    
    # Test Points
    # 1. Inside A, Outside B -> Hit
    # 2. Inside A, Inside B -> Miss (Hole)
    # 3. Outside A -> Miss
    
    origins = torch.tensor([
        [0.0, -0.5, -5.0], # 1. Bottom center
        [0.0, 0.8, -5.0],  # 2. Top center (in hole)
        [0.0, -2.0, -5.0]  # 3. Outside
    ], device=device)
    
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand_as(origins)
    
    query = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(3, 1),
        wavelengths=torch.ones(3, 1),
        optical_depth=torch.zeros(3, 1),
        phase=torch.zeros(3, 1),
        amplitude=torch.ones(3, 1),
        coherence_mask=torch.ones(3, 1),
        lumen_accum=torch.ones(3, 1),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(3, device=device)
    routing = csg.query_manifold(query, lod)
    
    hits = routing.hit_mask
    
    assert hits[0].item() == True, "Should hit A outside B"
    assert hits[1].item() == False, "Should miss A inside B (Hole)"
    assert hits[2].item() == False, "Should miss outside A"
    
    # Check Normals
    # Hit 1: Normal should be approx (0, -1, 0) or similar (pointing out of A)
    # Actually, at (0, -0.5, -5) firing +Z, hit is at (0, -0.5, -sqrt(1 - 0.5^2)) = (0, -0.5, -0.866)
    # Normal at hit: (0, -0.5, -0.866).
    
    normal_1 = routing.surface_normal[0]
    expected_z = -np.sqrt(1 - 0.5**2)
    expected_normal = torch.tensor([0.0, -0.5, expected_z], device=device)
    expected_normal = expected_normal.to(dtype=normal_1.dtype)
    expected_normal /= torch.norm(expected_normal)
    
    assert torch.allclose(normal_1, expected_normal, atol=1e-4)

if __name__ == "__main__":
    test_csg_subtraction_logic()
