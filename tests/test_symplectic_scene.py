"""
Test Symplectic Scene Oracle
============================

Verifies the scene-level orchestration of Phase Topology GI.
"""

import torch
import sys
import os
from pathlib import Path

# Add path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.manifold_engine.distillery.symplectic_scene import SymplecticSceneOracle
from src.manifold_engine.core.data_structures import WavePacket3D, AABB
from src.primitives.analytic_3d import AnalyticSphere3D
from src.oracles.analytic import AnalyticSnellOracle3D

def test_symplectic_scene():
    print("="*60)
    print("Testing SymplecticSceneOracle")
    print("="*60)
    
    device = torch.device("cpu")
    
    # 1. Setup Scene
    # Sphere at (0, 0, 5) radius 1
    sphere = AnalyticSphere3D(center=[0.0, 0.0, 5.0], radius=1.0, ior=1.5, device=device)
    oracle_sphere = AnalyticSnellOracle3D(sphere, device=device)
    
    # Scene Bounds (-10 to 10)
    bounds = AABB(
        min_corner=torch.tensor([-10.0, -10.0, -10.0], device=device),
        max_corner=torch.tensor([10.0, 10.0, 10.0], device=device)
    )
    
    scene = SymplecticSceneOracle(
        primitives=[oracle_sphere],
        bounds=bounds,
        resolution=(32, 32, 32),
        device=device
    )
    
    print(f"Scene initialized with {len(scene.primitives)} primitives.")
    print(f"Topology Grid: {scene.topology.flow_density.shape}")
    
    # 2. Test Query Flow (Wave Propagation)
    print("\n[Test 1] Query Flow (Wave Propagation)")
    origins = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device) # Towards sphere
    
    query = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(1, 1),
        wavelengths=torch.ones(1, 1),
        optical_depth=torch.zeros(1, 1),
        phase=torch.zeros(1, 1),
        amplitude=torch.ones(1, 1),
        coherence_mask=torch.ones(1, 1),
        lumen_accum=torch.ones(1, 1),
        lumen_threshold=0.01,
        device=device
    )
    
    routing = scene.query_flow(query)
    print(f"  Hit: {routing.hit_mask.item()}")
    print(f"  Depth: {routing.geometric_depth.item():.4f} (Expected ~4.0)")
    
    assert routing.hit_mask.item() == True
    assert abs(routing.geometric_depth.item() - 4.0) < 0.1
    
    # 3. Test Excavate Corridors (Manifold Erosion)
    print("\n[Test 2] Excavate Corridors")
    # Emitters firing at the sphere
    emitters = query # Reuse same ray
    
    topology = scene.excavate_corridors(emitters, None)
    
    # Check if density was updated
    total_density = topology.flow_density.sum().item()
    print(f"  Total Flow Density: {total_density}")
    
    assert total_density > 0
    
    # 4. Test Paint Hitzone
    print("\n[Test 3] Paint Hitzone")
    contributors = set()
    scene.paint_hitzone(query, contributors)
    
    print(f"  Contributors found: {len(contributors)}")
    assert len(contributors) == 1
    assert sphere in contributors # Note: AnalyticSnellOracle adds the primitive, not itself
    
    print("\n" + "="*60)
    print("✅ All scene tests passed!")
    print("="*60)

if __name__ == "__main__":
    test_symplectic_scene()
