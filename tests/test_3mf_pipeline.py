"""
Integration Test for 3MF/Mesh Pipeline
======================================

Tests the full flow from Mesh -> Convex Decomposition -> Compound Primitive -> Wave Routing.
Used for training data generation (Oracle), NOT rendering.
"""

import torch
import numpy as np
import trimesh
import pytest
import sys
from pathlib import Path

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.alchemy.transmutation import decompose_to_convex, compute_adjacency_graph
from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive
from src.primitives.material_compound import MaterialCompoundPrimitive
from src.manifold_engine.core.data_structures import WavePacket3D

def create_split_cube():
    """
    Create two cubes sitting next to each other, sharing a face.
    This simulates a decomposed rectangular prism.
    """
    # Cube 1: [-1, -1, -1] to [0, 1, 1]
    c1 = trimesh.creation.box(extents=[1, 2, 2], transform=trimesh.transformations.translation_matrix([-0.5, 0, 0]))
    
    # Cube 2: [0, -1, -1] to [1, 1, 1]
    c2 = trimesh.creation.box(extents=[1, 2, 2], transform=trimesh.transformations.translation_matrix([0.5, 0, 0]))
    
    return [c1, c2]

def test_convex_decomposition_logic():
    """
    Test that we can identify the shared face between two boxes.
    """
    meshes = create_split_cube()
    
    # Compute adjacency
    adj = compute_adjacency_graph(meshes)
    
    # Expect node 0 and 1 to be connected
    assert adj.has_edge(0, 1)
    
def test_material_compound_routing():
    """
    Propagate a wave packet through the split cube.
    It should enter Cube 1, cross the boundary to Cube 2, and exit Cube 2.
    Total geometric depth should be 2.0.
    """
    device = torch.device("cpu")
    meshes = create_split_cube()
    
    # Create primitives
    prims = []
    for m in meshes:
        prims.append(ConvexPolyhedronPrimitive(m.vertices, m.faces, m.face_normals, material_id=1))
        
    adj = compute_adjacency_graph(meshes)
    compound = MaterialCompoundPrimitive(prims, adj)
    
    # Create a ray
    # Origin: [-2, 0, 0] aiming +X
    # Should hit entry at x=-1, internal at x=0, exit at x=1.
    # Total depth inside = 2.0
    
    origins = torch.tensor([[-2.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    directions = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros((1, 1)),
        wavelengths=torch.zeros((1, 5)),
        optical_depth=torch.zeros((1, 1)),
        phase=torch.zeros((1, 1)),
        amplitude=torch.zeros((1, 5)),
        coherence_mask=torch.zeros((1, 1)),
        lumen_accum=torch.zeros((1, 5)),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(1)
    result = compound.query_manifold(packet, lod)
    
    # Check hit
    assert result.hit_mask[0].item() is True
    
    # Check geometric depth
    # Depth should be roughly 2.0
    depth = result.geometric_depth[0].item()
    assert abs(depth - 2.0) < 1e-4, f"Expected depth 2.0, got {depth}"
    
    # Check normal
    # Should exit at x=1 face. Normal should be +X?
    # Wait, box creation normals are outward.
    # At x=1 face, normal is +1, 0, 0.
    nx = result.surface_normal[0, 0].item()
    assert nx > 0.9, f"Expected normal +X, got {result.surface_normal[0]}"

def test_missing_compound():
    """Test ray missing the object."""
    device = torch.device("cpu")
    meshes = create_split_cube()
    prims = [ConvexPolyhedronPrimitive(m.vertices, m.faces, m.face_normals) for m in meshes]
    compound = MaterialCompoundPrimitive(prims, compute_adjacency_graph(meshes))
    
    # Ray above object
    origins = torch.tensor([[0.0, 5.0, 0.0]], dtype=torch.float32, device=device)
    directions = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros((1, 1)),
        wavelengths=torch.zeros((1, 5)),
        optical_depth=torch.zeros((1, 1)),
        phase=torch.zeros((1, 1)),
        amplitude=torch.zeros((1, 5)),
        coherence_mask=torch.zeros((1, 1)),
        lumen_accum=torch.zeros((1, 5)),
        lumen_threshold=0.01,
        device=device
    )
    
    lod = torch.ones(1)
    result = compound.query_manifold(packet, lod)
    assert result.hit_mask[0].item() is False

if __name__ == "__main__":
    test_convex_decomposition_logic()
    test_material_compound_routing()
    test_missing_compound()
    print("All tests passed!")
