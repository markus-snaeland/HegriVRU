"""
Hologram Oracle Verification
============================

Tests the Generalized CSG system as the "Ground Truth Oracle" for the
Holographic Distillation workflow.

Verifies:
1. Event Horizon (Bounding Box) calculation.
2. Oracle Interrogation (Ray routing through complex topologies).
3. Physics Delegation (Material properties and normals).
"""

import torch
import pytest
import sys
from pathlib import Path

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D, AnalyticCylinder3D
from src.primitives.general_csg import GeneralCSGPrimitive, CSGOperation
from manifold_engine.core.data_structures import WavePacket3D

def create_wave_packet(origins, directions, device):
    return WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(len(origins), 1),
        wavelengths=torch.ones(len(origins), 1) * 0.5,
        optical_depth=torch.zeros(len(origins), 1),
        phase=torch.zeros(len(origins), 1),
        amplitude=torch.ones(len(origins), 1),
        coherence_mask=torch.ones(len(origins), 1),
        lumen_accum=torch.ones(len(origins), 1),
        lumen_threshold=0.01,
        device=device
    )

def test_csg_union_bounds():
    """Verify A+B bounds are Union(A, B)."""
    device = torch.device('cpu')
    
    # Sphere at [-2, 0, 0] radius 1 -> [-3, -1]
    s = AnalyticSphere3D([-2, 0, 0], 1.0, 1.5, device=device)
    # Box at [2, 0, 0] size 2 -> [1, 3]
    b = AnalyticBox3D([1, -1, -1], [3, 1, 1], 1.5, device=device)
    
    csg = GeneralCSGPrimitive(s, b, CSGOperation.UNION)
    
    bounds = csg.get_spatial_bound()
    
    assert bounds.min_corner[0] == -3.0
    assert bounds.max_corner[0] == 3.0

def test_csg_intersection_lens():
    """Verify Intersection (Lens shape)."""
    device = torch.device('cpu')
    
    # Two overlapping spheres
    s1 = AnalyticSphere3D([0, 0, -0.5], 1.0, 1.5, device=device) # [-1, 0.5] z
    s2 = AnalyticSphere3D([0, 0, 0.5], 1.0, 1.5, device=device)  # [-0.5, 1.5] z
    
    # Intersection range z: [-0.5, 0.5]
    lens = GeneralCSGPrimitive(s1, s2, CSGOperation.INTERSECT)
    
    # Trace ray through center
    origins = torch.tensor([[0.0, 0.0, -2.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = lens.query_manifold(wp, torch.ones(1))
    
    # Should hit at z = -0.5 (Front of S2? No, Intersection starts at max(entry1, entry2))
    # S1 entry: -1.5. S2 entry: -0.5.
    # Start of intersection: -0.5.
    
    assert res.hit_mask[0].item() is True
    depth = res.geometric_depth[0].item()
    # Hit point z = -2 + depth
    hit_z = -2.0 + depth
    
    assert abs(hit_z - (-0.5)) < 1e-4

def test_csg_difference_hole():
    """Verify Difference (Drilled hole)."""
    device = torch.device('cpu')
    
    # Box from z=0 to z=2
    box = AnalyticBox3D([-1, -1, 0], [1, 1, 2], 1.5, device=device)
    
    # Cylinder along Z, radius 0.5
    # Make it longer than box to cut through
    cyl = AnalyticCylinder3D([0,0,1], [0,0,1], 0.5, 4.0, 1.0, device=device)
    
    part = GeneralCSGPrimitive(box, cyl, CSGOperation.DIFFERENCE)
    
    # 1. Trace ray hitting the box body (not hole)
    # x=0.8, y=0.
    origins = torch.tensor([[0.8, 0.0, -1.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = part.query_manifold(wp, torch.ones(1))
    assert res.hit_mask[0].item() is True
    # Should hit box at z=0
    assert abs((-1.0 + res.geometric_depth[0].item()) - 0.0) < 1e-4
    
    # 2. Trace ray through the hole (should miss)
    # x=0.0, y=0.
    origins = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = part.query_manifold(wp, torch.ones(1))
    # It should pass through the hole.
    # Wait, query_manifold returns next surface intersection.
    # The hole is empty space.
    # So the ray travels through.
    # Does it hit the "inside" of the box?
    # query_manifold finds the first surface hit.
    # Box entry is at z=0. Cylinder entry at z=-1. Cylinder exit at z=3.
    # Box interval: [0, 2]. Cylinder interval: [-1, 3].
    # Box - Cyl: [0, 2] - [-1, 3] = Empty.
    # So ray should NOT hit anything.
    
    assert res.hit_mask[0].item() is False

def test_csg_normal_delegation():
    """Verify normal direction for Difference operation."""
    device = torch.device('cpu')
    
    # Sphere
    s = AnalyticSphere3D([0,0,0], 1.0, 1.5, device=device)
    
    # Cut a box out of the top half (z > 0.5)
    b = AnalyticBox3D([-2,-2, 0.5], [2,2,2], 1.0, device=device)
    
    # Result: Sphere with flat top
    cut_sphere = GeneralCSGPrimitive(s, b, CSGOperation.DIFFERENCE)
    
    # Ray hitting the flat top from above
    origins = torch.tensor([[0.0, 0.0, 2.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = cut_sphere.query_manifold(wp, torch.ones(1))
    
    assert res.hit_mask[0].item() is True
    
    # Hit should be at z=0.5 (the box surface)
    # Ray enters sphere at z=1. But z>0.5 is removed.
    # So first hit is z=0.5.
    hit_z = 2.0 - res.geometric_depth[0].item()
    assert abs(hit_z - 0.5) < 1e-4
    
    # Normal should point UP (out of the resulting shape).
    # We hit the Box (B). Box normal at bottom face points DOWN (-Z).
    # Difference logic says: Flip B normal.
    # So Normal should be +Z.
    
    nz = res.surface_normal[0, 2].item()
    assert nz > 0.9, f"Normal should be +Z, got {res.surface_normal[0]}"

def test_nested_csg_union():
    """Verify nested CSG: (A+B)+C with disjoint A, B."""
    device = torch.device('cpu')
    
    # Three disjoint spheres
    s1 = AnalyticSphere3D([-3, 0, 0], 1.0, 1.5, device=device)  # x: [-4, -2]
    s2 = AnalyticSphere3D([0, 0, 0], 1.0, 1.5, device=device)   # x: [-1, 1]
    s3 = AnalyticSphere3D([3, 0, 0], 1.0, 1.5, device=device)   # x: [2, 4]
    
    # (s1 + s2) + s3
    union_12 = GeneralCSGPrimitive(s1, s2, CSGOperation.UNION, device=device)
    union_123 = GeneralCSGPrimitive(union_12, s3, CSGOperation.UNION, device=device)
    
    # Bounds should span all three
    bounds = union_123.get_spatial_bound()
    assert bounds.min_corner[0].item() == -4.0
    assert bounds.max_corner[0].item() == 4.0
    
    # Ray through s2 (middle)
    origins = torch.tensor([[0.0, 0.0, -5.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = union_123.query_manifold(wp, torch.ones(1))
    assert res.hit_mask[0].item() is True
    
    # Should hit at z=-1 (front of s2)
    hit_z = -5.0 + res.geometric_depth[0].item()
    assert abs(hit_z - (-1.0)) < 1e-4


def test_material_propagation():
    """Verify material_id is correctly propagated from child."""
    device = torch.device('cpu')
    
    # Sphere with material_id=5
    s = AnalyticSphere3D([0, 0, 0], 1.0, 1.5, material_id=5, device=device)
    
    # Box with material_id=10
    b = AnalyticBox3D([-2, -2, -2], [2, 2, 0], 1.5, material_id=10, device=device)
    
    # Difference: Sphere - Box (cuts bottom half)
    csg = GeneralCSGPrimitive(s, b, CSGOperation.DIFFERENCE, device=device)
    
    # CSG should inherit material_id from left (sphere)
    assert csg.material_id_val == 5
    
    # Ray hitting the sphere surface (top)
    origins = torch.tensor([[0.0, 0.0, 5.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = csg.query_manifold(wp, torch.ones(1))
    
    # Material ID should be from sphere (5)
    assert res.material_id[0].item() == 5


def test_physics_placeholder():
    """Verify CSG returns valid placeholder physics values."""
    device = torch.device('cpu')
    
    # Sphere
    s = AnalyticSphere3D([0, 0, 0], 1.0, 1.5, device=device)
    
    # Box
    b = AnalyticBox3D([-2, -2, -2], [2, 2, -0.5], 1.5, device=device)
    
    # Difference
    csg = GeneralCSGPrimitive(s, b, CSGOperation.DIFFERENCE, device=device)
    
    # Ray hitting the curved sphere surface
    origins = torch.tensor([[0.0, 0.0, 5.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = csg.query_manifold(wp, torch.ones(1))
    
    # NOTE: Physics delegation is deferred. CSG returns placeholder values.
    # The Oracle handles phase evolution using geometric_depth.
    # delta_omega = 1.0 (placeholder, no divergence change)
    delta = res.delta_omega[0].item()
    assert delta == 1.0, f"Expected placeholder delta_omega=1.0, got {delta}"
    
    # phase_shift and optical_path_length should be 0 (Oracle computes these)
    assert res.phase_shift[0].item() == 0.0
    assert res.optical_path_length[0].item() == 0.0


def test_cone_primitive():
    """Test AnalyticCone3D basic functionality."""
    from src.primitives.analytic_3d import AnalyticCone3D
    import math
    
    device = torch.device('cpu')
    
    # Cone with apex at origin, pointing +Z, 30 degree half-angle, height 2
    cone = AnalyticCone3D(
        apex=[0, 0, 0],
        axis=[0, 0, 1],
        half_angle=math.pi/6,  # 30 degrees
        height=2.0,
        ior=1.5,
        device=device
    )
    
    # Check bounds
    bounds = cone.get_spatial_bound()
    assert bounds.min_corner[2].item() < 0.1  # Near apex
    assert bounds.max_corner[2].item() > 1.9  # Past base
    
    # Ray along axis should hit
    origins = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    wp = create_wave_packet(origins, directions, device)
    
    res = cone.query_manifold(wp, torch.ones(1))
    
    # Should hit at apex (z=0) or very close
    assert res.hit_mask[0].item() is True
    hit_z = -1.0 + res.geometric_depth[0].item()
    assert hit_z >= -0.1, f"Expected hit near apex, got z={hit_z}"


def test_conservative_divergence_bound():
    """Verify conservative divergence bound delegates to children."""
    device = torch.device('cpu')
    
    # Sphere has non-trivial divergence bound
    s = AnalyticSphere3D([0, 0, 0], 1.0, 1.5, device=device)
    # Box has divergence bound = 1.0
    b = AnalyticBox3D([-1, -1, -1], [1, 1, 1], 1.5, device=device)
    
    csg = GeneralCSGPrimitive(s, b, CSGOperation.UNION, device=device)
    
    from manifold_engine.core.data_structures import AABB
    region = AABB(torch.tensor([-2., -2., -2.]), torch.tensor([2., 2., 2.]))
    
    bound = csg.get_conservative_divergence_bound(region)
    
    # Should be max of children
    s_bound = s.get_conservative_divergence_bound(region)
    b_bound = b.get_conservative_divergence_bound(region)
    
    assert bound == max(s_bound, b_bound)


if __name__ == "__main__":
    test_csg_union_bounds()
    test_csg_intersection_lens()
    test_csg_difference_hole()
    test_csg_normal_delegation()
    test_nested_csg_union()
    test_material_propagation()
    test_physics_placeholder()
    test_cone_primitive()
    test_conservative_divergence_bound()
    print("All tests passed!")

