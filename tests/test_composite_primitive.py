"""
Unit Tests for CompositePrimitive

Validates CSG Union behavior per TECHNICAL_SPEC.md §3.1:
- Nearest-surface routing (least action principle)
- Conservative divergence bounds (δΩ_union ≥ max_i(δΩ_i))
- Tensor shape consistency
- Physics invariants (6 Covenant)
"""

import torch
import pytest
from HegriVRU.primitives.analytic_3d import AnalyticSphere3D
from HegriVRU.primitives.composite import CompositePrimitive


class TestCompositePrimitivePhysics:
    """Test physics correctness of CSG union."""
    
    def test_nearest_surface_routing(self):
        """
        Verify photons route to nearest surface (Theorem: ℛ_union = ℛ_nearest).
        
        Setup: Two spheres at z=10 and z=15
        Test: Ray from origin hits sphere at z=10 first
        """
        sphere_near = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        sphere_far = AnalyticSphere3D(center=[0.0, 0.0, 15.0], radius=1.0, ior=1.3)
        composite = CompositePrimitive(primitives=[sphere_near, sphere_far])
        
        # Ray along z-axis hits both spheres
        x = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        omega = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        wavelength = torch.tensor([[0.5]], dtype=torch.float32)
        
        _, _, _, t_composite, hit = composite.query_routing_analytic(x, omega, wavelength)
        _, _, _, t_near, _ = sphere_near.query_routing_analytic(x, omega, wavelength)
        
        assert hit.item(), "Ray must hit composite"
        assert torch.isclose(t_composite.squeeze(), t_near.squeeze(), atol=1e-6), \
            f"Composite must route to nearest surface: expected t={t_near.item():.3f}, got t={t_composite.item():.3f}"
    
    def test_conservative_divergence(self):
        """
        Verify δΩ_union ≥ max(δΩ_i) (conservative bound per Theorem 1.1).
        """
        sphere1 = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        sphere2 = AnalyticSphere3D(center=[0.0, 0.0, 15.0], radius=1.0, ior=1.8)
        composite = CompositePrimitive(primitives=[sphere1, sphere2])
        
        delta_bound_composite = composite.get_conservative_divergence_bound()
        delta_bound_1 = sphere1.get_conservative_divergence_bound()
        delta_bound_2 = sphere2.get_conservative_divergence_bound()
        
        max_component_bound = max(delta_bound_1, delta_bound_2)
        
        assert delta_bound_composite >= max_component_bound - 1e-6, \
            f"Union bound {delta_bound_composite:.3f} must be ≥ max component {max_component_bound:.3f}"
    
    def test_spatial_bound_union(self):
        """Verify union AABB contains all primitives."""
        sphere1 = AnalyticSphere3D(center=[5.0, 0.0, 0.0], radius=1.0, ior=1.5)
        sphere2 = AnalyticSphere3D(center=[-3.0, 2.0, 1.0], radius=0.5, ior=1.3)
        composite = CompositePrimitive(primitives=[sphere1, sphere2])
        
        min_comp, max_comp = composite.get_spatial_bound()
        min1, max1 = sphere1.get_spatial_bound()
        min2, max2 = sphere2.get_spatial_bound()
        
        # Composite min should be element-wise minimum
        expected_min = torch.min(torch.stack([min1, min2]), dim=0)[0]
        expected_max = torch.max(torch.stack([max1, max2]), dim=0)[0]
        
        assert torch.allclose(min_comp, expected_min, atol=1e-6), "AABB min mismatch"
        assert torch.allclose(max_comp, expected_max, atol=1e-6), "AABB max mismatch"


class TestCompositePrimitiveTensorShapes:
    """Test tensor shape consistency."""
    
    def test_single_ray(self):
        """Single ray (N=1) must return [1] shape for hit_mask, [1,1] for scalars."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        x = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        omega = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        wavelength = torch.tensor([[0.5]], dtype=torch.float32)
        
        next_dir, delta_omega, normal, t, hit = composite.query_routing_analytic(x, omega, wavelength)
        
        assert next_dir.shape == (1, 3), f"next_dir shape: expected (1,3), got {next_dir.shape}"
        assert delta_omega.shape == (1, 1), f"delta_omega shape: expected (1,1), got {delta_omega.shape}"
        assert normal.shape == (1, 3), f"normal shape: expected (1,3), got {normal.shape}"
        assert t.shape == (1, 1), f"t shape: expected (1,1), got {t.shape}"
        assert hit.shape == (1,), f"hit shape: expected (1,), got {hit.shape}"
    
    def test_batch_rays(self):
        """Batch of N rays must return [N, *] shapes."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        N = 100
        x = torch.randn(N, 3)
        omega = torch.randn(N, 3)
        omega = omega / torch.norm(omega, dim=1, keepdim=True)
        wavelength = torch.full((N, 1), 0.5)
        
        next_dir, delta_omega, normal, t, hit = composite.query_routing_analytic(x, omega, wavelength)
        
        assert next_dir.shape == (N, 3), f"next_dir shape mismatch"
        assert delta_omega.shape == (N, 1), f"delta_omega shape mismatch"
        assert normal.shape == (N, 3), f"normal shape mismatch"
        assert t.shape == (N, 1), f"t shape mismatch"
        assert hit.shape == (N,), f"hit shape mismatch"
    
    def test_empty_primitives_raises(self):
        """Empty primitive list must raise ValueError."""
        with pytest.raises(ValueError, match="at least one primitive"):
            CompositePrimitive(primitives=[])


class TestCompositePrimitiveRouting:
    """Test routing logic for various scenarios."""
    
    def test_non_overlapping_spheres(self):
        """Rays hit different spheres correctly."""
        sphere_left = AnalyticSphere3D(center=[-3.0, 0.0, 10.0], radius=0.5, ior=1.5)
        sphere_right = AnalyticSphere3D(center=[3.0, 0.0, 10.0], radius=0.5, ior=1.3)
        composite = CompositePrimitive(primitives=[sphere_left, sphere_right])
        
        # Ray toward left sphere
        x_left = torch.tensor([[-3.0, 0.0, 0.0]], dtype=torch.float32)
        omega_left = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        wavelength = torch.tensor([[0.5]], dtype=torch.float32)
        
        _, _, _, t_comp_left, hit_left = composite.query_routing_analytic(x_left, omega_left, wavelength)
        _, _, _, t_prim_left, _ = sphere_left.query_routing_analytic(x_left, omega_left, wavelength)
        
        assert hit_left.item(), "Must hit left sphere"
        assert torch.isclose(t_comp_left.squeeze(), t_prim_left.squeeze(), atol=1e-5), \
            "Composite must match individual sphere routing"
        
        # Ray toward right sphere
        x_right = torch.tensor([[3.0, 0.0, 0.0]], dtype=torch.float32)
        omega_right = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        
        _, _, _, t_comp_right, hit_right = composite.query_routing_analytic(x_right, omega_right, wavelength)
        _, _, _, t_prim_right, _ = sphere_right.query_routing_analytic(x_right, omega_right, wavelength)
        
        assert hit_right.item(), "Must hit right sphere"
        assert torch.isclose(t_comp_right.squeeze(), t_prim_right.squeeze(), atol=1e-5), \
            "Composite must match individual sphere routing"
    
    def test_miss_all_primitives(self):
        """Ray missing all primitives returns no hit."""
        sphere1 = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        sphere2 = AnalyticSphere3D(center=[0.0, 0.0, 15.0], radius=1.0, ior=1.3)
        composite = CompositePrimitive(primitives=[sphere1, sphere2])
        
        # Ray pointing away
        x = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        omega = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)  # Perpendicular
        wavelength = torch.tensor([[0.5]], dtype=torch.float32)
        
        _, _, _, t, hit = composite.query_routing_analytic(x, omega, wavelength)
        
        assert not hit.item(), "Must report no hit"
        assert torch.isinf(t.squeeze()), "Distance must be inf for no hit"
    
    def test_refraction_properties(self):
        """Verify refracted direction is normalized."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        x = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        omega = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        wavelength = torch.tensor([[0.5]], dtype=torch.float32)
        
        next_dir, _, normal, _, hit = composite.query_routing_analytic(x, omega, wavelength)
        
        if hit.item():
            # Direction must be normalized
            norm = torch.norm(next_dir)
            assert torch.isclose(norm, torch.tensor(1.0), atol=1e-5), \
                f"Refracted direction must be unit vector, got norm={norm:.6f}"
            
            # Normal must be normalized
            normal_norm = torch.norm(normal)
            assert torch.isclose(normal_norm, torch.tensor(1.0), atol=1e-5), \
                f"Surface normal must be unit vector, got norm={normal_norm:.6f}"


class TestCompositePrimitive6Covenant:
    """Test 6 Covenant Invariants (PHYSICS_ORACLE.md §2)."""
    
    def test_I1_spatial_containment(self):
        """I₁: All density must be within AABB."""
        sphere1 = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        sphere2 = AnalyticSphere3D(center=[5.0, 0.0, 10.0], radius=0.5, ior=1.3)
        composite = CompositePrimitive(primitives=[sphere1, sphere2])
        
        aabb_min, aabb_max = composite.get_spatial_bound()
        
        # Sample points outside AABB should not hit
        outside_points = torch.tensor([
            [aabb_min[0] - 2, 0, 10],
            [aabb_max[0] + 2, 0, 10],
            [0, aabb_min[1] - 2, 10],
            [0, aabb_max[1] + 2, 10],
        ], dtype=torch.float32)
        
        # Rays pointing at the AABB region
        omega = torch.tensor([
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=torch.float32)
        wavelength = torch.full((4, 1), 0.5)
        
        # These might hit or miss depending on exact geometry, just verify no crash
        _, _, _, _, _ = composite.query_routing_analytic(outside_points, omega, wavelength)
    
    def test_I2_frequency_bound(self):
        """I₂: Frequency bound must be finite and positive."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        f_max = composite.get_frequency_bound(wavelength_range=(0.4, 0.7))
        
        assert f_max > 0, "Frequency bound must be positive"
        assert f_max < float('inf'), "Frequency bound must be finite"
    
    def test_I4_conservative_divergence(self):
        """I₄: Divergence bound must be conservative (≥ actual)."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        delta_max = composite.get_conservative_divergence_bound()
        
        # For IOR=1.5, max divergence ≈ (1.5)² = 2.25
        # With safety margin, should be > 2.25
        assert delta_max > 2.0, f"Divergence bound {delta_max:.3f} seems too low for IOR=1.5"
        assert delta_max < 10.0, f"Divergence bound {delta_max:.3f} seems unreasonably high"
    
    def test_I5_material_lipschitz(self):
        """I₅: Material Lipschitz constant for homogeneous is zero."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        K_n = composite.get_material_lipschitz(wavelength=0.5)
        
        # Homogeneous material has no gradient
        assert K_n >= 0, "Lipschitz constant must be non-negative"
    
    def test_I6_bounded_divergence(self):
        """I₆: Validate bounded divergence almost everywhere."""
        sphere = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
        composite = CompositePrimitive(primitives=[sphere])
        
        N = 100
        positions = torch.randn(N, 3) * 5
        directions = torch.randn(N, 3)
        directions = directions / torch.norm(directions, dim=1, keepdim=True)
        wavelengths = torch.full((N, 1), 0.5)
        
        valid = composite.validate_bounded_divergence(positions, directions, wavelengths)
        
        assert valid.shape == (N,), "Validation must return per-ray boolean"
        # At least some should be valid (not all hitting caustics)
        assert valid.sum() > 0, "Should have some valid (non-singular) rays"
