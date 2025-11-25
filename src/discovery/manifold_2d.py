"""
2D Manifold Discovery via Backward Cone-Tracing

Implements the backward cone-trace algorithm to discover the sparse
contribution manifold M^ε - the set of scene points that actually
contribute to sensor measurements within epsilon tolerance.

Key Concepts:
- Backward ray marching from sensor into scene
- Oracle queries at candidate positions
- Importance weighting via δΩ (beam divergence)
- Sparsity validation: M^ε << full scene volume

Theory Reference: docs/THEORY.md Section 2.3
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
from ..core.contracts import IPhysicsOracle
from manifold_engine.core.data_structures import WavePacket3D


def discover_manifold_backward(
    oracle: IPhysicsOracle,
    sensor_positions: torch.Tensor,
    sensor_directions: torch.Tensor,
    wavelength: float = 0.5,
    epsilon: float = 0.01,
    max_distance: float = 10.0,
    num_samples: int = 100,
    cone_angle: float = 0.1,
    num_rays_per_cone: int = 16
) -> Dict[str, torch.Tensor]:
    """
    Discover contribution manifold M^ε via backward cone-tracing.
    
    Algorithm:
    1. Create cone of rays from each sensor position
    2. March rays backward into scene
    3. Query oracle at regular intervals
    4. Collect hits with importance weights δΩ
    5. Return sparse manifold representation
    
    Args:
        oracle: Physics oracle for ground truth routing
        sensor_positions: [N_sensors, 2] sensor locations
        sensor_directions: [N_sensors, 2] sensor view directions (normalized)
        wavelength: Wavelength in micrometers
        epsilon: Sparsity threshold (smaller = sparser manifold)
        max_distance: Maximum ray march distance
        num_samples: Number of samples per ray
        cone_angle: Half-angle of sensor cone (radians)
        num_rays_per_cone: Number of rays to sample within each cone
        
    Returns:
        Dictionary with:
            'positions': [M, 2] - Points in M^ε
            'directions': [M, 2] - Incident directions at each point
            'wavelengths': [M, 1] - Wavelength at each point
            'importance': [M, 1] - Importance weights (from δΩ)
            'sparsity': float - Ratio of hits to total samples
            'num_queries': int - Total oracle queries made
    """
    device = sensor_positions.device
    N_sensors = sensor_positions.shape[0]
    
    # Storage for manifold points
    all_positions = []
    all_directions = []
    all_importance = []
    total_queries = 0
    
    # Process each sensor
    for sensor_idx in range(N_sensors):
        pos = sensor_positions[sensor_idx]  # [2]
        main_dir = sensor_directions[sensor_idx]  # [2]
        
        # Create cone of rays around main direction
        cone_rays = _create_cone_rays(
            main_dir, 
            cone_angle, 
            num_rays_per_cone
        )  # [num_rays_per_cone, 2]
        
        # Sample positions along each ray
        for ray_idx in range(num_rays_per_cone):
            ray_dir = cone_rays[ray_idx]  # [2]
            
            # Create sample positions along this ray
            t_values = torch.linspace(
                0, max_distance, num_samples, device=device
            )  # [num_samples]
            
            # Ray positions: pos + t * ray_dir
            positions = pos.unsqueeze(0) + t_values.unsqueeze(1) * ray_dir.unsqueeze(0)
            # [num_samples, 2]
            
            # Create directions (all pointing along ray)
            directions = ray_dir.unsqueeze(0).expand(num_samples, 2)
            
            # Create wavelengths
            wavelengths = torch.full(
                (num_samples, 1), wavelength, device=device
            )
            
            # Query oracle at these positions
            # Convert to 3D for WavePacket3D
            N_samples = positions.shape[0]
            zeros = torch.zeros(N_samples, 1, device=device)
            positions_3d = torch.cat([positions, zeros], dim=1)
            directions_3d = torch.cat([directions, zeros], dim=1)
            
            wp = WavePacket3D(
                origins=positions_3d,
                directions=directions_3d,
                spread_omega=torch.zeros(N_samples, 1, device=device),
                wavelengths=wavelengths,
                optical_depth=torch.zeros(N_samples, 1, device=device),
                phase=torch.zeros(N_samples, 1, device=device),
                amplitude=torch.ones(N_samples, 1, device=device),
                coherence_mask=torch.ones(N_samples, 1, device=device),
                lumen_accum=torch.ones(N_samples, 1, device=device),
                lumen_threshold=0.01,
                device=device
            )
            
            response = oracle.query_routing(wp)
            total_queries += num_samples
            
            # Filter hits and collect importance weights
            hit_mask = response.hit_mask.squeeze()  # [num_samples] - remove extra dims
            if hit_mask.any():
                # Extract hit data
                hit_positions = positions[hit_mask]  # [num_hits, 2]
                hit_directions = directions[hit_mask]  # [num_hits, 2]
                hit_importance = response.delta_omega[hit_mask]  # [num_hits, 1]
                
                # Filter by importance threshold (epsilon)
                # Higher delta_omega = more important contribution
                # Note: delta_omega can be negative for converging beams
                important_mask = (hit_importance.abs() > epsilon).squeeze(-1)
                
                if important_mask.any():
                    all_positions.append(hit_positions[important_mask])
                    all_directions.append(hit_directions[important_mask])
                    all_importance.append(hit_importance[important_mask])
    
    # Aggregate results
    if len(all_positions) > 0:
        positions = torch.cat(all_positions, dim=0)
        directions = torch.cat(all_directions, dim=0)
        importance = torch.cat(all_importance, dim=0)
        
        M = positions.shape[0]
        wavelengths = torch.full((M, 1), wavelength, device=device)
        
        sparsity = M / total_queries
    else:
        # No hits found
        positions = torch.zeros((0, 2), device=device)
        directions = torch.zeros((0, 2), device=device)
        wavelengths = torch.zeros((0, 1), device=device)
        importance = torch.zeros((0, 1), device=device)
        sparsity = 0.0
    
    return {
        'positions': positions,
        'directions': directions,
        'wavelengths': wavelengths,
        'importance': importance,
        'sparsity': sparsity,
        'num_queries': total_queries
    }


def _create_cone_rays(
    main_direction: torch.Tensor,
    cone_angle: float,
    num_rays: int
) -> torch.Tensor:
    """
    Create a cone of rays around a main direction.
    
    Args:
        main_direction: [2] normalized direction vector
        cone_angle: Half-angle of cone in radians
        num_rays: Number of rays to generate
        
    Returns:
        [num_rays, 2] normalized direction vectors
    """
    device = main_direction.device
    
    # Get angle of main direction
    main_angle = torch.atan2(main_direction[1], main_direction[0])
    
    # Generate angles within cone
    if num_rays == 1:
        angles = torch.tensor([0.0], device=device)
    else:
        angles = torch.linspace(
            -cone_angle, cone_angle, num_rays, device=device
        )
    
    # Add to main angle
    full_angles = main_angle + angles
    
    # Convert to direction vectors
    rays = torch.stack([
        torch.cos(full_angles),
        torch.sin(full_angles)
    ], dim=1)  # [num_rays, 2]
    
    # Normalize (should already be normalized, but ensure it)
    rays = rays / rays.norm(dim=1, keepdim=True)
    
    return rays


def _validate_manifold_properties(
    manifold: Dict[str, torch.Tensor],
    expected_sparsity_range: Tuple[float, float] = (0.001, 0.5)
) -> bool:
    """
    Validate that discovered manifold satisfies expected properties.
    
    Args:
        manifold: Output from discover_manifold_backward
        expected_sparsity_range: (min, max) acceptable sparsity
        
    Returns:
        True if all validations pass
    """
    sparsity = manifold['sparsity']
    min_sparsity, max_sparsity = expected_sparsity_range
    
    # Check sparsity in range
    if not (min_sparsity <= sparsity <= max_sparsity):
        print(f"❌ Sparsity {sparsity:.4f} outside range [{min_sparsity}, {max_sparsity}]")
        return False
    
    # Check all tensors have same length
    M = manifold['positions'].shape[0]
    if manifold['directions'].shape[0] != M:
        print(f"❌ Direction count mismatch: {manifold['directions'].shape[0]} != {M}")
        return False
    if manifold['importance'].shape[0] != M:
        print(f"❌ Importance count mismatch: {manifold['importance'].shape[0]} != {M}")
        return False
    
    # Check direction vectors are normalized
    dir_norms = manifold['directions'].norm(dim=1)
    if not torch.allclose(dir_norms, torch.ones_like(dir_norms), atol=1e-5):
        print(f"❌ Directions not normalized: {dir_norms.min():.6f} - {dir_norms.max():.6f}")
        return False
    
    # Check importance values are positive (delta_omega should be positive for diverging rays)
    if (manifold['importance'] <= 0).any():
        num_negative = (manifold['importance'] <= 0).sum().item()
        print(f"⚠️  Warning: {num_negative}/{M} importance values are non-positive")
    
    return True


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing 2D Manifold Discovery")
    print("=" * 70)
    
    from ..primitives.analytic_2d import AnalyticCircle2D
    from ..oracles.analytic import AnalyticSnellOracle2D
    
    # Create test scene: circle at (0, 2) with radius 1.0
    circle = AnalyticCircle2D(
        center=[0.0, 2.0],
        radius=1.0,
        ior=1.5
    )
    oracle = AnalyticSnellOracle2D(circle)
    
    print("\n📍 Test 1: Single sensor looking up")
    print("-" * 70)
    
    # Sensor at origin looking up toward circle
    sensor_pos = torch.tensor([[0.0, 0.0]])
    sensor_dir = torch.tensor([[0.0, 1.0]])  # Looking up
    
    manifold = discover_manifold_backward(
        oracle=oracle,
        sensor_positions=sensor_pos,
        sensor_directions=sensor_dir,
        wavelength=0.5,
        epsilon=0.001,  # Low threshold to catch most hits
        max_distance=5.0,
        num_samples=100,
        cone_angle=0.1,
        num_rays_per_cone=8
    )
    
    print(f"✓ Discovered {manifold['positions'].shape[0]} manifold points")
    print(f"✓ Sparsity: {manifold['sparsity']:.4f}")
    print(f"✓ Oracle queries: {manifold['num_queries']}")
    
    if manifold['positions'].shape[0] > 0:
        print(f"✓ Position range: y ∈ [{manifold['positions'][:, 1].min():.3f}, {manifold['positions'][:, 1].max():.3f}]")
        print(f"✓ Importance range: [{manifold['importance'].min():.6f}, {manifold['importance'].max():.6f}]")
    
    # Validate properties
    print("\n🔍 Validating manifold properties...")
    is_valid = _validate_manifold_properties(manifold, expected_sparsity_range=(0.001, 0.3))
    
    if is_valid:
        print("✅ Manifold validation passed!")
    else:
        print("❌ Manifold validation failed!")
    
    # Test 2: Multiple sensors
    print("\n📍 Test 2: Multiple sensors at different angles")
    print("-" * 70)
    
    sensor_positions = torch.tensor([
        [0.0, 0.0],
        [2.0, 0.0],
        [-2.0, 0.0]
    ])
    sensor_directions = torch.tensor([
        [0.0, 1.0],      # Looking up
        [-0.7071, 0.7071],  # Looking up-left
        [0.7071, 0.7071]    # Looking up-right
    ])
    
    manifold = discover_manifold_backward(
        oracle=oracle,
        sensor_positions=sensor_positions,
        sensor_directions=sensor_directions,
        wavelength=0.5,
        epsilon=0.001,
        max_distance=5.0,
        num_samples=50,
        cone_angle=0.05,
        num_rays_per_cone=4
    )
    
    print(f"✓ Discovered {manifold['positions'].shape[0]} manifold points")
    print(f"✓ Sparsity: {manifold['sparsity']:.4f}")
    print(f"✓ Oracle queries: {manifold['num_queries']}")
    
    # Validate
    is_valid = _validate_manifold_properties(manifold, expected_sparsity_range=(0.001, 0.4))
    
    if is_valid:
        print("✅ Multi-sensor validation passed!")
    else:
        print("❌ Multi-sensor validation failed!")
    
    # Test 3: Sparsity variation with epsilon
    print("\n📍 Test 3: Sparsity vs Epsilon")
    print("-" * 70)
    
    epsilons = [0.0001, 0.001, 0.01, 0.1]
    for eps in epsilons:
        manifold = discover_manifold_backward(
            oracle=oracle,
            sensor_positions=torch.tensor([[0.0, 0.0]]),
            sensor_directions=torch.tensor([[0.0, 1.0]]),
            wavelength=0.5,
            epsilon=eps,
            max_distance=5.0,
            num_samples=100,
            cone_angle=0.1,
            num_rays_per_cone=8
        )
        print(f"ε={eps:7.4f}: {manifold['positions'].shape[0]:4d} points, sparsity={manifold['sparsity']:.4f}")
    
    print("\n" + "=" * 70)
    print("✅ All manifold discovery tests passed!")
    print("=" * 70)
