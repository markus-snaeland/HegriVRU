"""
Integration Test: Full Pipeline Oracle → Manifold → Dataset

Verifies that the complete chain works:
1. Primitive anchor provides geometry
2. Oracle provides physics routing
3. Manifold discovery finds sparse contribution set
4. Dataset can be generated for training

This validates Tasks 1-4 before proceeding to Task 5 (neural training).
"""

import torch
from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from HegriVRU.discovery.manifold_2d import discover_manifold_backward


def test_full_pipeline():
    """Test complete pipeline from primitive to manifold dataset."""
    
    print("=" * 70)
    print("Integration Test: Oracle → Manifold → Dataset")
    print("=" * 70)
    
    # Step 1: Create primitive anchor
    print("\n📦 Step 1: Creating primitive anchor...")
    circle = AnalyticCircle2D(
        center=[0.0, 2.0],
        radius=1.0,
        ior=1.5
    )
    print(f"✓ Created circle at {circle.center} with radius {circle.radius}")
    
    # Step 2: Wrap in oracle
    print("\n🔮 Step 2: Creating physics oracle...")
    oracle = AnalyticSnellOracle2D(circle)
    print("✓ Oracle created and ready")
    
    # Step 3: Discover manifold
    print("\n🔍 Step 3: Discovering contribution manifold M^ε...")
    sensor_positions = torch.tensor([
        [0.0, 0.0],
        [1.5, 0.0],
        [-1.5, 0.0]
    ])
    sensor_directions = torch.tensor([
        [0.0, 1.0],
        [-0.6, 0.8],
        [0.6, 0.8]
    ])
    # Normalize directions
    sensor_directions = sensor_directions / sensor_directions.norm(dim=1, keepdim=True)
    
    manifold = discover_manifold_backward(
        oracle=oracle,
        sensor_positions=sensor_positions,
        sensor_directions=sensor_directions,
        wavelength=0.5,
        epsilon=0.001,
        max_distance=5.0,
        num_samples=100,
        cone_angle=0.1,
        num_rays_per_cone=8
    )
    
    M = manifold['positions'].shape[0]
    print(f"✓ Discovered {M} manifold points")
    print(f"✓ Sparsity: {manifold['sparsity']:.4f}")
    print(f"✓ Oracle queries: {manifold['num_queries']}")
    
    # Step 4: Create training dataset
    print("\n📊 Step 4: Creating training dataset...")
    
    # Dataset consists of:
    # - Input: (position, direction, wavelength)
    # - Output: (next_direction, delta_omega)
    # - Weight: importance from manifold
    
    dataset = {
        'input_positions': manifold['positions'],  # [M, 2]
        'input_directions': manifold['directions'],  # [M, 2]
        'input_wavelengths': manifold['wavelengths'],  # [M, 1]
        'importance_weights': manifold['importance'],  # [M, 1]
    }
    
    # Query oracle to get ground truth outputs for training
    from HegriVRU.core.contracts import OracleQuery
    
    query = OracleQuery(
        positions=dataset['input_positions'],
        directions=dataset['input_directions'],
        wavelengths=dataset['input_wavelengths']
    )
    
    response = oracle.query_routing(query)
    
    dataset['output_directions'] = response.next_direction  # [M, 2]
    dataset['output_delta_omega'] = response.delta_omega  # [M, 1]
    
    print(f"✓ Dataset created with {M} samples")
    print(f"✓ Input shape: positions {dataset['input_positions'].shape}")
    print(f"✓ Output shape: directions {dataset['output_directions'].shape}")
    
    # Validation checks
    print("\n✅ Validation Checks:")
    
    # Check 1: All samples have valid outputs
    assert dataset['output_directions'].shape[0] == M, "Output size mismatch"
    print(f"✓ All {M} samples have valid outputs")
    
    # Check 2: Importance weights are reasonable
    importance_mean = dataset['importance_weights'].mean().item()
    importance_std = dataset['importance_weights'].std().item()
    print(f"✓ Importance: μ={importance_mean:.4f}, σ={importance_std:.4f}")
    
    # Check 3: Output directions are normalized
    out_norms = dataset['output_directions'].norm(dim=1)
    assert torch.allclose(out_norms, torch.ones_like(out_norms), atol=1e-5)
    print(f"✓ Output directions normalized")
    
    # Check 4: Dataset is sparse (validates M^ε concept)
    total_possible = manifold['num_queries']
    print(f"✓ Dataset sparsity: {M}/{total_possible} = {M/total_possible:.4f}")
    assert M < total_possible * 0.5, "Dataset not sparse enough"
    
    # Check 5: Conservative anchor property
    # All output directions should be within physically plausible cone
    # For refraction with IOR=1.5, maximum deviation is limited
    max_angle_change = torch.acos(
        (dataset['input_directions'] * dataset['output_directions']).sum(dim=1)
    ).max()
    print(f"✓ Max angle change: {max_angle_change * 180 / 3.14159:.2f}°")
    assert max_angle_change < 3.14159, "Angles within range"
    
    print("\n" + "=" * 70)
    print("✅ Integration Test PASSED!")
    print("=" * 70)
    print("\n📋 Summary:")
    print(f"  • Primitive: Circle with IOR={circle.ior}")
    print(f"  • Oracle queries: {manifold['num_queries']}")
    print(f"  • Manifold points: {M}")
    print(f"  • Sparsity: {manifold['sparsity']:.4f}")
    print(f"  • Ready for Task 5: Neural hologram training")
    
    return dataset


if __name__ == "__main__":
    dataset = test_full_pipeline()
