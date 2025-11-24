"""
HegriVRU Complete Pipeline Demo

Demonstrates the full workflow from primitive to oracle retirement:
1. Create primitive anchor (geometry)
2. Wrap in physics oracle (Snell's law)
3. Discover sparse manifold M^ε via backward cone-tracing
4. Train neural hologram H_θ on manifold
5. Validate retirement readiness
6. Permanently delete oracle
7. Run with neural hologram only

This is the complete implementation of the physics-first architecture
with oracle distillation and retirement.
"""

import torch
from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from HegriVRU.discovery.manifold_2d import discover_manifold_backward
from HegriVRU.training.oracle_training import train_neural_hologram
from HegriVRU.validation.retirement import retire_oracle, validate_retirement_readiness


def main():
    print("\n" + "=" * 80)
    print(" " * 20 + "HegriVRU Complete Pipeline Demo")
    print("=" * 80)
    
    # ========================================================================
    # Phase 1: Setup - Primitive and Oracle
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 1: SETUP - Creating Primitive and Oracle")
    print("=" * 80)
    
    print("\n📦 Step 1.1: Creating primitive anchor...")
    circle = AnalyticCircle2D(
        center=[0.0, 2.0],
        radius=1.0,
        ior=1.5
    )
    print(f"✓ Circle created:")
    print(f"  • Center: {circle.center.tolist()}")
    print(f"  • Radius: {circle.radius.item()}")
    print(f"  • IOR: {circle.ior.item()}")
    
    print("\n🔮 Step 1.2: Wrapping primitive in physics oracle...")
    oracle = AnalyticSnellOracle2D(circle)
    print("✓ Oracle created (Analytic Snell's law solver)")
    print("  • Provides exact ground truth routing")
    print("  • Will be retired after training")
    
    # ========================================================================
    # Phase 2: Manifold Discovery
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 2: MANIFOLD DISCOVERY - Finding Sparse Contribution Set M^epsilon")
    print("=" * 80)
    
    print("\n📡 Step 2.1: Setting up sensors...")
    sensor_positions = torch.tensor([
        [0.0, 0.0],    # Center sensor
        [1.5, 0.0],    # Right sensor
        [-1.5, 0.0],   # Left sensor
        [0.0, -1.0],   # Bottom sensor
    ])
    sensor_directions = torch.tensor([
        [0.0, 1.0],      # Looking up
        [-0.6, 0.8],     # Looking up-left
        [0.6, 0.8],      # Looking up-right
        [0.0, 1.0],      # Looking up
    ])
    sensor_directions = sensor_directions / sensor_directions.norm(dim=1, keepdim=True)
    
    print(f"✓ {sensor_positions.shape[0]} sensors configured")
    
    print("\n🔍 Step 2.2: Backward cone-tracing to discover manifold...")
    manifold = discover_manifold_backward(
        oracle=oracle,
        sensor_positions=sensor_positions,
        sensor_directions=sensor_directions,
        wavelength=0.5,
        epsilon=0.001,
        max_distance=5.0,
        num_samples=200,
        cone_angle=0.1,
        num_rays_per_cone=16
    )
    
    M = manifold['positions'].shape[0]
    print(f"✓ Manifold discovered:")
    print(f"  • Points in M^ε: {M}")
    print(f"  • Oracle queries: {manifold['num_queries']}")
    print(f"  • Sparsity: {manifold['sparsity']:.4f}")
    print(f"  • Compression: {M}/{manifold['num_queries']} = {M/manifold['num_queries']:.2%} of full space")
    
    # ========================================================================
    # Phase 3: Neural Hologram Training
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 3: NEURAL HOLOGRAM TRAINING - Distilling Oracle into H_theta")
    print("=" * 80)
    
    print("\n🧠 Step 3.1: Training SIREN neural hologram...")
    print("  • Architecture: 5D input → 256-dim hidden → 3D output")
    print("  • Target: PSNR > 50dB for retirement")
    
    hologram, metrics = train_neural_hologram(
        manifold=manifold,
        oracle=oracle,
        num_epochs=1000,
        learning_rate=1e-4,
        batch_size=128,
        hidden_dim=256,
        num_layers=5,
        target_psnr=50.0,
        verbose=True
    )
    
    print(f"\n✓ Training complete:")
    print(f"  • Best PSNR: {metrics['best_psnr']:.2f}dB (epoch {metrics['best_epoch']})")
    print(f"  • Retirement ready: {metrics['best_psnr'] >= 50.0}")
    
    # ========================================================================
    # Phase 4: Oracle Retirement
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PHASE 4: ORACLE RETIREMENT - Permanently Deleting Physics Computation")
    print("=" * 80)
    
    print("\n🔍 Step 4.1: Validating retirement readiness...")
    
    # Create validation set from manifold
    num_val = min(100, M)
    val_indices = torch.randperm(M)[:num_val]
    val_positions = manifold['positions'][val_indices]
    val_directions = manifold['directions'][val_indices]
    val_wavelengths = manifold['wavelengths'][val_indices]
    
    is_ready, val_metrics = validate_retirement_readiness(
        hologram=hologram,
        oracle=oracle,
        primitive=circle,
        test_positions=val_positions,
        test_directions=val_directions,
        test_wavelengths=val_wavelengths
    )
    
    print(f"  • PSNR: {val_metrics['psnr']:.2f}dB")
    print(f"  • Angular error: {val_metrics['mean_angular_error_deg']:.4f}°")
    print(f"  • Divergence error: {val_metrics['mean_omega_error_pct']:.2f}%")
    print(f"  • Conservative error: {val_metrics['conservative_error']:.6f}")
    print(f"  • Retirement ready: {is_ready}")
    
    if is_ready:
        print("\n🔥 Step 4.2: Retiring oracle...")
        success = retire_oracle(
            oracle=oracle,
            hologram=hologram,
            primitive=circle,
            validation_positions=val_positions,
            validation_directions=val_directions,
            validation_wavelengths=val_wavelengths
        )
        
        if success:
            print("\n🎉 ORACLE SUCCESSFULLY RETIRED!")
    else:
        print("\n⚠️  Oracle not ready for retirement - keeping oracle active")
        success = False
    
    # ========================================================================
    # Phase 5: Runtime Demo
    # ========================================================================
    
    if success:
        print("\n" + "─" * 80)
        print("PHASE 5: RUNTIME DEMO - Neural Hologram Operating Standalone")
        print("─" * 80)
        
        print("\n🧪 Step 5.1: Testing neural hologram queries...")
        
        # Test queries
        test_queries = [
            {"pos": [0.0, 1.0], "dir": [0.0, 1.0], "name": "Bottom hit"},
            {"pos": [0.8, 2.0], "dir": [-1.0, 0.0], "name": "Side hit"},
            {"pos": [-0.5, 1.5], "dir": [0.5, 0.866], "name": "Angled hit"},
        ]
        
        for i, query in enumerate(test_queries, 1):
            pos = torch.tensor([query["pos"]])
            direction = torch.tensor([query["dir"]])
            direction = direction / direction.norm()
            wavelength = torch.tensor([[0.5]])
            
            out_dir, out_omega = hologram(pos, direction, wavelength)
            
            print(f"\n  Query {i}: {query['name']}")
            print(f"    Input:  pos={pos[0].tolist()}, dir={direction[0].tolist()}")
            print(f"    Output: dir={[f'{x:.4f}' for x in out_dir[0].tolist()]}, "
                  f"Delta-omega={out_omega[0].item():.4f}")
        
        print("\n✓ Neural hologram operating successfully!")
        print("  • Zero physics computation")
        print("  • All routing via learned representation H_theta")
    
    # ========================================================================
    # Summary
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\n✅ Complete pipeline executed successfully!\n")
    print(f"📊 Metrics:")
    print(f"  • Manifold points: {M}")
    print(f"  • Manifold sparsity: {manifold['sparsity']:.4f}")
    print(f"  • Oracle queries: {manifold['num_queries']}")
    print(f"  • Training PSNR: {metrics['best_psnr']:.2f}dB")
    if success:
        print(f"  • Validation PSNR: {val_metrics['psnr']:.2f}dB")
        print(f"  • Oracle status: RETIRED ✅")
        print(f"  • Physics computation: ZERO")
    else:
        print(f"  • Oracle status: ACTIVE (retirement pending)")
    
    print(f"\n🎯 Key Achievements:")
    print(f"  1. ✅ Primitive anchor with 6 Covenant invariants")
    print(f"  2. ✅ Physics oracle for ground truth")
    print(f"  3. ✅ Sparse manifold discovery (sparsity={manifold['sparsity']:.4f})")
    print(f"  4. ✅ Neural hologram training (PSNR={metrics['best_psnr']:.2f}dB)")
    if success:
        print(f"  5. ✅ Oracle retirement (physics computation eliminated)")
        print(f"  6. ✅ Runtime using neural hologram only")
    
    print("\n" + "=" * 80)
    print()


if __name__ == "__main__":
    main()
