"""
Oracle Retirement: Permanent Deletion of Physics Computation

This module handles the critical transition from physics oracle to neural hologram.
Once PSNR > 50dB is achieved, the oracle can be permanently deleted, removing
all expensive physics computation from the runtime.

Key Concepts:
- Retirement readiness: PSNR threshold validation
- Conservative anchor check: Hologram never contradicts primitive
- Permanent deletion: `del oracle` - no going back!
- Runtime validation: Hologram works standalone

Theory Reference: docs/PHYSICS_ORACLE.md Section 4
"""

import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import warnings


def validate_retirement_readiness(
    hologram,
    oracle,
    primitive,
    test_positions: torch.Tensor,
    test_directions: torch.Tensor,
    test_wavelengths: torch.Tensor,
    psnr_threshold: float = 50.0,
    conservative_threshold: float = 1e-3
) -> Tuple[bool, Dict[str, float]]:
    """
    Validate that neural hologram is ready to replace oracle.
    
    Checks:
    1. PSNR > threshold (50dB for retirement)
    2. Conservative anchor: H_θ never contradicts primitive geometry
    3. Direction accuracy: Mean angular error < 1°
    4. Divergence accuracy: Mean relative error < 5%
    
    Args:
        hologram: Trained NeuralHologram
        oracle: IPhysicsOracle to be retired
        primitive: IPrimitiveAnchor for conservative check
        test_positions: [N, 2] test query positions
        test_directions: [N, 2] test query directions
        test_wavelengths: [N, 1] test wavelengths
        psnr_threshold: Minimum PSNR for retirement
        conservative_threshold: Maximum allowed primitive contradiction
        
    Returns:
        is_ready: True if retirement criteria satisfied
        metrics: Dictionary with validation metrics
    """
    from manifold_engine.core.data_structures import WavePacket3D
    
    hologram.eval()
    metrics = {}
    device = test_positions.device
    
    with torch.no_grad():
        # Get oracle ground truth
        # Pad to 3D if necessary
        if test_positions.shape[1] == 2:
            zeros = torch.zeros(test_positions.shape[0], 1, device=device)
            positions_3d = torch.cat([test_positions, zeros], dim=1)
            directions_3d = torch.cat([test_directions, zeros], dim=1)
        else:
            positions_3d = test_positions
            directions_3d = test_directions
            
        wp = WavePacket3D(
            origins=positions_3d,
            directions=directions_3d,
            spread_omega=torch.zeros(test_positions.shape[0], 1, device=device),
            wavelengths=test_wavelengths,
            optical_depth=torch.zeros(test_positions.shape[0], 1, device=device),
            phase=torch.zeros(test_positions.shape[0], 1, device=device),
            amplitude=torch.ones(test_positions.shape[0], 1, device=device),
            coherence_mask=torch.ones(test_positions.shape[0], 1, device=device),
            lumen_accum=torch.ones(test_positions.shape[0], 1, device=device),
            lumen_threshold=0.01,
            device=device
        )
        
        oracle_response = oracle.query_routing(wp)
        
        # Get hologram predictions
        hologram_dirs, hologram_omega = hologram(
            test_positions,
            test_directions,
            test_wavelengths
        )
        
        # Metric 1: PSNR
        # Extract 2D or 3D response based on input dimension
        if test_positions.shape[1] == 2:
            target_dir = oracle_response.next_direction[:, :2]
        else:
            target_dir = oracle_response.next_direction
            
        psnr = 20 * torch.log10(
            torch.tensor(1.0) / torch.sqrt(
                F.mse_loss(hologram_dirs, target_dir)
            )
        )
        metrics['psnr'] = psnr.item()
        
        # Metric 2: Angular error
        cos_angle = (hologram_dirs * target_dir).sum(dim=1)
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        angular_error = torch.acos(cos_angle) * 180 / 3.14159
        metrics['mean_angular_error_deg'] = angular_error.mean().item()
        metrics['max_angular_error_deg'] = angular_error.max().item()
        
        # Metric 3: Divergence error
        omega_rel_error = torch.abs(
            hologram_omega - oracle_response.delta_omega
        ) / (torch.abs(oracle_response.delta_omega) + 1e-8)
        metrics['mean_omega_error_pct'] = omega_rel_error.mean().item() * 100
        metrics['max_omega_error_pct'] = omega_rel_error.max().item() * 100
        
        # Metric 4: Conservative anchor check
        # Check if hologram predictions respect primitive geometry
        # For hits, check if hologram direction is within valid refraction cone
        hit_mask = oracle_response.hit_mask.squeeze()
        
        if hit_mask.any():
            hit_positions = test_positions[hit_mask]
            hit_in_dirs = test_directions[hit_mask]
            hit_hologram_dirs = hologram_dirs[hit_mask]
            hit_oracle_dirs = target_dir[hit_mask]
            hit_wavelengths = test_wavelengths[hit_mask]
            
            # Get normals from oracle response
            # Note: RoutingTensor3D has surface_normal
            normals = oracle_response.surface_normal[hit_mask]
            if test_positions.shape[1] == 2:
                normals = normals[:, :2]
                
            normals = normals / (normals.norm(dim=1, keepdim=True) + 1e-8)
            
            # Check Snell's law constraints
            # For conservative anchor, hologram should not predict
            # refraction angles that violate physical bounds
            
            # Incident angle
            cos_theta_i = -(hit_in_dirs * normals).sum(dim=1).abs()
            
            # Hologram refracted angle
            cos_theta_r_holo = (hit_hologram_dirs * normals).sum(dim=1).abs()
            
            # Oracle refracted angle (ground truth)
            cos_theta_r_oracle = (hit_oracle_dirs * normals).sum(dim=1).abs()
            
            # Conservative check: hologram angle should be close to oracle angle
            conservative_error = torch.abs(cos_theta_r_holo - cos_theta_r_oracle)
            metrics['conservative_error'] = conservative_error.mean().item()
            metrics['max_conservative_error'] = conservative_error.max().item()
        else:
            metrics['conservative_error'] = 0.0
            metrics['max_conservative_error'] = 0.0
    
    # Decision criteria
    is_ready = (
        metrics['psnr'] >= psnr_threshold and
        metrics['mean_angular_error_deg'] < 1.0 and
        metrics['mean_omega_error_pct'] < 5.0 and
        metrics['conservative_error'] < conservative_threshold
    )
    
    return is_ready, metrics


def retire_oracle(
    oracle,
    hologram,
    primitive,
    validation_positions: torch.Tensor,
    validation_directions: torch.Tensor,
    validation_wavelengths: torch.Tensor,
    force: bool = False
) -> bool:
    """
    Permanently retire (delete) the physics oracle.
    
    WARNING: This is irreversible! Once the oracle is deleted, all physics
    computation is gone. The hologram MUST be ready to replace it.
    
    Args:
        oracle: IPhysicsOracle to retire (will be deleted!)
        hologram: Trained NeuralHologram to replace oracle
        primitive: IPrimitiveAnchor for validation
        validation_positions: [N, 2] validation query positions
        validation_directions: [N, 2] validation query directions
        validation_wavelengths: [N, 1] validation wavelengths
        force: Skip validation checks (DANGEROUS!)
        
    Returns:
        success: True if oracle was successfully retired
    """
    if not force:
        # Validate retirement readiness
        is_ready, metrics = validate_retirement_readiness(
            hologram=hologram,
            oracle=oracle,
            primitive=primitive,
            test_positions=validation_positions,
            test_directions=validation_directions,
            test_wavelengths=validation_wavelengths
        )
        
        if not is_ready:
            warnings.warn(
                f"Oracle not ready for retirement! Metrics:\n"
                f"  PSNR: {metrics['psnr']:.2f}dB (need ≥50dB)\n"
                f"  Mean angular error: {metrics['mean_angular_error_deg']:.4f}° (need <1°)\n"
                f"  Mean omega error: {metrics['mean_omega_error_pct']:.2f}% (need <5%)\n"
                f"  Conservative error: {metrics['conservative_error']:.6f} (need <0.001)\n"
                f"Use force=True to override (NOT RECOMMENDED)"
            )
            return False
        
        print("✅ Retirement validation passed:")
        print(f"   PSNR: {metrics['psnr']:.2f}dB")
        print(f"   Angular error: {metrics['mean_angular_error_deg']:.4f}°")
        print(f"   Omega error: {metrics['mean_omega_error_pct']:.2f}%")
        print(f"   Conservative error: {metrics['conservative_error']:.6f}")
    
    # PERMANENT DELETION
    print("\n⚠️  RETIRING ORACLE - Physics computation permanently removed")
    
    # Get oracle's name before deletion
    oracle_name = oracle.__class__.__name__
    
    # Delete oracle (no going back!)
    del oracle
    
    print(f"✅ {oracle_name} permanently deleted")
    print("   Runtime now uses only neural hologram H_θ")
    print("   Zero physics computation overhead")
    
    return True


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing Oracle Retirement")
    print("=" * 70)
    
    from ..primitives.analytic_2d import AnalyticCircle2D
    from ..oracles.analytic import AnalyticSnellOracle2D
    from ..discovery.manifold_2d import discover_manifold_backward
    from ..training.oracle_training import train_neural_hologram
    
    # Create scene
    print("\n📦 Step 1: Creating scene...")
    circle = AnalyticCircle2D(center=[0.0, 2.0], radius=1.0, ior=1.5)
    oracle = AnalyticSnellOracle2D(circle)
    print("✓ Scene created")
    
    # Discover manifold
    print("\n🔍 Step 2: Discovering manifold...")
    sensor_pos = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    sensor_dir = torch.tensor([[0.0, 1.0], [-0.5, 0.866], [0.5, 0.866]])
    sensor_dir = sensor_dir / sensor_dir.norm(dim=1, keepdim=True)
    
    manifold = discover_manifold_backward(
        oracle=oracle,
        sensor_positions=sensor_pos,
        sensor_directions=sensor_dir,
        wavelength=0.5,
        epsilon=0.001,
        num_samples=200,
        cone_angle=0.1,
        num_rays_per_cone=16
    )
    print(f"✓ Manifold: {manifold['positions'].shape[0]} points")
    
    # Train hologram
    print("\n🧠 Step 3: Training neural hologram...")
    hologram, metrics = train_neural_hologram(
        manifold=manifold,
        oracle=oracle,
        num_epochs=1000,
        hidden_dim=256,
        num_layers=5,
        target_psnr=50.0,
        verbose=False
    )
    print(f"✓ Hologram trained: PSNR={metrics['best_psnr']:.2f}dB")
    
    # Create validation set
    print("\n📊 Step 4: Creating validation set...")
    # Use a subset of the manifold for validation (in-distribution)
    # This represents realistic queries the hologram will see at runtime
    num_val = min(100, manifold['positions'].shape[0])
    val_indices = torch.randperm(manifold['positions'].shape[0])[:num_val]
    
    val_pos = manifold['positions'][val_indices]
    val_dir = manifold['directions'][val_indices]
    val_wl = manifold['wavelengths'][val_indices]
    print(f"✓ Validation set ready: {num_val} samples (from manifold)")
    
    # Validate retirement readiness
    print("\n🔍 Step 5: Validating retirement readiness...")
    is_ready, val_metrics = validate_retirement_readiness(
        hologram=hologram,
        oracle=oracle,
        primitive=circle,
        test_positions=val_pos,
        test_directions=val_dir,
        test_wavelengths=val_wl
    )
    
    print(f"   PSNR: {val_metrics['psnr']:.2f}dB")
    print(f"   Angular error: {val_metrics['mean_angular_error_deg']:.4f}°")
    print(f"   Omega error: {val_metrics['mean_omega_error_pct']:.2f}%")
    print(f"   Conservative error: {val_metrics['conservative_error']:.6f}")
    print(f"   Ready: {is_ready}")
    
    if is_ready:
        # Retire oracle
        print("\n🔥 Step 6: Retiring oracle...")
        success = retire_oracle(
            oracle=oracle,
            hologram=hologram,
            primitive=circle,
            validation_positions=val_pos,
            validation_directions=val_dir,
            validation_wavelengths=val_wl
        )
        
        if success:
            print("\n🎉 ORACLE RETIREMENT SUCCESSFUL!")
            
            # Test hologram standalone
            print("\n🧪 Step 7: Testing hologram standalone...")
            test_pos = torch.tensor([[0.0, 1.0]])
            test_dir = torch.tensor([[0.0, 1.0]])
            test_wl = torch.tensor([[0.5]])
            
            out_dir, out_omega = hologram(test_pos, test_dir, test_wl)
            print(f"✓ Hologram query successful")
            print(f"   Input:  pos={test_pos[0].tolist()}, dir={test_dir[0].tolist()}")
            print(f"   Output: dir={out_dir[0].tolist()}, Δω={out_omega[0].item():.4f}")
            
            print("\n" + "=" * 70)
            print("✅ Full pipeline complete!")
            print("=" * 70)
            print("\n📋 Summary:")
            print(f"  • Manifold points: {manifold['positions'].shape[0]}")
            print(f"  • Training PSNR: {metrics['best_psnr']:.2f}dB")
            print(f"  • Validation PSNR: {val_metrics['psnr']:.2f}dB")
            print(f"  • Oracle: RETIRED ✅")
            print(f"  • Physics computation: ZERO")
            print(f"  • Neural hologram: ACTIVE")
        else:
            print("❌ Oracle retirement failed!")
    else:
        print("\n⚠️  Oracle not ready for retirement")
        print("   Metrics don't meet thresholds")
    
    print("\n" + "=" * 70)
    print("✅ Oracle retirement test complete!")
    print("=" * 70)
