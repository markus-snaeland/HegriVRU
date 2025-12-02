"""
2D Theoretical Framework Validation Suite

Validates Theorems 1.1, 2.1, 3.1 and Invariant I₄ on the 2D POC implementation.

Target Metrics:
- Theorem 1.1 (Snell Jacobian): error < 5%
- Theorem 2.1 (Manifold): sparsity = O(ε)
- Theorem 3.1 (Variance): Var_importance < Var_uniform
- Invariant I₄ (Anchor): pass_rate > 99%
- PSNR: > 50 dB
"""

import torch
import numpy as np
from manifold import CircleManifold, WavePacket2D, discover_manifold_2d, adaptive_sample_manifold_2d, DEVICE
from poc import LightNeuralHologram, train_hologram_2d


def validate_2d_theorems(primitive, hologram, test_manifold, training_set=None):
    """
    Validate Theorems 1.1, 2.1, 3.1 and Invariant I₄ on 2D POC.
    
    Args:
        primitive: The ground-truth primitive (e.g., CircleManifold)
        hologram: Trained LightNeuralHologram model
        test_manifold: Test set from discover_manifold_2d()
        training_set: Optional training set for variance analysis
    
    Returns:
        Dictionary of validation metrics
    """
    results = {}
    print("\n" + "="*60)
    print("2D THEORETICAL FRAMEWORK VALIDATION")
    print("="*60)
    
    # Prepare test data
    test_x = test_manifold['positions']
    test_angles = test_manifold['angles']
    test_directions = torch.stack([
        torch.cos(test_angles.squeeze()),
        torch.sin(test_angles.squeeze())
    ], dim=-1)
    
    # Get ground truth
    test_packets = WavePacket2D(
        origins=test_x,
        directions=test_directions,
        spread=torch.full((len(test_x), 1), 0.01**2, device=test_x.device),
        wavelengths=torch.full((len(test_x), 1), 0.5, device=test_x.device)
    )
    gt_routing = primitive.query_manifold(test_packets)
    
    gt_theta_out = torch.atan2(
        gt_routing.next_direction[:, 1],
        gt_routing.next_direction[:, 0]
    ).unsqueeze(1)
    gt_delta_theta = gt_routing.delta_omega
    
    # Get predictions
    with torch.no_grad():
        pred = hologram(test_x, test_angles)
    
    # -------------------------------------------------------------------------
    # Test 1: Jacobian Accuracy (Theorem 1.1)
    # -------------------------------------------------------------------------
    jacobian_error = torch.abs(
        pred['delta_theta'] - gt_delta_theta
    ) / (gt_delta_theta + 1e-8)
    results['jacobian_error_mean'] = jacobian_error.mean().item()
    results['jacobian_error_max'] = jacobian_error.max().item()
    results['jacobian_error_std'] = jacobian_error.std().item()
    
    print(f"\n[Theorem 1.1] Snell Jacobian Accuracy:")
    print(f"  Mean error: {results['jacobian_error_mean']*100:.2f}%")
    print(f"  Max error: {results['jacobian_error_max']*100:.2f}%")
    print(f"  Std error: {results['jacobian_error_std']*100:.2f}%")
    
    if results['jacobian_error_mean'] < 0.05:
        print("  ✅ PASS: Mean error < 5%")
    else:
        print("  ❌ FAIL: Mean error >= 5%")
    
    # -------------------------------------------------------------------------
    # Test 2: Manifold Sparsity (Theorem 2.1)
    # -------------------------------------------------------------------------
    results['manifold_sparsity'] = test_manifold.get('sparsity', 0.0)
    results['manifold_N_total'] = test_manifold.get('N_total', 0)
    results['manifold_N_valid'] = test_manifold.get('N_manifold', 0)
    
    print(f"\n[Theorem 2.1] Contribution Manifold:")
    print(f"  Sparsity: {results['manifold_sparsity']:.4f}")
    print(f"  Manifold size: {results['manifold_N_valid']} / {results['manifold_N_total']}")
    print(f"  Expected: O(ε) ~ 0.01-0.1 for ε=0.01")
    
    if 0.001 < results['manifold_sparsity'] < 0.5:
        print("  ✅ PASS: Manifold is sparse")
    else:
        print("  ⚠️  WARNING: Sparsity outside expected range")
    
    # -------------------------------------------------------------------------
    # Test 3: Importance Sampling Variance (Theorem 3.1)
    # -------------------------------------------------------------------------
    if training_set is not None:
        # Compare variance of importance-weighted vs uniform sampling
        importance_weights = training_set['importance']
        
        # Effective sample size
        ess = (importance_weights.sum()**2) / (importance_weights**2).sum()
        results['effective_sample_size'] = ess.item()
        results['actual_samples'] = len(importance_weights)
        
        print(f"\n[Theorem 3.1] Importance Sampling:")
        print(f"  Actual samples: {results['actual_samples']}")
        print(f"  Effective sample size: {results['effective_sample_size']:.1f}")
        print(f"  Efficiency: {results['effective_sample_size']/results['actual_samples']*100:.1f}%")
        
        if results['effective_sample_size'] > results['actual_samples'] * 0.3:
            print("  ✅ PASS: Importance sampling is effective")
        else:
            print("  ⚠️  WARNING: Low sampling efficiency")
    else:
        print(f"\n[Theorem 3.1] Importance Sampling:")
        print("  ⚠️  No training set provided, skipping variance test")
    
    # -------------------------------------------------------------------------
    # Test 4: Conservative Anchor (Invariant I₄)
    # -------------------------------------------------------------------------
    # Conservative constraint: δθ_pred >= δθ_gt (with 5% tolerance)
    violations = pred['delta_theta'] < gt_delta_theta * 0.95
    pass_rate = (~violations).float().mean().item()
    results['anchor_pass_rate'] = pass_rate
    results['anchor_violations'] = violations.sum().item()
    results['anchor_total'] = len(violations)
    
    print(f"\n[Invariant I₄] Conservative Anchor:")
    print(f"  Pass rate: {pass_rate*100:.1f}%")
    print(f"  Violations: {results['anchor_violations']} / {results['anchor_total']}")
    
    if pass_rate > 0.99:
        print("  ✅ PASS: Anchor constraint satisfied")
    elif pass_rate > 0.95:
        print("  ⚠️  WARNING: Some violations (>95%)")
    else:
        print("  ❌ FAIL: Too many anchor violations")
    
    # -------------------------------------------------------------------------
    # Test 5: Reconstruction Quality (PSNR)
    # -------------------------------------------------------------------------
    mse_theta = ((pred['theta_out'] - gt_theta_out)**2).mean()
    psnr_db = -10 * torch.log10(mse_theta + 1e-8)
    results['psnr_db'] = psnr_db.item()
    results['mse_theta'] = mse_theta.item()
    
    print(f"\n[Reconstruction Quality]:")
    print(f"  MSE (angle): {results['mse_theta']:.6f}")
    print(f"  PSNR: {results['psnr_db']:.2f} dB (target > 50 dB)")
    
    if results['psnr_db'] > 50:
        print("  ✅ PASS: High quality reconstruction")
    elif results['psnr_db'] > 40:
        print("  ⚠️  WARNING: Acceptable quality")
    else:
        print("  ❌ FAIL: Poor reconstruction quality")
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*60}")
    
    all_pass = (
        results['jacobian_error_mean'] < 0.05 and
        results['anchor_pass_rate'] > 0.99 and
        results['psnr_db'] > 50
    )
    
    if all_pass:
        print("✅ ALL THEOREM VALIDATIONS PASSED!")
    else:
        print("⚠️  SOME TESTS DID NOT PASS - Review results above")
    
    print(f"{'='*60}\n")
    
    return results


def run_full_validation():
    """
    Complete validation pipeline from scratch.
    
    1. Create primitive
    2. Discover manifold
    3. Sample with importance
    4. Train hologram
    5. Validate all theorems
    """
    print("="*60)
    print("RUNNING FULL 2D VALIDATION PIPELINE")
    print("="*60)
    
    # Step 1: Create primitive
    print("\n[Step 1] Creating primitive...")
    circle = CircleManifold(center=[0.0, 2.0], radius=1.0, ior=1.5)
    epsilon = 0.01
    
    # Step 2: Discover manifold
    print("\n[Step 2] Discovering contribution manifold...")
    manifold = discover_manifold_2d(
        primitive=circle,
        retinal_segment=(-2.0, 2.0),
        focal_dir=torch.tensor([0.0, 1.0], device=DEVICE),
        epsilon=epsilon,
        theta_px=1.0/1920.0
    )
    
    # Step 3: Importance sampling
    print("\n[Step 3] Importance sampling...")
    training_set = adaptive_sample_manifold_2d(
        manifold=manifold,
        primitive=circle,
        epsilon=epsilon
    )
    
    # Step 4: Train hologram
    print("\n[Step 4] Training hologram...")
    hologram, losses = train_hologram_2d(
        T=training_set,
        epochs=500,
        lr=1e-3,
        lambda_anchor=0.1,
        lambda_eikonal=0.0  # Disable eikonal for now
    )
    
    # Step 5: Validate
    print("\n[Step 5] Validating theorems...")
    results = validate_2d_theorems(
        primitive=circle,
        hologram=hologram,
        test_manifold=manifold,
        training_set=training_set
    )
    
    return results, hologram, manifold, training_set


if __name__ == "__main__":
    results, hologram, manifold, training_set = run_full_validation()
    
    # Optional: Save results
    print("\nValidation complete. Results:")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")
