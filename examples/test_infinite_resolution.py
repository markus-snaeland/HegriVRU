"""
Test Script: Infinite Resolution Converter
===========================================

Demonstrates the new MeshRestorer pipeline on a simple test case.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import trimesh
import logging

from src.alchemy.restoration import MeshRestorer
from src.alchemy.fitting import fit_best_primitive

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def test_sphere_fitting():
    """Test RANSAC sphere fitting on a noisy sphere mesh."""
    logger.info("="*60)
    logger.info("Test 1: Sphere Fitting")
    logger.info("="*60)
    
    # Create a perfect sphere
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    
    # Add noise
    noise = np.random.normal(0, 0.01, sphere.vertices.shape)
    sphere.vertices += noise
    
    logger.info(f"Created noisy sphere: {len(sphere.vertices)} vertices, {len(sphere.faces)} faces")
    
    # Fit using RANSAC
    result = fit_best_primitive(sphere.vertices, candidates=['sphere'], threshold=0.02)
    
    if result:
        logger.info(f"✓ Fitted: {result}")
        logger.info(f"  Center: {result.params['center']}")
        logger.info(f"  Radius: {result.params['radius']:.4f} (expected: 1.0)")
        logger.info(f"  Inliers: {result.n_inliers}/{len(sphere.vertices)}")
    else:
        logger.error("✗ Fitting failed")
        
    return result is not None


def test_cylinder_fitting():
    """Test RANSAC cylinder fitting on a cylinder mesh."""
    logger.info("\n" + "="*60)
    logger.info("Test 2: Cylinder Fitting")
    logger.info("="*60)
    
    # Create a cylinder
    cylinder = trimesh.creation.cylinder(radius=0.5, height=2.0, sections=32)
    
    logger.info(f"Created cylinder: {len(cylinder.vertices)} vertices, {len(cylinder.faces)} faces")
    
    # Fit using RANSAC
    result = fit_best_primitive(cylinder.vertices, candidates=['cylinder'], threshold=0.02)
    
    if result:
        logger.info(f"✓ Fitted: {result}")
        logger.info(f"  Center: {result.params['center']}")
        logger.info(f"  Axis: {result.params['axis']}")
        logger.info(f"  Radius: {result.params['radius']:.4f} (expected: 0.5)")
        logger.info(f"  Inliers: {result.n_inliers}/{len(cylinder.vertices)}")
    else:
        logger.error("✗ Fitting failed")
        
    return result is not None


def test_mesh_restoration():
    """Test full MeshRestorer pipeline on a compound shape."""
    logger.info("\n" + "="*60)
    logger.info("Test 3: Full Restoration Pipeline")
    logger.info("="*60)
    
    # Create a compound shape: sphere + cylinder
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    sphere.vertices += np.array([0, 0, 1.0])  # Move up
    
    cylinder = trimesh.creation.cylinder(radius=0.3, height=1.5, sections=16)
    cylinder.vertices += np.array([0, 0, -0.25])  # Move down
    
    # Combine
    combined = trimesh.util.concatenate([sphere, cylinder])
    
    logger.info(f"Created compound shape: {len(combined.vertices)} vertices, {len(combined.faces)} faces")
    
    # Restore
    restorer = MeshRestorer(
        angle_threshold=np.deg2rad(30),
        fit_threshold=0.02,
        min_patch_area=1e-6
    )
    
    primitives = restorer.restore(combined)
    
    logger.info(f"\n✓ Restoration complete: {len(primitives)} primitives")
    for i, prim in enumerate(primitives):
        logger.info(f"  [{i+1}] {prim}")
        
    return len(primitives) > 0


def test_pattern_detection():
    """Test pattern detection on a linear array of spheres."""
    logger.info("\n" + "="*60)
    logger.info("Test 4: Pattern Detection")
    logger.info("="*60)
    
    # Create a linear array of 5 spheres
    spheres = []
    for i in range(5):
        sphere = trimesh.creation.icosphere(subdivisions=1, radius=0.2)
        sphere.vertices += np.array([i * 0.6, 0, 0])
        spheres.append(sphere)
        
    combined = trimesh.util.concatenate(spheres)
    
    logger.info(f"Created linear array: 5 spheres, {len(combined.vertices)} vertices total")
    
    # Restore
    restorer = MeshRestorer(
        angle_threshold=np.deg2rad(30),
        fit_threshold=0.02,
        min_patch_area=1e-6
    )
    
    primitives = restorer.restore(combined)
    
    logger.info(f"\n✓ Restoration complete: {len(primitives)} primitives")
    
    # Check for pattern detection
    pattern_instances = [p for p in primitives if p.instance_id is not None]
    if pattern_instances:
        logger.info(f"✓ Pattern detected: {len(pattern_instances)} instances")
        logger.info(f"  Instance IDs: {[p.instance_id for p in pattern_instances[:3]]}...")
    else:
        logger.warning("✗ No pattern detected (may need more instances or tighter tolerance)")
        
    return len(primitives) > 0


def main():
    """Run all tests."""
    logger.info("\n" + "="*60)
    logger.info("INFINITE RESOLUTION CONVERTER - TEST SUITE")
    logger.info("="*60 + "\n")
    
    results = []
    
    try:
        results.append(("Sphere Fitting", test_sphere_fitting()))
    except Exception as e:
        logger.error(f"Sphere Fitting failed with exception: {e}")
        results.append(("Sphere Fitting", False))
        
    try:
        results.append(("Cylinder Fitting", test_cylinder_fitting()))
    except Exception as e:
        logger.error(f"Cylinder Fitting failed with exception: {e}")
        results.append(("Cylinder Fitting", False))
        
    try:
        results.append(("Mesh Restoration", test_mesh_restoration()))
    except Exception as e:
        logger.error(f"Mesh Restoration failed with exception: {e}")
        results.append(("Mesh Restoration", False))
        
    try:
        results.append(("Pattern Detection", test_pattern_detection()))
    except Exception as e:
        logger.error(f"Pattern Detection failed with exception: {e}")
        results.append(("Pattern Detection", False))
        
    # Summary
    logger.info("\n" + "="*60)
    logger.info("TEST SUMMARY")
    logger.info("="*60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{status}: {name}")
        
    total = len(results)
    passed = sum(1 for _, p in results if p)
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    logger.info("="*60)
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

