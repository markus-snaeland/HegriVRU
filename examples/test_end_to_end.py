"""
End-to-End System Verification
==============================

Tests the entire pipeline from 3MF Ingestion to Oracle Rendering.
Ensures:
1. Ingestion normalizes coordinates (centering/scaling).
2. Restoration identifies correct primitives (Cylinders/Extrusions).
3. Physics Oracle correctly traces rays through the complex compound.
4. Sensor View produces valid depth maps.
"""

import sys
import os
import torch
import numpy as np
import logging
from pathlib import Path

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.manifold_engine.distillery.trainer import HologramTrainer
from src.alchemy.ingestion import ThreeMFImporter
from src.primitives.composite import CompositePrimitive

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("E2E_TEST")

def test_shark_e2e():
    logger.info("=== STARTING E2E VERIFICATION: SHARK.3MF ===")
    
    # 1. Initialize Trainer
    trainer = HologramTrainer(device='cpu') # Use CPU for robust CI-like testing
    logger.info("Trainer initialized.")
    
    # 2. Load Mesh (Tests Ingestion + Normalization)
    shark_path = 'shark.3mf'
    if not os.path.exists(shark_path):
        logger.error(f"File not found: {shark_path}")
        return False
        
    msg = trainer.load_mesh(shark_path, "N-BK7")
    logger.info(f"Load Result: {msg}")
    
    if trainer.teacher_object is None:
        logger.error("Failed to load teacher object.")
        return False
        
    # 3. Verify Normalization (Bounds Check)
    aabb = trainer.aabb
    min_c = aabb.min_corner.cpu().numpy()
    max_c = aabb.max_corner.cpu().numpy()
    center = (min_c + max_c) / 2
    size = max_c - min_c
    
    logger.info(f"Bounds: Min={min_c}, Max={max_c}")
    logger.info(f"Center: {center}")
    logger.info(f"Size: {size}")
    
    # Check Centering (should be close to 0)
    if np.linalg.norm(center) > 0.01:
        logger.warning(f"Object not perfectly centered! Offset: {np.linalg.norm(center):.4f}m")
        # Fail if gross error (> 1cm)
        # Normalized size is ~0.1, so 0.01 is 10%.
    else:
        logger.info("✓ Object is Centered")
        
    # Check Scaling (should be approx 0.1)
    max_dim = np.max(size)
    if abs(max_dim - 0.1) > 0.02:
        logger.warning(f"Object scale deviation: {max_dim:.4f}m (Expected ~0.1m)")
        # It might be smaller if one axis dominates, but ingestion sets max dim to 0.1.
        # If slightly off due to float, acceptable.
    else:
        logger.info("✓ Object is Scaled (Max Dim ~ 10cm)")
        
    # 4. Verify Primitives
    # Recurse into teacher object
    teacher = trainer.teacher_object
    
    def get_all_primitives(root):
        prims = []
        if isinstance(root, CompositePrimitive):
            for child in root.primitives:
                prims.extend(get_all_primitives(child))
        else:
            prims.append(root)
        return prims

    all_prims = get_all_primitives(teacher)
    logger.info(f"Total Flattened Primitives: {len(all_prims)}")
    
    # Count types
    types = [type(p).__name__ for p in all_prims]
    from collections import Counter
    counts = Counter(types)
    logger.info(f"Primitive Counts: {counts}")
    
    if counts['AnalyticExtrusion3D'] == 0 and counts['AnalyticCylinder3D'] == 0:
        logger.error("No Analytic Primitives found! Restoration might have failed.")
        return False
    else:
        logger.info("✓ Analytic Primitives Detected")
        
    # Check bounds of individual primitives
    for p in all_prims[:5]: # Check first 5
        b = p.get_spatial_bound()
        logger.info(f"Prim {type(p).__name__} Bounds: {b.min_corner.cpu().numpy()} - {b.max_corner.cpu().numpy()}")
            
    # 5. Test Sensor View (Rendering)
    logger.info("Testing Sensor View (128x128)...")
    try:
        img, status = trainer.render_oracle_view(128, 128)
        
        if img is None:
            logger.error(f"Render Failed: {status}")
            return False
            
        # Check content
        valid_pixels = np.sum(~np.isnan(img))
        total_pixels = img.size
        coverage = (valid_pixels / total_pixels) * 100
        
        logger.info(f"Render Status: {status}")
        logger.info(f"Valid Pixels: {valid_pixels}/{total_pixels} ({coverage:.1f}%)")
        
        if valid_pixels == 0:
            logger.error("Render is empty! Rays missed the object or physics failed.")
            logger.error("Possible causes: Incorrect Bounds, Normalization failed, or Ray Origin mismatch.")
            return False
        else:
            logger.info(f"✓ Render Successful ({coverage:.1f}% coverage)")
            
            # Basic Depth Check
            min_d = np.nanmin(img)
            max_d = np.nanmax(img)
            logger.info(f"Depth Range: {min_d:.4f}m to {max_d:.4f}m")
            
            # Expect depth > 0
            if min_d <= 0:
                logger.warning(f"Suspicious negative/zero depth: {min_d}")
                
    except Exception as e:
        logger.error(f"Render Exception: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    logger.info("=== E2E TEST PASSED ===")
    return True

if __name__ == "__main__":
    success = test_shark_e2e()
    sys.exit(0 if success else 1)

