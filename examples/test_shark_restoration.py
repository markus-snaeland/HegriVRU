"""
Test: Shark.3mf Restoration
============================

Demonstrates the Infinite Resolution Converter on the shark.3mf model.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import logging
import numpy as np

from src.alchemy.ingestion import ThreeMFImporter
from src.alchemy.restoration import MeshRestorer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_shark_legacy():
    """Test shark.3mf with legacy greedy decomposition."""
    logger.info("="*80)
    logger.info("SHARK.3MF - LEGACY GREEDY DECOMPOSITION")
    logger.info("="*80)
    
    try:
        importer = ThreeMFImporter(device='cpu', use_restorer=False)
        scene = importer.load('shark.3mf', decompose=True)
        
        logger.info(f"\n✓ Legacy import complete")
        logger.info(f"  Scene type: {type(scene).__name__}")
        logger.info(f"  Spatial bounds: {scene.get_spatial_bound()}")
        
        return scene
        
    except Exception as e:
        logger.error(f"✗ Legacy import failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_shark_restoration():
    """Test shark.3mf with new MeshRestorer pipeline."""
    logger.info("\n" + "="*80)
    logger.info("SHARK.3MF - INFINITE RESOLUTION RESTORATION")
    logger.info("="*80)
    
    try:
        importer = ThreeMFImporter(device='cpu', use_restorer=True)
        scene = importer.load('shark.3mf', decompose=True)
        
        logger.info(f"\n✓ Restoration complete")
        logger.info(f"  Scene type: {type(scene).__name__}")
        logger.info(f"  Spatial bounds: {scene.get_spatial_bound()}")
        
        # Analyze the scene structure
        analyze_scene(scene)
        
        return scene
        
    except Exception as e:
        logger.error(f"✗ Restoration failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def analyze_scene(scene):
    """Analyze the structure of the restored scene."""
    logger.info("\n" + "-"*80)
    logger.info("SCENE ANALYSIS")
    logger.info("-"*80)
    
    # Count primitive types
    from src.primitives.composite import CompositePrimitive
    from src.primitives.material_compound import MaterialCompoundPrimitive
    from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D, AnalyticCylinder3D
    from src.primitives.analytic_extrusion import AnalyticExtrusion3D
    from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive
    from src.primitives.analytic_pattern import AnalyticPattern3D
    
    def count_primitives(prim, counts=None):
        if counts is None:
            counts = {
                'sphere': 0,
                'box': 0,
                'cylinder': 0,
                'extrusion': 0,
                'polyhedron': 0,
                'pattern': 0,
                'composite': 0,
                'compound': 0
            }
            
        prim_type = type(prim).__name__
        
        if isinstance(prim, AnalyticSphere3D):
            counts['sphere'] += 1
        elif isinstance(prim, AnalyticBox3D):
            counts['box'] += 1
        elif isinstance(prim, AnalyticCylinder3D):
            counts['cylinder'] += 1
        elif isinstance(prim, AnalyticExtrusion3D):
            counts['extrusion'] += 1
        elif isinstance(prim, ConvexPolyhedronPrimitive):
            counts['polyhedron'] += 1
        elif isinstance(prim, AnalyticPattern3D):
            counts['pattern'] += 1
        elif isinstance(prim, CompositePrimitive):
            counts['composite'] += 1
            for child in prim.primitives:
                count_primitives(child, counts)
        elif isinstance(prim, MaterialCompoundPrimitive):
            counts['compound'] += 1
            for child in prim.sub_primitives:
                count_primitives(child, counts)
                
        return counts
    
    counts = count_primitives(scene)
    
    logger.info("\nPrimitive Breakdown:")
    logger.info(f"  Analytic Spheres:     {counts['sphere']}")
    logger.info(f"  Analytic Boxes:       {counts['box']}")
    logger.info(f"  Analytic Cylinders:   {counts['cylinder']}")
    logger.info(f"  Analytic Extrusions:  {counts['extrusion']}")
    logger.info(f"  Convex Polyhedra:     {counts['polyhedron']}")
    logger.info(f"  Pattern Instances:    {counts['pattern']}")
    logger.info(f"  Composite Nodes:      {counts['composite']}")
    logger.info(f"  Compound Nodes:       {counts['compound']}")
    
    total_analytic = counts['sphere'] + counts['box'] + counts['cylinder'] + counts['extrusion']
    total_primitives = total_analytic + counts['polyhedron']
    
    if total_primitives > 0:
        analytic_ratio = (total_analytic / total_primitives) * 100
        logger.info(f"\n  Analytic Coverage: {analytic_ratio:.1f}%")
        logger.info(f"  (Higher is better - means more infinite resolution surfaces)")


def compare_modes():
    """Compare legacy vs. restoration modes."""
    logger.info("\n" + "="*80)
    logger.info("COMPARISON: LEGACY vs. RESTORATION")
    logger.info("="*80)
    
    legacy_scene = test_shark_legacy()
    restoration_scene = test_shark_restoration()
    
    if legacy_scene and restoration_scene:
        logger.info("\n" + "="*80)
        logger.info("COMPARISON COMPLETE")
        logger.info("="*80)
        logger.info("\nBoth modes succeeded. The restoration mode should show:")
        logger.info("  1. Better primitive detection (more spheres/cylinders)")
        logger.info("  2. Cleaner segmentation (fewer polyhedra)")
        logger.info("  3. Regularized parameters (snapped axes, quantized radii)")
        logger.info("="*80)


def main():
    """Run shark.3mf restoration test."""
    logger.info("\n" + "="*80)
    logger.info("INFINITE RESOLUTION CONVERTER - SHARK.3MF TEST")
    logger.info("="*80 + "\n")
    
    # Check if file exists
    shark_path = Path('shark.3mf')
    if not shark_path.exists():
        logger.error(f"✗ File not found: {shark_path.absolute()}")
        logger.info("\nSearching for .3mf files...")
        
        # Search in common locations
        search_paths = [
            Path('.'),
            Path('examples'),
            Path('data'),
            Path('models'),
            Path('assets')
        ]
        
        found_files = []
        for search_path in search_paths:
            if search_path.exists():
                found_files.extend(search_path.glob('**/*.3mf'))
                
        if found_files:
            logger.info(f"\nFound {len(found_files)} .3mf file(s):")
            for f in found_files:
                logger.info(f"  - {f}")
        else:
            logger.info("\nNo .3mf files found in common locations.")
            
        return False
    
    # Run comparison
    compare_modes()
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

