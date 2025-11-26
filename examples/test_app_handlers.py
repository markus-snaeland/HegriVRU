"""
Test App Handlers
=================

Verifies that the UI handlers in app_training_bench.py are working correctly.
This simulates user interaction with the Gradio interface.
"""

import sys
import os
import logging
import numpy as np
from pathlib import Path

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Mock Gradio File object
class MockFile:
    def __init__(self, name):
        self.name = name

# Import the app module (this initializes a fresh 'trainer' instance in this process)
try:
    import app_training_bench as app
except ImportError:
    # If running from examples folder, adjust path
    sys.path.append(str(Path(__file__).parent.parent))
    import app_training_bench as app

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger("AppTest")

def test_handlers():
    logger.info("Testing App Handlers...")
    
    # 1. Test Load Mesh
    shark_file = MockFile('shark.3mf')
    if not os.path.exists(shark_file.name):
        logger.error("shark.3mf not found!")
        return False
        
    logger.info("Calling load_mesh_handler...")
    msg, fig = app.load_mesh_handler(shark_file, "N-BK7")
    
    logger.info(f"Load Message: {msg}")
    
    if "Error" in msg:
        logger.error("Load failed.")
        return False
        
    if "Bounds" not in msg:
        logger.error("Load message missing Bounds info.")
        return False
        
    # Verify bounds in message are normalized (~0.1)
    # Extract bounds string
    try:
        # Format: "Bounds: 0.062x0.237x0.218m"
        bounds_line = [l for l in msg.split('\n') if "Bounds" in l][0]
        logger.info(f"Verified Output: {bounds_line}")
        dim_str = bounds_line.split(': ')[1].replace('m', '')
        dims = [float(x) for x in dim_str.split('x')]
        max_dim = max(dims)
        if abs(max_dim - 0.1) > 0.2: # Loose tolerance, but shouldn't be 1.5 or 100
            logger.warning(f"Bounds seem large: {max_dim}. Did normalization work?")
    except Exception as e:
        logger.warning(f"Could not parse bounds: {e}")

    # 2. Test Sensor View (Debug Tab)
    logger.info("Calling render_oracle_handler (128x128)...")
    img, status = app.render_oracle_handler(128)
    
    if img is None:
        logger.error(f"Render failed: {status}")
        return False
        
    logger.info(f"Render Status: {status}")
    
    # Check image content
    valid_pixels = np.sum(img > 0) # Normalized image should have values > 0 if hit
    # Background is 0.
    
    logger.info(f"Valid Pixels (non-zero): {valid_pixels}")
    
    if valid_pixels == 0:
        logger.error("Rendered image is empty (all zeros). Shark is invisible!")
        return False
        
    logger.info("✓ Sensor View produced valid image.")
    
    # 3. Test Single Wave Query
    logger.info("Calling debug_oracle_handler...")
    fig_debug, msg_debug = app.debug_oracle_handler(0, 0, 0, 0)
    logger.info(f"Query Result: {msg_debug}")
    
    if "Error" in msg_debug:
        logger.error("Trace failed.")
        return False
        
    logger.info("=== APP LOGIC VERIFIED ===")
    return True

if __name__ == "__main__":
    success = test_handlers()
    sys.exit(0 if success else 1)


