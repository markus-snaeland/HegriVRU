"""
Test Holographic Renderer
=========================

Verifies the Runtime Engine's backward causality loop.
"""

import torch
import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.manifold_engine.rendering.holographic_renderer import HolographicRenderer
from src.manifold_engine.core.data_structures import WavePacket3D, RoutingTensor3D, AABB
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive

class MockPrimitive(NeuralHologramPrimitive):
    """Overrides inference with hardcoded logic for testing."""
    def __init__(self, device):
        self.device = device
        self.bounds = AABB(
            torch.tensor([-1, -1, 2], device=device),
            torch.tensor([1, 1, 4], device=device)
        )
        self.metadata = {'type': 'diffuse'}
        
    def query_manifold(self, rays, lod):
        # Always reflect normal = -Z (facing camera)
        N = len(rays)
        return RoutingTensor3D(
            next_direction=torch.tensor([[0.0, 0.0, -1.0]], device=self.device).expand(N, 3), # Surface Normal
            surface_normal=torch.tensor([[0.0, 0.0, -1.0]], device=self.device).expand(N, 3),
            geometric_depth=torch.ones(N, 1, device=self.device),
            hit_mask=torch.ones(N, 1, dtype=torch.bool, device=self.device),
            delta_omega=torch.ones(N, 1, device=self.device),
            material_id=torch.zeros(N, 1, dtype=torch.long, device=self.device)
        )

def test_renderer_flow():
    device = torch.device("cpu")
    renderer = HolographicRenderer(device)
    
    # 1. Add Mock Object
    obj = MockPrimitive(device)
    renderer.add_hologram(obj)
    
    # 2. Add Light (Behind Camera, illuminating the face we see)
    renderer.add_light(direction=[0, 0, -1], intensity=1.0)
    
    # 3. Camera
    pose = {
        'origin': torch.tensor([0.0, 0.0, 0.0], device=device),
        'forward': torch.tensor([0.0, 0.0, 1.0], device=device), # Look +Z
        'up': torch.tensor([0.0, 1.0, 0.0], device=device),
        'right': torch.tensor([1.0, 0.0, 0.0], device=device)
    }
    
    # 4. Render
    image = renderer.render(32, 32, pose)
    
    assert image.shape == (32, 32, 3)
    # Center pixel should be lit
    # Ray (0,0,0) -> (0,0,1) hits obj at Z=2.
    # Obj returns Normal (0,0,-1).
    # Light is (0,0,-1).
    # Dot(N, L) = 1.0.
    # Intensity = 1.0.
    
    center_pixel = image[16, 16]
    print(f"Center Pixel: {center_pixel}")
    assert center_pixel.sum() > 0.5

if __name__ == "__main__":
    test_renderer_flow()
    print("Test Passed")

