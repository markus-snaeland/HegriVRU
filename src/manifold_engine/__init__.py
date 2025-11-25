"""
HegriVRU: Deterministic Volumetric Rendering Engine
===================================================

Production implementation of holographic distillation via contribution manifolds.

Modules:
    core: Primitives, CSG, data structures
    distillery: 5-phase holographic pipeline (discovery → baking)
    rendering: Plenoptic query and frame rendering
    validation: Test suite and benchmarks
"""

__version__ = "1.0.0"

# Core components
# Note: Primitives are in HegriVRU module, not manifold_engine
from .core.data_structures import (
    WavePacket3D, 
    RoutingTensor3D, 
    MaterialTensor,
    AABB,
    dist_adapt_epsilon,
    spectral_to_rgb
)

# Distillation engine
from .distillery import (
    HolographicDistiller,
    DistillationConfig
)

# Rendering
from .rendering import (
    VolumetricRenderer,
    RenderConfig,
    Camera
)

# Validation
from .validation import (
    validate_wave_packet,
    validate_routing_tensor,
    validate_material_tensor,
    test_volumetric_rendering,
    benchmark_performance
)

__all__ = [
    # Core data structures
    "WavePacket3D",
    "RoutingTensor3D",
    "MaterialTensor",
    "AABB",
    "dist_adapt_epsilon",
    "spectral_to_rgb",
    
    # Distillation engine
    "HolographicDistiller",
    "DistillationConfig",
    
    # Rendering
    "VolumetricRenderer",
    "RenderConfig",
    "Camera",
    
    # Validation
    "validate_wave_packet",
    "validate_routing_tensor",
    "validate_material_tensor",
    "test_volumetric_rendering",
    "benchmark_performance",
]
