"""Core module initialization."""

from .data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    MaterialTensor,
    AABB,
    dist_adapt_epsilon,
    spectral_to_rgb,
)

__all__ = [
    "WavePacket3D",
    "RoutingTensor3D",
    "MaterialTensor",
    "AABB",
    "dist_adapt_epsilon",
    "spectral_to_rgb",
]
