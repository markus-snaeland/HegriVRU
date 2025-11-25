"""HegriVRU Discovery Module

Manifold discovery utilities including backward cone-tracing.
"""

from .backward_cone_2d import discover_manifold_backward_circle, manifold_to_training
from .manifold_2d import discover_manifold_backward

__all__ = [
	'discover_manifold_backward_circle',
	'manifold_to_training',
	'discover_manifold_backward'
]
