"""
HegriVRU Primitives

Contract-compliant geometric primitives implementing IPrimitiveAnchor.
"""

from .analytic_3d import AnalyticSphere3D, AnalyticBox3D
from .csg import CSGSphereSubtraction

__all__ = [
    'AnalyticSphere3D',
    'AnalyticBox3D',
    'CSGSphereSubtraction'
]
