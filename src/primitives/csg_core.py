"""
Core CSG Structures
===================

Defines the enumerations and data structures required for Generalized CSG operations.
Supports the "Interrogation Interface" for the Holographic Oracle.
"""

import torch
from enum import Enum
from dataclasses import dataclass
from typing import Optional, List, Protocol

class CSGOperation(Enum):
    UNION = 1
    INTERSECT = 2
    DIFFERENCE = 3

@dataclass
class IntervalResult:
    """
    Result of an interval query on a primitive.
    
    Attributes:
        t_enter: [N, K] Entry times for K intervals (inf if invalid)
        t_exit: [N, K] Exit times for K intervals (inf if invalid)
        hit_mask: [N, K] True if interval is valid
        surface_ids_enter: [N, K] ID of surface at entry (0=default)
        surface_ids_exit: [N, K] ID of surface at exit (0=default)
    """
    t_enter: torch.Tensor
    t_exit: torch.Tensor
    hit_mask: torch.Tensor
    surface_ids_enter: Optional[torch.Tensor] = None
    surface_ids_exit: Optional[torch.Tensor] = None

class IIntervalPrimitive(Protocol):
    """
    Interface for primitives that support interval interrogation.
    """
    def get_intervals(self, origins: torch.Tensor, directions: torch.Tensor) -> IntervalResult:
        ...

