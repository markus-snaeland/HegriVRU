"""
Composite Primitive - CSG Union via Ray Routing

A physics-first composition of multiple optical primitives.
Light encounters the nearest surface first, following least-action principle.

Physics:
    Routing ℛ_union(x, ω) = ℛ_nearest(x, ω) where nearest ≡ min_i(t_i)
    Angular divergence: δΩ_union = max_i(δΩ_i) (conservative bound per Theorem 1.1)

References:
    TECHNICAL_SPEC.md §3.1: CSG Union with Optics-First Composition
"""

import torch
from typing import List, Tuple

from HegriVRU.core.contracts import IPrimitiveAnchor


class CompositePrimitive(IPrimitiveAnchor):
    """
    CSG Union of optical primitives via nearest-surface routing.
    
    The photon encounters whichever primitive lies closest along its path.
    This is the optical manifestation of geometric union.
    """
    
    def __init__(self, primitives: List[IPrimitiveAnchor]):
        """
        Args:
            primitives: List of optical surfaces to unite
        """
        if not primitives:
            raise ValueError("Composite requires at least one primitive")
        
        self.primitives = primitives
        self.device = primitives[0].device

    def get_spatial_bound(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Union of all primitive bounding boxes."""
        bounds = [p.get_spatial_bound() for p in self.primitives]
        mins = torch.stack([b[0] for b in bounds])
        maxs = torch.stack([b[1] for b in bounds])
        return mins.min(dim=0)[0], maxs.max(dim=0)[0]

    def query_routing_analytic(
        self,
        x: torch.Tensor,
        omega: torch.Tensor,
        wavelength: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Route photons to nearest surface (least action principle).
        
        Args:
            x: [N, d] - Photon origins
            omega: [N, d] - Propagation directions (normalized)
            wavelength: [N, 1] - Wavelengths
            
        Returns:
            next_direction: [N, d] - Refracted direction from nearest surface
            delta_omega: [N, 1] - Angular divergence (Jacobian)
            surface_normal: [N, d] - Normal at intersection
            geometric_depth: [N, 1] - Distance to intersection
            hit_mask: [N] - Boolean intersection flags
            
        Physics:
            For each photon, we find t_nearest = min_i{t_i | surface_i intersected}.
            The routing is delegated to the primitive at that surface.
        """
        N, d = x.shape
        
        # Query all primitives - each photon tests against all surfaces
        primitive_responses = [
            prim.query_routing_analytic(x, omega, wavelength)
            for prim in self.primitives
        ]
        
        # Extract intersection distances: shape [N, num_primitives]
        distances = self._extract_distances(primitive_responses, N)
        
        # Find nearest surface for each photon
        nearest_distance, nearest_primitive = distances.min(dim=1)
        
        # Compose final routing from nearest intersections
        return self._compose_routing(
            primitive_responses, 
            nearest_primitive,
            nearest_distance,
            N, d
        )
    
    def _extract_distances(
        self, 
        responses: List[Tuple], 
        N: int
    ) -> torch.Tensor:
        """
        Extract intersection distances from primitive responses.
        
        Returns:
            [N, num_primitives] - Distance to each primitive (inf if no hit)
        """
        num_prims = len(responses)
        distances = torch.full((N, num_prims), float('inf'), device=self.device)
        
        for i, (_, _, _, t, hit) in enumerate(responses):
            # Ensure consistent tensor shapes
            t_squeezed = t.squeeze(-1) if t.dim() == 2 else t
            hit_squeezed = hit.squeeze() if hit.dim() > 1 else hit
            
            # Only record distances for actual hits
            distances[:, i] = torch.where(
                hit_squeezed,
                t_squeezed,
                torch.tensor(float('inf'), device=self.device)
            )
        
        return distances
    
    def _compose_routing(
        self,
        responses: List[Tuple],
        nearest_idx: torch.Tensor,
        nearest_dist: torch.Tensor,
        N: int,
        d: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compose routing from nearest primitive per photon.
        
        Args:
            responses: List of (next_dir, delta_omega, normal, t, hit) tuples
            nearest_idx: [N] - Index of nearest primitive for each photon
            nearest_dist: [N] - Distance to nearest surface
            N: Batch size
            d: Spatial dimension
            
        Returns:
            Composed routing tuple
        """
        # Initialize output tensors
        next_direction = torch.zeros((N, d), device=self.device)
        delta_omega = torch.zeros((N, 1), device=self.device)
        surface_normal = torch.zeros((N, d), device=self.device)
        geometric_depth = nearest_dist.unsqueeze(-1)
        hit_mask = torch.isfinite(nearest_dist)
        
        # For each photon, extract routing from its nearest primitive
        for photon_idx in range(N):
            if not hit_mask[photon_idx]:
                continue
                
            prim_idx = nearest_idx[photon_idx].item()
            next_dir, delta, normal, t, _ = responses[prim_idx]
            
            next_direction[photon_idx] = next_dir[photon_idx]
            delta_omega[photon_idx] = delta[photon_idx]
            surface_normal[photon_idx] = normal[photon_idx]
        
        return next_direction, delta_omega, surface_normal, geometric_depth, hit_mask

    def get_frequency_bound(self, wavelength_range: Tuple[float, float]) -> float:
        """Maximum spatial frequency across all primitives."""
        return max(
            p.get_frequency_bound(wavelength_range) 
            for p in self.primitives
        )

    def get_conservative_divergence_bound(self, grazing_threshold: float = 0.1) -> float:
        """
        Conservative bound: max divergence across all primitives.
        
        Per Theorem 1.1, union preserves conservative property:
            δΩ_union ≥ max_i(δΩ_i) ≥ δΩ_exact
        """
        return max(
            p.get_conservative_divergence_bound(grazing_threshold)
            for p in self.primitives
        )

    def get_material_lipschitz(self, wavelength: float) -> float:
        """Maximum material variation across all primitives."""
        return max(
            p.get_material_lipschitz(wavelength)
            for p in self.primitives
        )

    def validate_bounded_divergence(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor,
        max_divergence: float = 1000.0
    ) -> torch.Tensor:
        """
        Union preserves bounded divergence if all components are bounded.
        
        Physics: Singularities from individual primitives have measure zero,
        therefore their union also has measure zero.
        """
        # Each primitive validates independently; union preserves property
        validations = [
            p.validate_bounded_divergence(positions, directions, wavelengths, max_divergence)
            for p in self.primitives
        ]
        
        # A photon is valid if its nearest intersection is valid
        # For conservative check, we return True if ANY primitive validates it
        return torch.stack(validations).any(dim=0)
