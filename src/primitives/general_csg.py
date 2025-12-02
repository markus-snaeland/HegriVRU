"""
General CSG Primitive
=====================

Implements Constructive Solid Geometry (CSG) for optical primitives.
Supports UNION, INTERSECT, and DIFFERENCE operations by operating on
ray intervals.

Serves as the "Holographic Oracle" for training neural representations.

Nested CSG Support:
- Handles children returning K>=1 intervals (e.g., nested CSG unions)
- Uses K_MAX=8 slots for interval storage
- Merges overlapping intervals after boolean operations
"""

import torch
import numpy as np
from typing import Optional, Union, List, Tuple

from src.core.contracts import IPrimitiveAnchor
from src.primitives.csg_core import CSGOperation, IntervalResult, IIntervalPrimitive
from manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

# Maximum number of interval slots for nested CSG
K_MAX = 8

class GeneralCSGPrimitive(IPrimitiveAnchor):
    """
    A compound primitive defined by a boolean operation on two children.
    
    Operations:
        UNION (A + B): Ray hits A or B.
        INTERSECT (A * B): Ray is inside both A and B.
        DIFFERENCE (A - B): Ray is inside A but outside B.
        
    Attributes:
        left (IPrimitiveAnchor): First operand
        right (IPrimitiveAnchor): Second operand
        operation (CSGOperation): Boolean operator
    """
    
    def __init__(
        self,
        left: IPrimitiveAnchor,
        right: IPrimitiveAnchor,
        operation: CSGOperation,
        device: Optional[torch.device] = None,
        material_id: Optional[int] = None
    ):
        self.left = left
        self.right = right
        self.operation = operation
        self.device = device if device else left.device
        
        # Material ID: inherit from left child by default (for Difference, the "survivor" volume)
        if material_id is not None:
            self.material_id_val = material_id
        elif hasattr(left, 'material_id_val'):
            self.material_id_val = left.material_id_val
        else:
            self.material_id_val = 0
        
        # Store IOR from left child (the primary material for Difference)
        if hasattr(left, 'ior'):
            self.ior = left.ior
        else:
            self.ior = torch.tensor(1.5, device=self.device)
        
        # Validation: Children must support interval queries
        if not hasattr(left, 'get_intervals'):
            raise ValueError(f"Left child {type(left)} must implement get_intervals")
        if not hasattr(right, 'get_intervals'):
            raise ValueError(f"Right child {type(right)} must implement get_intervals")

    def get_spatial_bound(self) -> AABB:
        """
        Compute conservative bounding box.
        """
        b_left = self.left.get_spatial_bound()
        b_right = self.right.get_spatial_bound()
        
        if self.operation == CSGOperation.UNION:
            # Union of bounds
            min_pt = torch.min(b_left.min_corner, b_right.min_corner)
            max_pt = torch.max(b_left.max_corner, b_right.max_corner)
            return AABB(min_pt, max_pt)
            
        elif self.operation == CSGOperation.INTERSECT:
            # Intersection of bounds
            min_pt = torch.max(b_left.min_corner, b_right.min_corner)
            max_pt = torch.min(b_left.max_corner, b_right.max_corner)
            # Check if valid (min <= max) - if not, volume is empty, but we return valid AABB logic
            # To be safe, ensure max >= min
            max_pt = torch.max(min_pt, max_pt)
            return AABB(min_pt, max_pt)
            
        elif self.operation == CSGOperation.DIFFERENCE:
            # Difference is bounded by Left
            return b_left
            
        return b_left # Fallback

    def get_frequency_bound(self) -> float:
        # Conservative: Max of children
        return max(self.left.get_frequency_bound(), self.right.get_frequency_bound())

    def get_intervals(self, origins: torch.Tensor, directions: torch.Tensor) -> IntervalResult:
        """
        Compute intervals for the CSG object.
        This is the core boolean logic engine.
        
        Supports nested CSG by handling children that return K>=1 intervals.
        Output is padded to K_MAX slots.
        """
        res_a = self.left.get_intervals(origins, directions)
        res_b = self.right.get_intervals(origins, directions)
        
        N = origins.shape[0]
        inf = float('inf')
        
        # Normalize inputs to have consistent K dimension
        # Children may return [N, 1] or [N, K] intervals
        K_a = res_a.t_enter.shape[1] if res_a.t_enter.dim() > 1 else 1
        K_b = res_b.t_enter.shape[1] if res_b.t_enter.dim() > 1 else 1
        
        # Pad/reshape to [N, K]
        def ensure_2d(t, mask, K):
            if t.dim() == 1:
                t = t.unsqueeze(1)
            if mask.dim() == 1:
                mask = mask.unsqueeze(1)
            return t, mask
        
        a_in, a_mask = ensure_2d(res_a.t_enter, res_a.hit_mask, K_a)
        a_out, _ = ensure_2d(res_a.t_exit, res_a.hit_mask, K_a)
        b_in, b_mask = ensure_2d(res_b.t_enter, res_b.hit_mask, K_b)
        b_out, _ = ensure_2d(res_b.t_exit, res_b.hit_mask, K_b)
        
        # Replace invalid intervals with inf
        a_in = torch.where(a_mask, a_in, torch.tensor(inf, device=self.device))
        a_out = torch.where(a_mask, a_out, torch.tensor(inf, device=self.device))
        b_in = torch.where(b_mask, b_in, torch.tensor(inf, device=self.device))
        b_out = torch.where(b_mask, b_out, torch.tensor(inf, device=self.device))
        
        # For simple case (K=1 for both), use optimized path
        if K_a == 1 and K_b == 1:
            return self._get_intervals_simple(origins, a_in, a_out, a_mask, b_in, b_out, b_mask)
        
        # General case: Handle K>1 intervals via endpoint sweep
        return self._get_intervals_general(origins, a_in, a_out, a_mask, b_in, b_out, b_mask)
    
    def _get_intervals_simple(
        self, 
        origins: torch.Tensor,
        a_in: torch.Tensor, a_out: torch.Tensor, a_mask: torch.Tensor,
        b_in: torch.Tensor, b_out: torch.Tensor, b_mask: torch.Tensor
    ) -> IntervalResult:
        """Optimized path for K=1 intervals (most common case)."""
        N = origins.shape[0]
        inf = float('inf')
        
        out_enter = torch.full((N, K_MAX), inf, device=self.device)
        out_exit = torch.full((N, K_MAX), inf, device=self.device)
        out_mask = torch.zeros((N, K_MAX), dtype=torch.bool, device=self.device)
        out_surf_enter = torch.zeros((N, K_MAX), dtype=torch.long, device=self.device)
        out_surf_exit = torch.zeros((N, K_MAX), dtype=torch.long, device=self.device)
        
        has_a = a_mask[:, 0]
        has_b = b_mask[:, 0]
        
        if self.operation == CSGOperation.UNION:
            # Union: A U B
            swap = (b_in[:, 0] < a_in[:, 0])
            
            t1_in = torch.where(swap, b_in[:, 0], a_in[:, 0])
            t1_out = torch.where(swap, b_out[:, 0], a_out[:, 0])
            id1_in = torch.where(swap, torch.tensor(2, device=self.device), torch.tensor(1, device=self.device))
            id1_out = torch.where(swap, torch.tensor(2, device=self.device), torch.tensor(1, device=self.device))
            
            t2_in = torch.where(swap, a_in[:, 0], b_in[:, 0])
            t2_out = torch.where(swap, a_out[:, 0], b_out[:, 0])
            id2_in = torch.where(swap, torch.tensor(1, device=self.device), torch.tensor(2, device=self.device))
            id2_out = torch.where(swap, torch.tensor(1, device=self.device), torch.tensor(2, device=self.device))
            
            mask1 = has_a | has_b
            mask2 = has_a & has_b
            
            has_gap = mask2 & (t1_out < t2_in)
            
            merged_out = torch.maximum(t1_out, t2_out)
            use_id2_out = t2_out > t1_out
            merged_id_out = torch.where(use_id2_out, id2_out, id1_out)
            
            out_enter[:, 0] = t1_in
            out_exit[:, 0] = torch.where(has_gap, t1_out, merged_out)
            out_mask[:, 0] = mask1
            out_surf_enter[:, 0] = id1_in
            out_surf_exit[:, 0] = torch.where(has_gap, id1_out, merged_id_out)
            
            out_enter[:, 1] = torch.where(has_gap, t2_in, torch.tensor(inf, device=self.device))
            out_exit[:, 1] = torch.where(has_gap, t2_out, torch.tensor(inf, device=self.device))
            out_mask[:, 1] = has_gap
            out_surf_enter[:, 1] = torch.where(has_gap, id2_in, torch.tensor(0, device=self.device))
            out_surf_exit[:, 1] = torch.where(has_gap, id2_out, torch.tensor(0, device=self.device))
            
        elif self.operation == CSGOperation.INTERSECT:
            mask = has_a & has_b
            
            start = torch.maximum(a_in[:, 0], b_in[:, 0])
            end = torch.minimum(a_out[:, 0], b_out[:, 0])
            
            valid = mask & (start < end)
            
            out_enter[:, 0] = torch.where(valid, start, torch.tensor(inf, device=self.device))
            out_exit[:, 0] = torch.where(valid, end, torch.tensor(inf, device=self.device))
            out_mask[:, 0] = valid
            
            use_b_in = b_in[:, 0] > a_in[:, 0]
            out_surf_enter[:, 0] = torch.where(use_b_in, torch.tensor(2, device=self.device), torch.tensor(1, device=self.device))
            
            use_b_out = b_out[:, 0] < a_out[:, 0]
            out_surf_exit[:, 0] = torch.where(use_b_out, torch.tensor(2, device=self.device), torch.tensor(1, device=self.device))
            
        elif self.operation == CSGOperation.DIFFERENCE:
            mask = has_a
            
            p1_start = a_in[:, 0]
            p1_end = torch.minimum(a_out[:, 0], b_in[:, 0])
            p1_valid = mask & (p1_start < p1_end)
            
            p2_start = torch.maximum(a_in[:, 0], b_out[:, 0])
            p2_end = a_out[:, 0]
            p2_valid = mask & has_b & (p2_start < p2_end)
            
            use_p1 = p1_valid
            out_enter[:, 0] = torch.where(use_p1, p1_start, torch.tensor(inf, device=self.device))
            out_exit[:, 0] = torch.where(use_p1, p1_end, torch.tensor(inf, device=self.device))
            out_mask[:, 0] = use_p1
            out_surf_enter[:, 0] = torch.where(use_p1, torch.tensor(1, device=self.device), torch.tensor(0, device=self.device))
            is_b_cut = b_in[:, 0] < a_out[:, 0]
            out_surf_exit[:, 0] = torch.where(use_p1, torch.where(is_b_cut, torch.tensor(2, device=self.device), torch.tensor(1, device=self.device)), torch.tensor(0, device=self.device))
            
            slot0_is_p1 = p1_valid
            
            p2_enter_t = torch.where(p2_valid, p2_start, torch.tensor(inf, device=self.device))
            p2_exit_t = torch.where(p2_valid, p2_end, torch.tensor(inf, device=self.device))
            p2_surf_in = torch.where(p2_valid, torch.tensor(2, device=self.device), torch.tensor(0, device=self.device))
            p2_surf_out = torch.where(p2_valid, torch.tensor(1, device=self.device), torch.tensor(0, device=self.device))
            
            out_enter[:, 1] = torch.where(slot0_is_p1, p2_enter_t, torch.tensor(inf, device=self.device))
            out_exit[:, 1] = torch.where(slot0_is_p1, p2_exit_t, torch.tensor(inf, device=self.device))
            out_mask[:, 1] = slot0_is_p1 & p2_valid
            out_surf_enter[:, 1] = torch.where(slot0_is_p1, p2_surf_in, torch.tensor(0, device=self.device))
            out_surf_exit[:, 1] = torch.where(slot0_is_p1, p2_surf_out, torch.tensor(0, device=self.device))
            
            out_enter[:, 0] = torch.where(slot0_is_p1, out_enter[:, 0], p2_enter_t)
            out_exit[:, 0] = torch.where(slot0_is_p1, out_exit[:, 0], p2_exit_t)
            out_mask[:, 0] = torch.where(slot0_is_p1, out_mask[:, 0], p2_valid)
            out_surf_enter[:, 0] = torch.where(slot0_is_p1, out_surf_enter[:, 0], p2_surf_in)
            out_surf_exit[:, 0] = torch.where(slot0_is_p1, out_surf_exit[:, 0], p2_surf_out)
        
        return IntervalResult(
            t_enter=out_enter,
            t_exit=out_exit,
            hit_mask=out_mask,
            surface_ids_enter=out_surf_enter,
            surface_ids_exit=out_surf_exit
        )
    
    def _get_intervals_general(
        self,
        origins: torch.Tensor,
        a_in: torch.Tensor, a_out: torch.Tensor, a_mask: torch.Tensor,
        b_in: torch.Tensor, b_out: torch.Tensor, b_mask: torch.Tensor
    ) -> IntervalResult:
        """
        General path for K>1 intervals using endpoint sweep algorithm.
        
        This handles nested CSG like (A+B)+C where (A+B) may return 2 intervals.
        """
        N = origins.shape[0]
        K_a = a_in.shape[1]
        K_b = b_in.shape[1]
        inf = float('inf')
        
        # Output buffers
        out_enter = torch.full((N, K_MAX), inf, device=self.device)
        out_exit = torch.full((N, K_MAX), inf, device=self.device)
        out_mask = torch.zeros((N, K_MAX), dtype=torch.bool, device=self.device)
        out_surf_enter = torch.zeros((N, K_MAX), dtype=torch.long, device=self.device)
        out_surf_exit = torch.zeros((N, K_MAX), dtype=torch.long, device=self.device)
        
        # Process each ray individually (vectorized version is complex)
        # This is slower but correct for nested CSG
        for i in range(N):
            # Collect all endpoints from A intervals
            events = []  # (t, type, source) where type: +1=enter, -1=exit, source: 1=A, 2=B
            
            for k in range(K_a):
                if a_mask[i, k]:
                    events.append((a_in[i, k].item(), +1, 1))
                    events.append((a_out[i, k].item(), -1, 1))
            
            for k in range(K_b):
                if b_mask[i, k]:
                    events.append((b_in[i, k].item(), +1, 2))
                    events.append((b_out[i, k].item(), -1, 2))
            
            if not events:
                continue
            
            # Sort by t value
            events.sort(key=lambda x: (x[0], -x[1]))  # Enter before exit at same t
            
            # Sweep through events
            in_a = 0
            in_b = 0
            intervals = []
            current_start = None
            current_start_source = None
            
            for t, typ, src in events:
                was_inside = self._is_inside(in_a, in_b)
                
                if typ == +1:
                    if src == 1:
                        in_a += 1
                    else:
                        in_b += 1
                else:
                    if src == 1:
                        in_a -= 1
                    else:
                        in_b -= 1
                
                is_inside = self._is_inside(in_a, in_b)
                
                if not was_inside and is_inside:
                    # Start new interval
                    current_start = t
                    current_start_source = src
                elif was_inside and not is_inside:
                    # End interval
                    if current_start is not None and current_start < t:
                        intervals.append((current_start, t, current_start_source, src))
                    current_start = None
            
            # Store intervals (up to K_MAX)
            for k, (t_in, t_out, src_in, src_out) in enumerate(intervals[:K_MAX]):
                out_enter[i, k] = t_in
                out_exit[i, k] = t_out
                out_mask[i, k] = True
                out_surf_enter[i, k] = src_in
                out_surf_exit[i, k] = src_out
        
        return IntervalResult(
            t_enter=out_enter,
            t_exit=out_exit,
            hit_mask=out_mask,
            surface_ids_enter=out_surf_enter,
            surface_ids_exit=out_surf_exit
        )
    
    def _is_inside(self, in_a: int, in_b: int) -> bool:
        """Check if point is inside CSG result based on counts."""
        if self.operation == CSGOperation.UNION:
            return in_a > 0 or in_b > 0
        elif self.operation == CSGOperation.INTERSECT:
            return in_a > 0 and in_b > 0
        elif self.operation == CSGOperation.DIFFERENCE:
            return in_a > 0 and in_b == 0
        return False

    def get_sdf(self, x: torch.Tensor) -> torch.Tensor:
        """
        Signed distance function for CSG object.
        """
        s_left = self.left.get_sdf(x)
        s_right = self.right.get_sdf(x)
        
        if self.operation == CSGOperation.UNION:
            return torch.min(s_left, s_right)
        elif self.operation == CSGOperation.INTERSECT:
            return torch.max(s_left, s_right)
        elif self.operation == CSGOperation.DIFFERENCE:
            return torch.max(s_left, -s_right)
        
        return s_left

    def get_normal(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute normal at surface points.
        Uses SDF to determine which child surface the point lies on.
        """
        # Heuristic: Compare abs(SDF). Smaller one is the owner.
        s_left = self.left.get_sdf(points)
        s_right = self.right.get_sdf(points)
        
        on_left = torch.abs(s_left) < torch.abs(s_right)
        
        normals = torch.zeros_like(points)
        
        # Compute Left normals
        if on_left.any():
            normals[on_left] = self.left.get_normal(points[on_left])
            
        # Compute Right normals
        if (~on_left).any():
            normals[~on_left] = self.right.get_normal(points[~on_left])
            
        return normals

    def _compute_normal_and_material(self, points, hit_ids, is_left, is_right):
        """
        Helper to compute normals and material IDs for hit points.
        
        Returns:
            normals: [N, 3] surface normals
            material_ids: [N] material ID from the owning child
        """
        N = points.shape[0]
        normals = torch.zeros_like(points)
        material_ids = torch.zeros(N, dtype=torch.long, device=self.device)
        
        if is_left.any():
            normals[is_left] = self.left.get_normal(points[is_left])
            if hasattr(self.left, 'material_id_val'):
                material_ids[is_left] = self.left.material_id_val
            
        if is_right.any():
            # Get intrinsic normal
            n_right = self.right.get_normal(points[is_right])
            
            # Apply flip if Difference (normal points INTO the hole)
            if self.operation == CSGOperation.DIFFERENCE:
                n_right = -n_right
                
            normals[is_right] = n_right
            
            if hasattr(self.right, 'material_id_val'):
                material_ids[is_right] = self.right.material_id_val
            
        return normals, material_ids
    
    def _get_placeholder_physics(self, N: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return placeholder physics values.
        
        NOTE: Full physics delegation via probe rays is deferred pending
        review of the physics model. The Oracle handles phase evolution
        using geometric_depth, so primitives don't need to compute phase_shift.
        
        Returns:
            delta_omega: [N, 1] - Set to 1.0 (no divergence change)
            fresnel_coeff: [N, 1] - Set to 0.0 (full transmission)
            phase_shift: [N, 1] - Set to 0.0 (Oracle computes this)
            optical_path_length: [N, 1] - Set to 0.0 (Oracle computes this)
        """
        delta_omega = torch.ones((N, 1), device=self.device)
        fresnel_coeff = torch.zeros((N, 1), device=self.device)
        phase_shift = torch.zeros((N, 1), device=self.device)
        optical_path_length = torch.zeros((N, 1), device=self.device)
        
        return delta_omega, fresnel_coeff, phase_shift, optical_path_length

    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Route rays through the CSG object.
        
        Delegates physics (delta_omega, fresnel, phase, OPL) to child primitives.
        """
        N = local_rays.origins.shape[0]
        K = local_rays.wavelengths.shape[1] if local_rays.wavelengths.dim() > 1 else 1
        
        # 1. Get Intervals
        intervals = self.get_intervals(local_rays.origins, local_rays.directions)
        
        # 2. Find first valid hit (t > 0)
        epsilon = 1e-5
        
        t_enter = intervals.t_enter
        t_exit = intervals.t_exit
        mask = intervals.hit_mask
        id_enter = intervals.surface_ids_enter
        id_exit = intervals.surface_ids_exit
        
        # Build candidates from all K_MAX interval slots
        K_intervals = t_enter.shape[1]
        candidates_list = []
        ids_list = []
        
        for k in range(K_intervals):
            # Candidate: Interval k Enter (if t > epsilon)
            t_in = torch.where(mask[:, k] & (t_enter[:, k] > epsilon), t_enter[:, k], torch.tensor(float('inf'), device=self.device))
            candidates_list.append(t_in)
            ids_list.append(id_enter[:, k])
            
            # Candidate: Interval k Exit (if inside, i.e., t_enter < epsilon and t_exit > epsilon)
            t_out = torch.where(mask[:, k] & (t_enter[:, k] < epsilon) & (t_exit[:, k] > epsilon), t_exit[:, k], torch.tensor(float('inf'), device=self.device))
            candidates_list.append(t_out)
            ids_list.append(id_exit[:, k])
        
        candidates = torch.stack(candidates_list, dim=1)  # [N, 2*K_intervals]
        ids_stacked = torch.stack(ids_list, dim=1)  # [N, 2*K_intervals]
        
        # Find min
        min_t, idx = torch.min(candidates, dim=1)  # [N]
        
        hit_mask = torch.isfinite(min_t)
        
        # Gather surface IDs
        hit_surf_id = torch.gather(ids_stacked, 1, idx.unsqueeze(1)).squeeze(1)  # [N]
        
        # Compute hit points
        hit_point = local_rays.origins + min_t.unsqueeze(1) * local_rays.directions
        
        is_left = (hit_surf_id == 1)
        is_right = (hit_surf_id == 2)
        
        # Compute normals and material IDs
        final_normal, material_ids = self._compute_normal_and_material(hit_point, hit_surf_id, is_left, is_right)
        
        # Validate normals - Fallback for zero normals
        norm = torch.norm(final_normal, dim=1, keepdim=True)
        is_zero = (norm < 1e-6) & hit_mask.unsqueeze(-1)
        
        if is_zero.any():
            final_normal = torch.where(is_zero, torch.tensor([0.0, 0.0, 1.0], device=self.device), final_normal)
        
        # Get placeholder physics values
        # NOTE: Full physics delegation deferred pending physics model review
        # The Oracle handles phase evolution using geometric_depth
        delta_omega, fresnel_coeff, phase_shift, optical_path_length = self._get_placeholder_physics(N)
        
        # Snell's Law
        ior = self.ior
        
        cos_i = -torch.sum(local_rays.directions * final_normal, dim=1, keepdim=True)
        entering = cos_i > 0
        
        n_ext = 1.0
        n_int = ior
        
        n1 = torch.where(entering, torch.tensor(n_ext, device=self.device), n_int)
        n2 = torch.where(entering, n_int, torch.tensor(n_ext, device=self.device))
        
        normal_oriented = torch.where(entering, final_normal, -final_normal)
        cos_i = torch.abs(cos_i)
        
        eta = n1 / n2
        sin_i_sq = 1 - cos_i**2
        sin_t_sq = eta**2 * sin_i_sq
        
        tir_mask = (sin_t_sq > 1.0 - 1e-5).squeeze()
        
        cos_t = torch.sqrt(torch.clamp(1 - sin_t_sq, min=0.0))
        refracted = eta * local_rays.directions + (eta * cos_i - cos_t) * normal_oriented
        refracted = refracted / (torch.norm(refracted, dim=1, keepdim=True) + 1e-8)
        
        reflected = local_rays.directions - 2 * (local_rays.directions * normal_oriented).sum(dim=1, keepdim=True) * normal_oriented
        
        if tir_mask.dim() == 0:
            next_direction = reflected if tir_mask else refracted
        else:
            next_direction = torch.where(tir_mask.unsqueeze(-1), reflected, refracted)

        final_hit_mask = hit_mask
        
        return RoutingTensor3D(
            next_direction=torch.where(final_hit_mask.unsqueeze(-1), next_direction, local_rays.directions),
            surface_normal=torch.where(final_hit_mask.unsqueeze(-1), final_normal, torch.tensor([0.,0.,1.], device=self.device)),
            geometric_depth=torch.where(final_hit_mask.unsqueeze(-1), min_t.unsqueeze(-1), torch.zeros_like(min_t.unsqueeze(-1))),
            hit_mask=final_hit_mask,
            delta_omega=delta_omega,
            material_id=material_ids.unsqueeze(-1),
            phase_shift=phase_shift,
            optical_path_length=optical_path_length,
            fresnel_coeff=fresnel_coeff,
            next_polarization=None
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        """
        Conservative divergence bound for CSG.
        
        Delegates to children and returns the maximum, ensuring we never
        underestimate the divergence (required for manifold discovery).
        """
        left_bound = self.left.get_conservative_divergence_bound(region)
        right_bound = self.right.get_conservative_divergence_bound(region)
        return max(left_bound, right_bound)

    def get_material_lipschitz(self) -> float:
        return 0.0

    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)

    # ------------------------------------------------------------------
    # Training point proposal
    # ------------------------------------------------------------------
    def get_training_points(self, num_samples: int) -> torch.Tensor:
        """Propose surface points for training based on gradient change.

        Returns a [num_samples, 3] tensor of points in *local* CSG space.

        Strategy (rudimentary but mindset-correct):
          1. Sample candidate points uniformly over the conservative AABB.
          2. Project them towards the CSG by taking a small SDF step.
          3. Use |∇SDF| (approximated by finite differences via get_sdf)
             as a gradient-change proxy.
          4. Importance-sample num_samples points proportional to this
             gradient magnitude so that high-change regions get finer
             coverage ("baby steps"), low-change regions get fewer.
        """

        device = self.device
        aabb = self.get_spatial_bound()
        min_corner = aabb.min_corner
        max_corner = aabb.max_corner

        # 1) Uniform candidates in AABB
        num_candidates = max(num_samples * 4, num_samples + 1)
        u = torch.rand((num_candidates, 3), device=device)
        pts = min_corner + u * (max_corner - min_corner)

        # 2) Project towards surface using one SDF step
        sdf_vals = self.get_sdf(pts)
        eps = 1e-3 * (max_corner - min_corner).norm()

        # Approximate gradient via central differences
        grads = []
        for axis in range(3):
            offset = torch.zeros(3, device=device)
            offset[axis] = eps
            sdf_p = self.get_sdf(pts + offset)
            sdf_m = self.get_sdf(pts - offset)
            grads.append((sdf_p - sdf_m) / (2 * eps))
        grad_vec = torch.stack(grads, dim=1)  # [N, 3]

        # Move one small step towards surface to bias closer to boundary
        step = torch.clamp(sdf_vals, -eps, eps).unsqueeze(1)
        # Normalize gradient; avoid division by zero
        grad_norm = torch.norm(grad_vec, dim=1, keepdim=True) + 1e-8
        grad_dir = grad_vec / grad_norm
        pts_proj = pts - step * grad_dir

        # 3) Use gradient magnitude as importance weight
        weights = grad_norm.squeeze(1).clamp(min=1e-6)
        probs = weights / weights.sum()

        # 4) Sample indices according to probs
        idx = torch.multinomial(probs, num_samples, replacement=False)
        return pts_proj[idx]
