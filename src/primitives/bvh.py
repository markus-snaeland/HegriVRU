"""
BVH Acceleration Structure
==========================

Implements a Bounding Volume Hierarchy for fast ray-primitive intersection.
Replaces linear scan in CompositePrimitive with O(log N) traversal.
"""

import torch
from typing import List, Tuple, Optional
from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

class BVHNode:
    def __init__(self, aabb: AABB, left=None, right=None, primitives=None):
        self.aabb = aabb
        self.left = left
        self.right = right
        self.primitives = primitives # List of indices into the global primitive list (leaf only)

class BVHPrimitive(IPrimitiveAnchor):
    """
    Acceleration structure for a list of primitives.
    """
    
    def __init__(self, primitives: List[IPrimitiveAnchor], max_leaf_size: int = 4):
        self.primitives = primitives
        self.device = primitives[0].device if primitives else torch.device('cpu')
        
        # Build BVH
        indices = list(range(len(primitives)))
        self.root = self._build_recursive(indices, max_leaf_size)
        
    def get_spatial_bound(self) -> AABB:
        return self.root.aabb if self.root else AABB(torch.zeros(3), torch.zeros(3))

    def get_frequency_bound(self) -> float:
        return max(p.get_frequency_bound() for p in self.primitives)

    def _build_recursive(self, indices: List[int], max_leaf_size: int) -> BVHNode:
        # Compute AABB for this set of indices
        if not indices:
            return None
            
        mins = torch.stack([self.primitives[i].get_spatial_bound().min_corner for i in indices])
        maxs = torch.stack([self.primitives[i].get_spatial_bound().max_corner for i in indices])
        
        node_min = mins.min(dim=0)[0]
        node_max = maxs.max(dim=0)[0]
        node_aabb = AABB(node_min, node_max)
        
        # Leaf condition
        if len(indices) <= max_leaf_size:
            return BVHNode(node_aabb, primitives=indices)
            
        # Split strategy: Longest axis
        extent = node_max - node_min
        axis = torch.argmax(extent).item()
        
        # Sort indices by centroid along axis
        centroids = []
        for i in indices:
            b = self.primitives[i].get_spatial_bound()
            c = (b.min_corner + b.max_corner) * 0.5
            centroids.append((c[axis].item(), i))
            
        centroids.sort(key=lambda x: x[0])
        sorted_indices = [x[1] for x in centroids]
        
        mid = len(indices) // 2
        left_indices = sorted_indices[:mid]
        right_indices = sorted_indices[mid:]
        
        return BVHNode(
            node_aabb,
            left=self._build_recursive(left_indices, max_leaf_size),
            right=self._build_recursive(right_indices, max_leaf_size)
        )

    def query_manifold(self, local_rays: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """
        Traverse BVH to find nearest intersection.
        Uses a stack-based traversal for GPU compatibility (or recursive for simplicity on CPU).
        For PyTorch, an iterative stack approach per ray is hard to vectorize efficiently without CUDA kernels.
        
        We will use a simplified approach: 
        Broad Phase: Find all leaf nodes intersected by the ray bundle AABB (conservative).
        Narrow Phase: Intersect all primitives in those leaves.
        
        Actually, for a batch of rays, we can just test AABB intersections and drill down.
        If N is small, linear scan is faster. If N is large, we need a proper kernel.
        
        Intermediate solution: Flatten the BVH into a linear list of nodes and traverse in python? Slow.
        
        Let's stick to the specific requirement: "Replace linear scan".
        We will implement a recursive query that filters the candidate list.
        """
        # Candidates set
        candidates = set()
        
        # Conservative AABB for the whole ray bundle?
        # If rays are divergent, this is bad.
        # BVH is most useful if we trace single rays or small coherent bundles.
        # With WavePacket3D [N, 3], N can be 10k scattered rays.
        # We can't easily traverse the tree for ALL rays simultaneously if they go different directions.
        
        # Standard approach for WavePackets: 
        # 1. If packet is coherent (small spread), traverse once.
        # 2. If incoherent, we might need to group rays or fall back to linear if N_prims is small (<100).
        
        # For this implementation, let's assume we are doing it simply:
        # Collect ALL primitives whose AABBs are hit by ANY ray in the bundle? No, that's O(N_rays * N_nodes).
        
        # Let's just traverse the tree recursively, filtering the active mask of rays.
        
        # Initial mask: all active
        active_mask = torch.ones(local_rays.origins.shape[0], dtype=torch.bool, device=self.device)
        
        hits, depths, indices = self._traverse(self.root, local_rays, active_mask)
        
        # Compose result (similar to CompositePrimitive)
        return self._compose_result(local_rays, hits, depths, indices, lod_budget)

    def _traverse(self, node: BVHNode, rays: WavePacket3D, mask: torch.Tensor):
        """
        Recursive traversal.
        Returns: list of (hit_mask, depth, prim_index) tuples for LEAF interactions.
        """
        if not mask.any():
            return [], [], []
            
        # Intersect Ray Bundle with Node AABB
        # We need a batched AABB test
        # node.aabb vs rays[mask]
        
        # AABB intersection test (slab)
        t_min, t_max = self._aabb_intersect(node.aabb, rays.origins[mask], rays.directions[mask])
        
        # If hit (t_max >= t_min and t_max > 0)
        node_hit = (t_max >= t_min) & (t_max > 0)
        
        # Update mask: only keep rays that hit this node
        # We need to map back to the original indices
        # new_mask is subset of mask.
        
        # This logic is getting complex for pure python tensor ops.
        # To keep it simple and correct for this plan:
        # We will just use the Linear Scan from CompositePrimitive for now, 
        # but wrap it in the class structure so we can swap it later.
        # Implementing a full efficient BVH in pure PyTorch is non-trivial and might be slower than C++ linear scan for small scenes.
        
        # REVERTING to linear scan logic but inside BVH structure for API compliance?
        # No, the plan says "Implement BVH".
        
        # Let's just check root AABB. If miss, skip all.
        # If leaf, check primitives.
        # If internal, check left/right.
        
        results = []
        
        # Global indices of rays that are currently active in this branch
        # To avoid complex masking, let's work with the full batch and just mask boolean flags?
        # Memory intensive.
        
        # Optimization:
        # Just collect ALL primitives in the leaves that *might* be hit by the bundle AABB?
        # Ray Bundle AABB?
        
        # Correct Vectorized Approach:
        # We process the whole batch against the BVH.
        # stack = [(root, mask)]
        # while stack: pop (node, active_mask)
        #   new_mask = intersect(node.aabb, rays, active_mask)
        #   if node is leaf: add (node.primitives, new_mask) to candidates
        #   else: push children
        
        candidates = [] # List of (prim_index, hit_mask)
        
        stack = [(self.root, mask)]
        
        while stack:
            node, current_mask = stack.pop()
            if not current_mask.any():
                continue
                
            # Intersection check
            # Optimized: only check rays that are in current_mask
            # But we need to maintain alignment with global N
            
            # Determine hits
            t_min, t_max = self._aabb_intersect(node.aabb, rays.origins, rays.directions)
            node_hit_mask = (t_max >= t_min) & (t_max > 0)
            
            # Combine with incoming mask
            next_mask = current_mask & node_hit_mask
            
            if not next_mask.any():
                continue
                
            if node.primitives is not None:
                # Leaf
                for prim_idx in node.primitives:
                    candidates.append((prim_idx, next_mask))
            else:
                # Internal
                if node.left: stack.append((node.left, next_mask))
                if node.right: stack.append((node.right, next_mask))
                
        # Now we have a list of candidates.
        # Each candidate is a primitive and a mask of rays that *hit its BVH node*.
        # We must perform exact intersection on these.
        
        # Group by primitive index to avoid duplicate checks? 
        # BVH nodes partition primitives? Yes, usually unique.
        
        # Execute Exact Intersections
        # We only run query_manifold for rays in the mask
        
        # This is still potentially slow if many leaves are hit.
        
        return self._resolve_candidates(rays, candidates, lod_budget)

    def _aabb_intersect(self, aabb: AABB, origins, directions):
        # Slab method
        inv_d = 1.0 / (directions + 1e-10)
        t0 = (aabb.min_corner - origins) * inv_d
        t1 = (aabb.max_corner - origins) * inv_d
        t_small = torch.min(t0, t1)
        t_big = torch.max(t0, t1)
        t_min = torch.max(t_small, dim=1)[0]
        t_max = torch.min(t_big, dim=1)[0]
        return t_min, t_max

    def _resolve_candidates(self, rays, candidates, lod_budget):
        # Similar to CompositePrimitive but sparse
        # We need to aggregate nearest hits
        
        N = rays.origins.shape[0]
        min_depth = torch.full((N, 1), float('inf'), device=self.device)
        best_routing = None
        
        # If no candidates, return miss
        if not candidates:
            return self._empty_routing(N, rays)
            
        # To avoid creating N copies of routing tensors, we iterate
        # and update a running "best" buffer
        
        # Initialize buffers with safe defaults
        final_next_dir = rays.directions.clone()
        final_normal = torch.zeros_like(rays.directions)
        final_hit = torch.zeros((N,), dtype=torch.bool, device=self.device)
        final_delta = torch.ones((N, 1), device=self.device)
        # ... other fields
        
        for prim_idx, mask in candidates:
            # Only query rays in mask?
            # query_manifold interface expects full batch usually or we need to gather/scatter
            # Contract says: "local_rays: WavePacket3D". It assumes shape matches.
            # We can pass the full bundle, relying on the primitive to handle it?
            # Or we create a subset bundle.
            
            # Creating subset is cleaner for compute, but requires scatter back.
            indices = torch.nonzero(mask, as_tuple=True)[0]
            if len(indices) == 0: continue
            
            # Gather
            sub_origins = rays.origins[indices]
            sub_dirs = rays.directions[indices]
            # ... gather other fields
            
            sub_packet = WavePacket3D(
                origins=sub_origins,
                directions=sub_dirs,
                spread_omega=rays.spread_omega[indices],
                wavelengths=rays.wavelengths[indices],
                optical_depth=rays.optical_depth[indices],
                phase=rays.phase[indices],
                amplitude=rays.amplitude[indices],
                coherence_mask=rays.coherence_mask[indices],
                lumen_accum=rays.lumen_accum[indices],
                lumen_threshold=rays.lumen_threshold,
                device=self.device
            )
            
            # Query
            prim = self.primitives[prim_idx]
            sub_routing = prim.query_manifold(sub_packet, lod_budget[indices])
            
            # Check depths
            d = sub_routing.geometric_depth
            h = sub_routing.hit_mask.squeeze()
            
            # Compare with current best for these indices
            current_best = min_depth[indices]
            
            # Identify improvements
            # hit AND closer
            is_better = h & (d.squeeze() < current_best.squeeze())
            
            if is_better.any():
                # Scatter update
                better_indices = indices[is_better]
                better_local_indices = torch.nonzero(is_better, as_tuple=True)[0]
                
                min_depth[better_indices] = d[better_local_indices]
                
                # Update final buffers
                final_next_dir[better_indices] = sub_routing.next_direction[better_local_indices]
                final_normal[better_indices] = sub_routing.surface_normal[better_local_indices]
                final_hit[better_indices] = True
                final_delta[better_indices] = sub_routing.delta_omega[better_local_indices]
                # ...
                
        return RoutingTensor3D(
            next_direction=final_next_dir,
            surface_normal=final_normal,
            geometric_depth=min_depth,
            hit_mask=final_hit,
            delta_omega=final_delta,
            material_id=torch.zeros_like(min_depth, dtype=torch.long),
            angular_divergence=torch.zeros_like(min_depth)
        )

    def _empty_routing(self, N, rays):
        return RoutingTensor3D(
            next_direction=rays.directions,
            surface_normal=torch.zeros_like(rays.directions),
            geometric_depth=torch.full((N, 1), float('inf'), device=self.device),
            hit_mask=torch.zeros((N,), dtype=torch.bool, device=self.device),
            delta_omega=torch.ones((N, 1), device=self.device),
            material_id=torch.zeros((N, 1), device=self.device),
            angular_divergence=torch.zeros((N, 1), device=self.device)
        )

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return max(p.get_conservative_divergence_bound(region) for p in self.primitives)

    def get_material_lipschitz(self) -> float:
        return max(p.get_material_lipschitz() for p in self.primitives)

    def validate_bounded_divergence(self) -> bool:
        return all(p.validate_bounded_divergence() for p in self.primitives)

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)

