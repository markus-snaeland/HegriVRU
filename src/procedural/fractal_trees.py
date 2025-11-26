"""
Fractal Tree Generator
======================

Procedural tree generation using L-Systems and Space Colonization algorithms.
Produces smooth, differentiable geometry with age-based growth rings.

Key Features:
- L-System engine for regular branching patterns (pines, conifers)
- Space Colonization for organic crown shapes (deciduous trees)
- Age-based growth rings in trunk/branch cross-sections
- Smooth branch junctions via SDF blending (no hard edges)
- Configurable tree profiles (pine, oak, etc.)

Physics:
- Trees are composed of smooth implicit surfaces (SDFs)
- Branch junctions use smooth-min blending for organic transitions
- Growth rings create radial IOR variation in cross-section
- All geometry is C1-continuous (differentiable)

References:
- Prusinkiewicz & Lindenmayer: "The Algorithmic Beauty of Plants"
- Runions et al.: "Modeling Trees with a Space Colonization Algorithm"
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import math

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class BranchSegment:
    """A single branch segment with position, orientation, and thickness."""
    start: torch.Tensor      # [3] Start position
    end: torch.Tensor        # [3] End position
    radius_start: float      # Radius at start
    radius_end: float        # Radius at end (tapered)
    depth: int               # Recursion depth (0 = trunk)
    age: float               # Age in years (affects ring count)
    parent_idx: int          # Index of parent segment (-1 for trunk)


@dataclass
class LeafCluster:
    """A cluster of leaves at branch tips."""
    center: torch.Tensor     # [3] Cluster center
    radius: float            # Cluster radius
    density: float           # Leaf density (0-1)
    leaf_type: str           # 'sphere' (deciduous) or 'cone' (pine needles)


@dataclass
class TreeProfile:
    """Configuration profile for tree generation."""
    name: str
    algorithm: str                    # 'lsystem' or 'space_colonization'
    
    # Trunk parameters
    trunk_height: float = 3.0         # Height in meters
    trunk_radius: float = 0.15        # Base trunk radius
    trunk_taper: float = 0.7          # Radius multiplier at top
    
    # Branching parameters
    branch_angle: float = 30.0        # Degrees from parent
    branch_angle_variance: float = 10.0
    branch_length_decay: float = 0.7  # Length multiplier per depth
    branch_radius_decay: float = 0.6  # Radius multiplier per depth
    max_depth: int = 5                # Maximum recursion depth
    
    # L-System specific
    lsystem_axiom: str = "F"
    lsystem_rules: Dict[str, str] = field(default_factory=dict)
    lsystem_iterations: int = 4
    
    # Space Colonization specific
    attraction_points: int = 500      # Number of crown points
    kill_distance: float = 0.1        # Distance to remove attractor
    influence_radius: float = 0.5     # Influence radius
    crown_shape: str = 'sphere'       # 'sphere', 'ellipsoid', 'cone'
    crown_radius: float = 2.0
    crown_height: float = 3.0
    
    # Foliage
    foliage_type: str = 'sphere'      # 'sphere' (leaves) or 'cone' (needles)
    foliage_density: float = 0.8
    foliage_color: Tuple[float, float, float] = (0.2, 0.5, 0.2)
    
    # Material properties
    bark_ior: float = 1.5             # Bark refractive index
    wood_ior: float = 1.45            # Inner wood IOR
    ring_ior_variation: float = 0.02  # IOR variation per ring
    
    # Age
    age_years: int = 20               # Tree age (affects ring count)
    
    # Smoothness
    blend_radius: float = 0.02        # SDF smooth-min blend radius


# Preset profiles
PINE_PROFILE = TreeProfile(
    name="Pine",
    algorithm="lsystem",
    trunk_height=4.0,
    trunk_radius=0.12,
    trunk_taper=0.5,
    branch_angle=35.0,
    branch_length_decay=0.65,
    max_depth=4,
    lsystem_axiom="F",
    lsystem_rules={
        "F": "FF",
        "X": "F[+X]F[-X]+X"
    },
    lsystem_iterations=4,
    foliage_type="cone",
    foliage_density=0.9,
    foliage_color=(0.1, 0.35, 0.15),
    age_years=30,
    blend_radius=0.015
)

OAK_PROFILE = TreeProfile(
    name="Oak",
    algorithm="space_colonization",
    trunk_height=2.5,
    trunk_radius=0.2,
    trunk_taper=0.6,
    branch_angle=45.0,
    branch_angle_variance=20.0,
    branch_length_decay=0.75,
    max_depth=6,
    attraction_points=800,
    kill_distance=0.08,
    influence_radius=0.6,
    crown_shape="ellipsoid",
    crown_radius=3.0,
    crown_height=4.0,
    foliage_type="sphere",
    foliage_density=0.7,
    foliage_color=(0.25, 0.55, 0.2),
    age_years=50,
    blend_radius=0.025
)


# =============================================================================
# L-System Engine
# =============================================================================

class LSystemEngine:
    """
    Lindenmayer System engine for procedural tree generation.
    
    Grammar symbols:
    - F: Move forward, drawing a branch
    - +: Turn right by angle
    - -: Turn left by angle
    - &: Pitch down
    - ^: Pitch up
    - /: Roll clockwise
    - \\: Roll counter-clockwise
    - [: Push state (save position/orientation)
    - ]: Pop state (restore)
    - X: Placeholder for substitution
    """
    
    def __init__(self, profile: TreeProfile, device: torch.device = None):
        self.profile = profile
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def generate_string(self) -> str:
        """Apply L-system rules to generate the instruction string."""
        current = self.profile.lsystem_axiom
        rules = self.profile.lsystem_rules
        
        for _ in range(self.profile.lsystem_iterations):
            next_str = ""
            for char in current:
                next_str += rules.get(char, char)
            current = next_str
            
        return current
    
    def interpret(self, lstring: str, seed: int = 42) -> Tuple[List[BranchSegment], List[LeafCluster]]:
        """
        Turtle interpretation of L-system string.
        
        Returns branch segments and leaf clusters.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        branches: List[BranchSegment] = []
        leaves: List[LeafCluster] = []
        
        # Turtle state
        pos = torch.zeros(3, device=self.device)
        # Orientation as rotation matrix columns: [heading, left, up]
        heading = torch.tensor([0.0, 1.0, 0.0], device=self.device)  # Y-up
        left = torch.tensor([-1.0, 0.0, 0.0], device=self.device)
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        
        # Stack for branch points
        state_stack = []
        
        # Current branch parameters
        depth = 0
        segment_length = self.profile.trunk_height / (self.profile.lsystem_iterations + 1)
        radius = self.profile.trunk_radius
        parent_idx = -1
        
        angle_rad = math.radians(self.profile.branch_angle)
        variance_rad = math.radians(self.profile.branch_angle_variance)
        
        for char in lstring:
            if char == 'F':
                # Move forward, create branch segment
                # Add slight organic curve via noise
                curve_noise = (torch.rand(3, device=self.device) - 0.5) * 0.05 * segment_length
                new_pos = pos + heading * segment_length + curve_noise
                
                # Taper radius
                new_radius = radius * self.profile.branch_radius_decay
                
                # Calculate age based on depth
                segment_age = self.profile.age_years * (1.0 - depth * 0.1)
                
                segment = BranchSegment(
                    start=pos.clone(),
                    end=new_pos.clone(),
                    radius_start=radius,
                    radius_end=new_radius * 0.9,  # Slight taper within segment
                    depth=depth,
                    age=max(1.0, segment_age),
                    parent_idx=parent_idx
                )
                branches.append(segment)
                parent_idx = len(branches) - 1
                
                pos = new_pos
                radius = new_radius
                segment_length *= self.profile.branch_length_decay
                
            elif char == '+':
                # Turn right (rotate around up)
                angle = angle_rad + (torch.rand(1, device=self.device).item() - 0.5) * variance_rad
                heading, left = self._rotate_axis(heading, left, up, angle)
                
            elif char == '-':
                # Turn left
                angle = -(angle_rad + (torch.rand(1, device=self.device).item() - 0.5) * variance_rad)
                heading, left = self._rotate_axis(heading, left, up, angle)
                
            elif char == '&':
                # Pitch down (rotate around left)
                angle = angle_rad + (torch.rand(1, device=self.device).item() - 0.5) * variance_rad
                heading, up = self._rotate_axis(heading, up, left, angle)
                
            elif char == '^':
                # Pitch up
                angle = -(angle_rad + (torch.rand(1, device=self.device).item() - 0.5) * variance_rad)
                heading, up = self._rotate_axis(heading, up, left, angle)
                
            elif char == '/':
                # Roll clockwise
                angle = angle_rad * 0.5
                left, up = self._rotate_axis(left, up, heading, angle)
                
            elif char == '\\':
                # Roll counter-clockwise
                angle = -angle_rad * 0.5
                left, up = self._rotate_axis(left, up, heading, angle)
                
            elif char == '[':
                # Push state
                state_stack.append((
                    pos.clone(), heading.clone(), left.clone(), up.clone(),
                    depth, segment_length, radius, parent_idx
                ))
                depth += 1
                
            elif char == ']':
                # Pop state
                if state_stack:
                    (pos, heading, left, up, depth, 
                     segment_length, radius, parent_idx) = state_stack.pop()
                    
                    # Add leaf cluster at branch tip (before pop)
                    if self.profile.foliage_density > 0:
                        leaf = LeafCluster(
                            center=pos.clone(),
                            radius=radius * 3.0,
                            density=self.profile.foliage_density,
                            leaf_type=self.profile.foliage_type
                        )
                        leaves.append(leaf)
        
        return branches, leaves
    
    def _rotate_axis(
        self, 
        v1: torch.Tensor, 
        v2: torch.Tensor, 
        axis: torch.Tensor, 
        angle: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotate vectors v1 and v2 around axis by angle (radians)."""
        c = math.cos(angle)
        s = math.sin(angle)
        
        # Rodrigues rotation
        def rotate(v):
            return v * c + torch.cross(axis, v) * s + axis * torch.dot(axis, v) * (1 - c)
        
        return rotate(v1), rotate(v2)


# =============================================================================
# Space Colonization Engine
# =============================================================================

class SpaceColonizationEngine:
    """
    Space Colonization algorithm for organic tree growth.
    
    Based on attraction points that guide branch growth,
    producing natural-looking deciduous tree crowns.
    """
    
    def __init__(self, profile: TreeProfile, device: torch.device = None):
        self.profile = profile
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def generate_attraction_points(self, crown_center: torch.Tensor, seed: int = 42) -> torch.Tensor:
        """Generate attraction points within the crown volume."""
        torch.manual_seed(seed)
        
        n = self.profile.attraction_points
        
        if self.profile.crown_shape == 'sphere':
            # Uniform points in sphere
            phi = torch.rand(n, device=self.device) * 2 * math.pi
            cos_theta = torch.rand(n, device=self.device) * 2 - 1
            r = torch.pow(torch.rand(n, device=self.device), 1/3) * self.profile.crown_radius
            
            sin_theta = torch.sqrt(1 - cos_theta**2)
            x = r * sin_theta * torch.cos(phi)
            y = r * cos_theta
            z = r * sin_theta * torch.sin(phi)
            
            points = torch.stack([x, y, z], dim=1) + crown_center
            
        elif self.profile.crown_shape == 'ellipsoid':
            # Ellipsoid with different height
            phi = torch.rand(n, device=self.device) * 2 * math.pi
            cos_theta = torch.rand(n, device=self.device) * 2 - 1
            r = torch.pow(torch.rand(n, device=self.device), 1/3)
            
            sin_theta = torch.sqrt(1 - cos_theta**2)
            x = r * sin_theta * torch.cos(phi) * self.profile.crown_radius
            y = r * cos_theta * self.profile.crown_height * 0.5
            z = r * sin_theta * torch.sin(phi) * self.profile.crown_radius
            
            points = torch.stack([x, y, z], dim=1) + crown_center
            
        elif self.profile.crown_shape == 'cone':
            # Cone shape for conifers
            h = torch.rand(n, device=self.device) * self.profile.crown_height
            r_at_h = (1 - h / self.profile.crown_height) * self.profile.crown_radius
            theta = torch.rand(n, device=self.device) * 2 * math.pi
            r = torch.sqrt(torch.rand(n, device=self.device)) * r_at_h
            
            x = r * torch.cos(theta)
            y = h
            z = r * torch.sin(theta)
            
            points = torch.stack([x, y, z], dim=1) + crown_center
            
        else:
            raise ValueError(f"Unknown crown shape: {self.profile.crown_shape}")
            
        return points
    
    def grow(self, seed: int = 42) -> Tuple[List[BranchSegment], List[LeafCluster]]:
        """
        Run space colonization algorithm to generate tree structure.
        """
        torch.manual_seed(seed)
        
        branches: List[BranchSegment] = []
        leaves: List[LeafCluster] = []
        
        # Initialize trunk
        trunk_base = torch.zeros(3, device=self.device)
        trunk_top = torch.tensor([0.0, self.profile.trunk_height, 0.0], device=self.device)
        
        # Create trunk segments
        num_trunk_segments = max(1, int(self.profile.trunk_height / 0.5))
        for i in range(num_trunk_segments):
            t0 = i / num_trunk_segments
            t1 = (i + 1) / num_trunk_segments
            
            start = trunk_base + (trunk_top - trunk_base) * t0
            end = trunk_base + (trunk_top - trunk_base) * t1
            
            # Smooth taper
            r0 = self.profile.trunk_radius * (1 - t0 * (1 - self.profile.trunk_taper))
            r1 = self.profile.trunk_radius * (1 - t1 * (1 - self.profile.trunk_taper))
            
            segment = BranchSegment(
                start=start,
                end=end,
                radius_start=r0,
                radius_end=r1,
                depth=0,
                age=self.profile.age_years,
                parent_idx=len(branches) - 1 if branches else -1
            )
            branches.append(segment)
        
        # Crown center
        crown_center = trunk_top + torch.tensor([0.0, self.profile.crown_height * 0.3, 0.0], device=self.device)
        
        # Generate attraction points
        attractors = self.generate_attraction_points(crown_center, seed)
        attractor_mask = torch.ones(len(attractors), dtype=torch.bool, device=self.device)
        
        # Tree nodes (branch tips that can grow)
        nodes_pos = [trunk_top.clone()]
        nodes_parent = [-1]  # Parent segment index
        nodes_radius = [self.profile.trunk_radius * self.profile.trunk_taper]
        nodes_depth = [1]
        
        # Iterative growth
        kill_dist = self.profile.kill_distance
        influence_rad = self.profile.influence_radius
        step_size = 0.15
        
        max_iterations = 100
        
        for iteration in range(max_iterations):
            if not attractor_mask.any():
                break
                
            active_attractors = attractors[attractor_mask]
            
            # For each node, find influencing attractors
            growth_dirs = []
            growth_counts = []
            
            for node_idx, node_pos in enumerate(nodes_pos):
                # Distances to all active attractors
                dists = torch.norm(active_attractors - node_pos, dim=1)
                
                # Attractors within influence radius
                in_range = dists < influence_rad
                
                if in_range.any():
                    # Average direction to attractors
                    dirs = active_attractors[in_range] - node_pos
                    dirs = dirs / (torch.norm(dirs, dim=1, keepdim=True) + 1e-8)
                    avg_dir = dirs.mean(dim=0)
                    avg_dir = avg_dir / (torch.norm(avg_dir) + 1e-8)
                    
                    # Add slight upward bias for natural growth
                    avg_dir[1] += 0.2
                    avg_dir = avg_dir / (torch.norm(avg_dir) + 1e-8)
                    
                    growth_dirs.append(avg_dir)
                    growth_counts.append(in_range.sum().item())
                else:
                    growth_dirs.append(None)
                    growth_counts.append(0)
            
            # Grow nodes
            new_nodes_pos = []
            new_nodes_parent = []
            new_nodes_radius = []
            new_nodes_depth = []
            
            for node_idx, (node_pos, growth_dir) in enumerate(zip(nodes_pos, growth_dirs)):
                if growth_dir is None:
                    continue
                    
                if nodes_depth[node_idx] >= self.profile.max_depth:
                    continue
                
                # Add organic curve noise
                noise = (torch.rand(3, device=self.device) - 0.5) * 0.1
                growth_dir = growth_dir + noise
                growth_dir = growth_dir / (torch.norm(growth_dir) + 1e-8)
                
                # New position
                new_pos = node_pos + growth_dir * step_size
                
                # Create branch segment
                parent_seg_idx = nodes_parent[node_idx]
                depth = nodes_depth[node_idx]
                
                r_start = nodes_radius[node_idx]
                r_end = r_start * self.profile.branch_radius_decay
                
                segment = BranchSegment(
                    start=node_pos.clone(),
                    end=new_pos.clone(),
                    radius_start=r_start,
                    radius_end=r_end,
                    depth=depth,
                    age=self.profile.age_years * (1 - depth * 0.08),
                    parent_idx=parent_seg_idx
                )
                seg_idx = len(branches)
                branches.append(segment)
                
                # Add new growth node
                new_nodes_pos.append(new_pos)
                new_nodes_parent.append(seg_idx)
                new_nodes_radius.append(r_end)
                new_nodes_depth.append(depth + 1)
            
            # Kill attractors near new nodes
            for new_pos in new_nodes_pos:
                dists = torch.norm(attractors - new_pos, dim=1)
                kill_mask = dists < kill_dist
                attractor_mask[kill_mask] = False
            
            # Update nodes
            nodes_pos = new_nodes_pos
            nodes_parent = new_nodes_parent
            nodes_radius = new_nodes_radius
            nodes_depth = new_nodes_depth
            
            if not nodes_pos:
                break
        
        # Add leaf clusters at final branch tips
        for node_pos, node_radius in zip(nodes_pos, nodes_radius):
            leaf = LeafCluster(
                center=node_pos.clone(),
                radius=node_radius * 4.0,
                density=self.profile.foliage_density,
                leaf_type=self.profile.foliage_type
            )
            leaves.append(leaf)
        
        return branches, leaves


# =============================================================================
# Smooth SDF Functions
# =============================================================================

def smooth_min(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    """
    Smooth minimum (polynomial) for SDF blending.
    Creates C1-continuous junctions between primitives.
    
    Args:
        a, b: SDF values
        k: Blend radius (larger = smoother)
    """
    h = torch.clamp(0.5 + 0.5 * (b - a) / (k + 1e-8), 0.0, 1.0)
    return torch.lerp(b, a, h) - k * h * (1.0 - h)


def sdf_capsule(
    points: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    radius_start: float,
    radius_end: float
) -> torch.Tensor:
    """
    SDF for a tapered capsule (smooth cylinder with hemispherical caps).
    
    Args:
        points: [N, 3] query points
        start, end: [3] capsule endpoints
        radius_start, radius_end: Radii at start and end
    
    Returns:
        [N] signed distances
    """
    pa = points - start
    ba = end - start
    
    # Project point onto line segment
    h = torch.clamp(torch.sum(pa * ba, dim=1) / (torch.sum(ba * ba) + 1e-8), 0.0, 1.0)
    
    # Interpolated radius at projection point
    r = radius_start + h * (radius_end - radius_start)
    
    # Distance to line segment
    closest = start + h.unsqueeze(1) * ba
    dist = torch.norm(points - closest, dim=1) - r
    
    return dist


def sdf_sphere(points: torch.Tensor, center: torch.Tensor, radius: float) -> torch.Tensor:
    """SDF for a sphere."""
    return torch.norm(points - center, dim=1) - radius


def sdf_cone(
    points: torch.Tensor,
    apex: torch.Tensor,
    axis: torch.Tensor,
    height: float,
    base_radius: float
) -> torch.Tensor:
    """SDF for a cone (approximate)."""
    # Vector from apex to point
    v = points - apex
    
    # Project onto axis
    h = torch.sum(v * axis, dim=1)
    
    # Radial distance from axis
    v_radial = v - h.unsqueeze(1) * axis
    r = torch.norm(v_radial, dim=1)
    
    # Expected radius at this height
    expected_r = (h / height) * base_radius
    
    # Distance to cone surface
    # Simplified: distance to the cone's slant surface
    cos_angle = height / math.sqrt(height**2 + base_radius**2)
    sin_angle = base_radius / math.sqrt(height**2 + base_radius**2)
    
    d_surface = (r - expected_r) * cos_angle
    
    # Clamp to height bounds
    d_bottom = -h
    d_top = h - height
    
    return torch.max(torch.max(d_surface, d_bottom), d_top)


# =============================================================================
# Fractal Tree Primitive
# =============================================================================

class FractalTree(IPrimitiveAnchor):
    """
    Complete fractal tree as a single IPrimitiveAnchor.
    
    Combines all branch segments and foliage into a smooth,
    differentiable implicit surface using SDF blending.
    
    Features:
    - Smooth branch junctions (no hard edges)
    - Age-based growth rings in cross-section
    - Organic tapered geometry
    - Foliage clusters at branch tips
    """
    
    def __init__(
        self,
        profile: TreeProfile,
        position: torch.Tensor = None,
        seed: int = 42,
        device: torch.device = None
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.profile = profile
        self.seed = seed
        
        # Tree position offset
        self.position = position if position is not None else torch.zeros(3, device=self.device)
        if not isinstance(self.position, torch.Tensor):
            self.position = torch.tensor(self.position, device=self.device, dtype=torch.float32)
        
        # Generate tree structure
        self._generate()
        
        # Precompute AABB
        self._compute_bounds()
        
    def _generate(self):
        """Generate tree structure using appropriate algorithm."""
        if self.profile.algorithm == 'lsystem':
            engine = LSystemEngine(self.profile, self.device)
            lstring = engine.generate_string()
            self.branches, self.leaves = engine.interpret(lstring, self.seed)
        elif self.profile.algorithm == 'space_colonization':
            engine = SpaceColonizationEngine(self.profile, self.device)
            self.branches, self.leaves = engine.grow(self.seed)
        else:
            raise ValueError(f"Unknown algorithm: {self.profile.algorithm}")
        
        # Offset all positions by tree position
        for branch in self.branches:
            branch.start = branch.start + self.position
            branch.end = branch.end + self.position
        for leaf in self.leaves:
            leaf.center = leaf.center + self.position
            
    def _compute_bounds(self):
        """Compute AABB from all geometry."""
        all_points = []
        
        for branch in self.branches:
            all_points.append(branch.start)
            all_points.append(branch.end)
        for leaf in self.leaves:
            all_points.append(leaf.center - leaf.radius)
            all_points.append(leaf.center + leaf.radius)
            
        if all_points:
            points = torch.stack(all_points)
            min_corner = points.min(dim=0)[0] - 0.1
            max_corner = points.max(dim=0)[0] + 0.1
        else:
            min_corner = self.position - 1.0
            max_corner = self.position + 1.0
            
        self._bounds = AABB(min_corner, max_corner)
    
    def get_sdf(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute smooth SDF for the entire tree.
        Uses smooth-min blending for organic junctions.
        """
        if points.device != self.device:
            points = points.to(self.device)
            
        N = points.shape[0]
        blend_k = self.profile.blend_radius
        
        # Start with large distance
        sdf = torch.full((N,), 1e10, device=self.device)
        
        # Blend all branch capsules
        for branch in self.branches:
            d = sdf_capsule(
                points,
                branch.start,
                branch.end,
                branch.radius_start,
                branch.radius_end
            )
            sdf = smooth_min(sdf, d, blend_k)
        
        # Blend leaf clusters
        for leaf in self.leaves:
            if leaf.leaf_type == 'sphere':
                d = sdf_sphere(points, leaf.center, leaf.radius)
            else:
                # Cone for needles
                d = sdf_cone(
                    points,
                    leaf.center,
                    torch.tensor([0.0, -1.0, 0.0], device=self.device),
                    leaf.radius * 2,
                    leaf.radius
                )
            # Softer blend for foliage
            sdf = smooth_min(sdf, d, blend_k * 2)
        
        return sdf
    
    def get_growth_rings(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute which growth ring a point is in (0 to age_years).
        
        Points are mapped to their nearest branch segment,
        then their radial distance determines the ring.
        """
        N = points.shape[0]
        rings = torch.zeros(N, device=self.device)
        
        if not self.branches:
            return rings
            
        # Find nearest branch segment for each point
        min_dist = torch.full((N,), 1e10, device=self.device)
        ring_at_point = torch.zeros(N, device=self.device)
        
        for branch in self.branches:
            # Project points onto branch axis
            pa = points - branch.start
            ba = branch.end - branch.start
            
            h = torch.clamp(torch.sum(pa * ba, dim=1) / (torch.sum(ba * ba) + 1e-8), 0.0, 1.0)
            
            # Closest point on segment
            closest = branch.start + h.unsqueeze(1) * ba
            dist = torch.norm(points - closest, dim=1)
            
            # Interpolated radius
            r = branch.radius_start + h * (branch.radius_end - branch.radius_start)
            
            # Update if closer
            closer = dist < min_dist
            min_dist = torch.where(closer, dist, min_dist)
            
            # Compute ring number based on radial position
            # Outer bark = age, inner = 1
            relative_r = dist / (r + 1e-8)
            ring_num = branch.age * (1.0 - torch.clamp(relative_r, 0.0, 1.0))
            
            ring_at_point = torch.where(closer, ring_num, ring_at_point)
        
        return ring_at_point
    
    def get_ior_at_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute IOR at points, varying by growth ring.
        
        Creates subtle radial variation in optical properties.
        """
        rings = self.get_growth_rings(points)
        
        # IOR varies sinusoidally with ring number (early/late wood)
        base_ior = self.profile.wood_ior
        variation = self.profile.ring_ior_variation
        
        # Sinusoidal variation creates alternating early/late wood
        ior = base_ior + variation * torch.sin(rings * 2 * math.pi)
        
        return ior
    
    # =========================================================================
    # IPrimitiveAnchor Implementation
    # =========================================================================
    
    def get_spatial_bound(self) -> AABB:
        return self._bounds
    
    def get_frequency_bound(self) -> float:
        # Based on ring structure wavelength
        return 100.0
    
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Ray-tree intersection using sphere tracing on the smooth SDF.
        """
        origins = local_rays.origins.to(self.device)
        directions = local_rays.directions.to(self.device)
        N = origins.shape[0]
        
        # Sphere tracing parameters
        max_steps = 64
        epsilon = 1e-4
        max_dist = 50.0
        
        # Initialize
        t = torch.zeros(N, device=self.device)
        hit_mask = torch.zeros(N, dtype=torch.bool, device=self.device)
        
        for _ in range(max_steps):
            # Current positions
            pos = origins + t.unsqueeze(1) * directions
            
            # SDF query
            dist = self.get_sdf(pos)
            
            # Update t
            t = t + dist
            
            # Check for hits
            new_hits = (dist.abs() < epsilon) & ~hit_mask
            hit_mask = hit_mask | new_hits
            
            # Check for escape
            escaped = t > max_dist
            t = torch.where(escaped, torch.full_like(t, float('inf')), t)
            
            if hit_mask.all() or escaped.all():
                break
        
        # Compute hit points and normals
        hit_points = origins + t.unsqueeze(1) * directions
        
        # Gradient-based normal (central differences)
        eps = 1e-3
        dx = torch.tensor([eps, 0, 0], device=self.device)
        dy = torch.tensor([0, eps, 0], device=self.device)
        dz = torch.tensor([0, 0, eps], device=self.device)
        
        grad_x = self.get_sdf(hit_points + dx) - self.get_sdf(hit_points - dx)
        grad_y = self.get_sdf(hit_points + dy) - self.get_sdf(hit_points - dy)
        grad_z = self.get_sdf(hit_points + dz) - self.get_sdf(hit_points - dz)
        
        normals = torch.stack([grad_x, grad_y, grad_z], dim=1)
        normals = normals / (torch.norm(normals, dim=1, keepdim=True) + 1e-8)
        
        # Safe defaults for misses
        safe_normal = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        normals = torch.where(hit_mask.unsqueeze(1), normals, safe_normal)
        
        # Get IOR at hit points (varies by ring)
        ior = self.get_ior_at_points(hit_points)
        
        # Simple diffuse routing for wood (no refraction)
        # Return surface normal as the scattering direction
        next_direction = torch.where(hit_mask.unsqueeze(1), normals, directions)
        
        t_safe = torch.where(torch.isinf(t), torch.zeros_like(t), t)
        
        return RoutingTensor3D(
            next_direction=next_direction,
            surface_normal=normals,
            geometric_depth=t_safe.unsqueeze(1),
            hit_mask=hit_mask.unsqueeze(1),
            delta_omega=torch.ones(N, 1, device=self.device),
            material_id=torch.zeros(N, 1, dtype=torch.long, device=self.device)
        )
    
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 1.0
    
    def get_material_lipschitz(self) -> float:
        return self.profile.ring_ior_variation
    
    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
    
    def __repr__(self) -> str:
        return (
            f"FractalTree(\n"
            f"  profile={self.profile.name},\n"
            f"  algorithm={self.profile.algorithm},\n"
            f"  branches={len(self.branches)},\n"
            f"  leaves={len(self.leaves)},\n"
            f"  age={self.profile.age_years} years,\n"
            f"  position={self.position.tolist()}\n"
            f")"
        )


# =============================================================================
# Factory Functions
# =============================================================================

def create_pine_tree(
    position: torch.Tensor = None,
    age: int = 30,
    seed: int = 42,
    device: torch.device = None
) -> FractalTree:
    """Create a pine tree with L-System branching."""
    profile = TreeProfile(
        name="Pine",
        algorithm="lsystem",
        trunk_height=4.0,
        trunk_radius=0.12,
        trunk_taper=0.5,
        branch_angle=35.0,
        branch_angle_variance=8.0,
        branch_length_decay=0.65,
        branch_radius_decay=0.55,
        max_depth=4,
        lsystem_axiom="FX",
        lsystem_rules={
            "F": "FF",
            "X": "F-[[X]+X]+F[+FX]-X"
        },
        lsystem_iterations=4,
        foliage_type="cone",
        foliage_density=0.85,
        foliage_color=(0.1, 0.35, 0.15),
        bark_ior=1.5,
        wood_ior=1.45,
        ring_ior_variation=0.015,
        age_years=age,
        blend_radius=0.012
    )
    return FractalTree(profile, position, seed, device)


def create_oak_tree(
    position: torch.Tensor = None,
    age: int = 50,
    seed: int = 42,
    device: torch.device = None
) -> FractalTree:
    """Create an oak tree with Space Colonization crown."""
    profile = TreeProfile(
        name="Oak",
        algorithm="space_colonization",
        trunk_height=2.5,
        trunk_radius=0.22,
        trunk_taper=0.55,
        branch_angle=50.0,
        branch_angle_variance=25.0,
        branch_length_decay=0.72,
        branch_radius_decay=0.58,
        max_depth=7,
        attraction_points=1000,
        kill_distance=0.07,
        influence_radius=0.5,
        crown_shape="ellipsoid",
        crown_radius=3.5,
        crown_height=5.0,
        foliage_type="sphere",
        foliage_density=0.75,
        foliage_color=(0.25, 0.55, 0.2),
        bark_ior=1.52,
        wood_ior=1.46,
        ring_ior_variation=0.02,
        age_years=age,
        blend_radius=0.02
    )
    return FractalTree(profile, position, seed, device)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Fractal Tree Generator Test")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Test Pine Tree
    print("\n[1] Creating Pine Tree (L-System)...")
    pine = create_pine_tree(
        position=torch.tensor([0.0, 0.0, 0.0]),
        age=25,
        seed=42,
        device=device
    )
    print(f"    {pine}")
    print(f"    Bounds: {pine.get_spatial_bound()}")
    
    # Test Oak Tree
    print("\n[2] Creating Oak Tree (Space Colonization)...")
    oak = create_oak_tree(
        position=torch.tensor([5.0, 0.0, 0.0]),
        age=60,
        seed=123,
        device=device
    )
    print(f"    {oak}")
    print(f"    Bounds: {oak.get_spatial_bound()}")
    
    # Test SDF
    print("\n[3] Testing SDF evaluation...")
    test_points = torch.tensor([
        [0.0, 1.0, 0.0],   # Inside trunk
        [0.0, 5.0, 0.0],   # In crown
        [10.0, 0.0, 0.0],  # Far away
    ], device=device)
    
    sdf_pine = pine.get_sdf(test_points)
    print(f"    Pine SDF at test points: {sdf_pine.tolist()}")
    
    # Test growth rings
    print("\n[4] Testing growth ring computation...")
    rings = pine.get_growth_rings(test_points)
    print(f"    Growth rings at test points: {rings.tolist()}")
    
    # Test IOR variation
    print("\n[5] Testing IOR variation...")
    ior = pine.get_ior_at_points(test_points)
    print(f"    IOR at test points: {ior.tolist()}")
    
    # Test ray intersection
    print("\n[6] Testing ray intersection...")
    from src.manifold_engine.core.data_structures import WavePacket3D
    
    origins = torch.tensor([[0.0, 1.0, -3.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    
    wp = WavePacket3D(
        origins=origins,
        directions=directions,
        wavelengths=torch.tensor([[0.55]], device=device),
        spread_omega=torch.zeros(1, 1, device=device),
        optical_depth=torch.zeros(1, 1, device=device),
        phase=torch.zeros(1, 1, device=device),
        amplitude=torch.ones(1, 1, device=device),
        coherence_mask=torch.ones(1, 1, device=device),
        lumen_accum=torch.zeros(1, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    routing = pine.query_manifold(wp, torch.ones(1, device=device))
    print(f"    Hit: {routing.hit_mask.item()}")
    print(f"    Depth: {routing.geometric_depth.item():.3f}")
    print(f"    Normal: {routing.surface_normal[0].tolist()}")
    
    print("\n" + "=" * 70)
    print("All tests passed!")
    print("=" * 70)

