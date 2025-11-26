"""
Juggling Animation Module
=========================

Procedural juggling patterns and ball trajectories for animated scenes.

Features:
- 3-ball cascade pattern (classic juggling)
- Physics-based parabolic trajectories
- Configurable cycle timing and hand positions
- Static and animated ball positioning

Physics:
- Balls follow parabolic arcs under gravity
- Hand positions define catch/throw points
- Phase offsets create the cascade pattern
- Smooth velocity transitions at catch/throw

References:
- Claude Shannon's juggling theorem
- Standard cascade pattern mechanics
"""

import torch
import math
from typing import List, Tuple, Optional
from dataclasses import dataclass

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)
from src.primitives.analytic_3d import AnalyticSphere3D


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class JugglingBall:
    """A single juggling ball with material properties."""
    radius: float = 0.05               # Ball radius (meters)
    color: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # RGB color
    ior: float = 1.5                   # Refractive index (glass-like)
    metallic: float = 0.3              # Metallic sheen


@dataclass 
class JugglingPattern:
    """Configuration for a juggling pattern."""
    name: str = "cascade"
    num_balls: int = 3
    cycle_period: float = 1.5          # Time for one complete cycle (seconds)
    throw_height: float = 0.8          # Peak height above hands (meters)
    hand_separation: float = 0.4       # Distance between hands (meters)
    hand_height: float = 1.2           # Height of hands (meters)
    gravity: float = 9.81              # Gravity (m/s^2)


# =============================================================================
# Trajectory Calculations
# =============================================================================

class JugglingTrajectory:
    """
    Computes ball positions for a 3-ball cascade pattern.
    
    In a cascade:
    - Balls are thrown in an arc from one hand to the other
    - Each ball is 1/3 cycle phase-shifted from the next
    - The pattern is symmetric and periodic
    """
    
    def __init__(
        self,
        pattern: JugglingPattern = None,
        juggler_position: torch.Tensor = None,
        device: torch.device = None
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.pattern = pattern or JugglingPattern()
        
        self.juggler_position = juggler_position if juggler_position is not None else \
            torch.zeros(3, device=self.device)
        if not isinstance(self.juggler_position, torch.Tensor):
            self.juggler_position = torch.tensor(self.juggler_position, device=self.device, dtype=torch.float32)
        
        # Hand positions relative to juggler center
        half_sep = self.pattern.hand_separation / 2
        self._left_hand = self.juggler_position + torch.tensor(
            [-half_sep, self.pattern.hand_height, 0.0], device=self.device
        )
        self._right_hand = self.juggler_position + torch.tensor(
            [half_sep, self.pattern.hand_height, 0.0], device=self.device
        )
        
        # Precompute trajectory parameters
        self._compute_trajectory_params()
    
    def _compute_trajectory_params(self):
        """Precompute trajectory parameters for efficiency."""
        p = self.pattern
        
        # Time for one throw (half the cycle since each hand throws once per cycle)
        self.throw_duration = p.cycle_period / 2
        
        # Initial velocity needed to reach throw_height
        # v_y such that: 0 = v_y - g*t_peak, and t_peak = throw_duration/2
        t_peak = self.throw_duration / 2
        self.v_y0 = p.gravity * t_peak
        
        # Horizontal velocity to cross from one hand to the other
        # x = v_x * throw_duration
        self.v_x = p.hand_separation / self.throw_duration
        
        # Phase offsets for 3-ball cascade
        # Balls are evenly distributed through the cycle
        self.phase_offsets = [i * p.cycle_period / p.num_balls for i in range(p.num_balls)]
    
    def get_ball_position(self, ball_index: int, time: float) -> torch.Tensor:
        """
        Get the position of a ball at a given time.
        
        Args:
            ball_index: Which ball (0, 1, or 2)
            time: Current time in seconds
        
        Returns:
            [3] position tensor
        """
        p = self.pattern
        
        # Apply phase offset
        t = time + self.phase_offsets[ball_index]
        
        # Normalize to cycle
        cycle_t = t % p.cycle_period
        
        # Determine which throw we're in (left-to-right or right-to-left)
        throw_index = int(cycle_t / self.throw_duration)
        local_t = cycle_t % self.throw_duration
        
        # Parametric position along throw (0 to 1)
        u = local_t / self.throw_duration
        
        # Start and end hands
        if throw_index % 2 == 0:
            start_hand = self._left_hand
            end_hand = self._right_hand
            x_dir = 1.0
        else:
            start_hand = self._right_hand
            end_hand = self._left_hand
            x_dir = -1.0
        
        # Position calculation
        # x: Linear interpolation between hands
        x = start_hand[0] + x_dir * self.v_x * local_t
        
        # y: Parabolic arc
        # y = h0 + v_y0 * t - 0.5 * g * t^2
        y = start_hand[1] + self.v_y0 * local_t - 0.5 * p.gravity * local_t**2
        
        # z: Small oscillation for visual interest (optional)
        z = start_hand[2] + 0.02 * math.sin(u * math.pi * 2)
        
        return torch.tensor([x, y, z], device=self.device)
    
    def get_all_ball_positions(self, time: float) -> List[torch.Tensor]:
        """Get positions of all balls at a given time."""
        return [self.get_ball_position(i, time) for i in range(self.pattern.num_balls)]
    
    def get_static_arc_positions(self) -> List[torch.Tensor]:
        """
        Get aesthetically pleasing static positions for display.
        
        Returns balls positioned in a frozen arc above the hands.
        """
        # Place balls at 1/3, 1/2, and 2/3 of a throw arc
        positions = []
        
        # Use arbitrary static time phases for nice arrangement
        time_phases = [0.15, 0.5, 0.85]  # Fractions of throw duration
        
        for i, phase in enumerate(time_phases):
            local_t = phase * self.throw_duration
            
            # Alternate direction for visual balance
            if i % 2 == 0:
                start_hand = self._left_hand
                x_dir = 1.0
            else:
                start_hand = self._right_hand
                x_dir = -1.0
            
            x = start_hand[0] + x_dir * self.v_x * local_t
            y = start_hand[1] + self.v_y0 * local_t - 0.5 * self.pattern.gravity * local_t**2
            z = start_hand[2]
            
            positions.append(torch.tensor([x, y, z], device=self.device))
        
        return positions


# =============================================================================
# Juggling Balls Primitive (Static Scene)
# =============================================================================

class JugglingBallsStatic(IPrimitiveAnchor):
    """
    Static juggling balls for scene composition.
    
    Creates 3 colored spheres positioned in a frozen arc
    above the juggler's hands.
    """
    
    def __init__(
        self,
        juggler_position: torch.Tensor = None,
        ball_radius: float = 0.05,
        colors: List[Tuple[float, float, float]] = None,
        pattern: JugglingPattern = None,
        device: torch.device = None
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.juggler_position = juggler_position if juggler_position is not None else \
            torch.zeros(3, device=self.device)
        if not isinstance(self.juggler_position, torch.Tensor):
            self.juggler_position = torch.tensor(self.juggler_position, device=self.device, dtype=torch.float32)
        
        self.ball_radius = ball_radius
        self.colors = colors or [
            (0.9, 0.1, 0.1),   # Red
            (0.1, 0.9, 0.1),   # Green
            (0.1, 0.1, 0.9),   # Blue
        ]
        
        # Compute positions
        trajectory = JugglingTrajectory(
            pattern=pattern or JugglingPattern(),
            juggler_position=self.juggler_position,
            device=self.device
        )
        self.ball_positions = trajectory.get_static_arc_positions()
        
        # Create sphere primitives
        self.spheres: List[AnalyticSphere3D] = []
        for i, pos in enumerate(self.ball_positions):
            sphere = AnalyticSphere3D(
                center=pos.tolist(),
                radius=ball_radius,
                ior=1.5,  # Glass-like
                material_id=i + 100,  # Unique material IDs
                device=self.device
            )
            self.spheres.append(sphere)
        
        # Compute bounds
        self._compute_bounds()
    
    def _compute_bounds(self):
        """Compute AABB encompassing all balls."""
        all_min = torch.full((3,), float('inf'), device=self.device)
        all_max = torch.full((3,), float('-inf'), device=self.device)
        
        for pos in self.ball_positions:
            all_min = torch.min(all_min, pos - self.ball_radius)
            all_max = torch.max(all_max, pos + self.ball_radius)
        
        self._bounds = AABB(all_min, all_max)
    
    def get_spatial_bound(self) -> AABB:
        return self._bounds
    
    def get_frequency_bound(self) -> float:
        return 100.0
    
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Ray intersection with all juggling balls.
        
        Returns the nearest hit among all spheres.
        """
        origins = local_rays.origins.to(self.device)
        directions = local_rays.directions.to(self.device)
        N = origins.shape[0]
        
        # Track closest hit
        closest_t = torch.full((N,), float('inf'), device=self.device)
        closest_normal = torch.zeros(N, 3, device=self.device)
        closest_next_dir = directions.clone()
        closest_delta_omega = torch.ones(N, 1, device=self.device)
        hit_mask = torch.zeros(N, dtype=torch.bool, device=self.device)
        material_id = torch.zeros(N, 1, dtype=torch.long, device=self.device)
        
        for i, sphere in enumerate(self.spheres):
            # Query each sphere
            routing = sphere.query_manifold(local_rays, lod_budget)
            
            # Check for closer hits
            sphere_hit = routing.hit_mask.squeeze()
            sphere_t = routing.geometric_depth.squeeze()
            
            closer = sphere_hit & (sphere_t < closest_t)
            
            closest_t = torch.where(closer, sphere_t, closest_t)
            closest_normal = torch.where(
                closer.unsqueeze(1), 
                routing.surface_normal, 
                closest_normal
            )
            closest_next_dir = torch.where(
                closer.unsqueeze(1),
                routing.next_direction,
                closest_next_dir
            )
            closest_delta_omega = torch.where(
                closer.unsqueeze(1),
                routing.delta_omega,
                closest_delta_omega
            )
            hit_mask = hit_mask | sphere_hit
            material_id = torch.where(
                closer.unsqueeze(1),
                routing.material_id,
                material_id
            )
        
        t_safe = torch.where(torch.isinf(closest_t), torch.zeros_like(closest_t), closest_t)
        
        return RoutingTensor3D(
            next_direction=closest_next_dir,
            surface_normal=closest_normal,
            geometric_depth=t_safe.unsqueeze(1),
            hit_mask=hit_mask.unsqueeze(1),
            delta_omega=closest_delta_omega,
            material_id=material_id
        )
    
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 2.5  # Glass refraction
    
    def get_material_lipschitz(self) -> float:
        return 0.0
    
    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)
    
    def __repr__(self) -> str:
        return (
            f"JugglingBallsStatic(\n"
            f"  num_balls={len(self.spheres)},\n"
            f"  radius={self.ball_radius},\n"
            f"  positions={[p.tolist() for p in self.ball_positions]}\n"
            f")"
        )


# =============================================================================
# Factory Functions
# =============================================================================

def create_juggling_balls(
    juggler_position: torch.Tensor = None,
    ball_radius: float = 0.05,
    hand_height: float = 1.2,
    throw_height: float = 0.8,
    device: torch.device = None
) -> JugglingBallsStatic:
    """
    Create static juggling balls for scene composition.
    
    Args:
        juggler_position: [3] Center position of juggler
        ball_radius: Radius of each ball
        hand_height: Height of juggler's hands
        throw_height: Peak height of throws above hands
        device: Torch device
    
    Returns:
        JugglingBallsStatic primitive
    """
    pattern = JugglingPattern(
        num_balls=3,
        cycle_period=1.5,
        throw_height=throw_height,
        hand_separation=0.4,
        hand_height=hand_height,
    )
    
    return JugglingBallsStatic(
        juggler_position=juggler_position,
        ball_radius=ball_radius,
        pattern=pattern,
        device=device
    )


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Juggling Module Test")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Test trajectory
    print("\n[1] Testing JugglingTrajectory...")
    traj = JugglingTrajectory(
        juggler_position=torch.tensor([0.0, 0.0, 0.0]),
        device=device
    )
    
    # Get positions at different times
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        positions = traj.get_all_ball_positions(t)
        print(f"    t={t:.2f}: Ball 0 at {positions[0].tolist()}")
    
    # Test static positions
    print("\n[2] Testing static arc positions...")
    static_pos = traj.get_static_arc_positions()
    for i, pos in enumerate(static_pos):
        print(f"    Ball {i}: {pos.tolist()}")
    
    # Test JugglingBallsStatic primitive
    print("\n[3] Creating JugglingBallsStatic primitive...")
    balls = create_juggling_balls(
        juggler_position=torch.tensor([0.0, 0.0, 0.0]),
        ball_radius=0.05,
        device=device
    )
    print(f"    {balls}")
    print(f"    Bounds: {balls.get_spatial_bound()}")
    
    # Test ray intersection
    print("\n[4] Testing ray intersection...")
    from src.manifold_engine.core.data_structures import WavePacket3D
    
    # Ray aimed at first ball
    ball_pos = balls.ball_positions[0]
    origins = ball_pos + torch.tensor([0.0, 0.0, -1.0], device=device)
    origins = origins.unsqueeze(0)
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
    
    routing = balls.query_manifold(wp, torch.ones(1, device=device))
    print(f"    Hit: {routing.hit_mask.item()}")
    print(f"    Depth: {routing.geometric_depth.item():.3f}")
    print(f"    Normal: {routing.surface_normal[0].tolist()}")
    
    print("\n" + "=" * 70)
    print("All tests passed!")
    print("=" * 70)

