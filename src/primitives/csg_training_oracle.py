"""
CSG Training Oracle
====================

Thin wrapper that exposes a CSG-rooted primitive as a world-space
wave oracle for training only. Scenes should never instantiate this
directly; they only ever see trained holograms.

Design rules enforced here:
  - Only the CSG node holds a world-space pose (rigid transform).
  - Primitives live in CSG-local coordinates and expose geometry only.
  - Light / waves talk to the CSG oracle via query_manifold; the oracle
    handles world↔local transforms and delegates geometry to the child.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import WavePacket3D, RoutingTensor3D


@dataclass
class RigidPose:
    """Simple rigid pose: rotation + translation.

    We keep this intentionally minimal: no scale, no shear.
    """

    R: torch.Tensor  # [3, 3]
    t: torch.Tensor  # [3]

    @classmethod
    def identity(cls, device: Optional[torch.device] = None) -> "RigidPose":
        device = device or torch.device("cpu")
        R = torch.eye(3, device=device)
        t = torch.zeros(3, device=device)
        return cls(R=R, t=t)

    def world_to_local(self, x: torch.Tensor) -> torch.Tensor:
        """Transform points from world to local (CSG) space."""

        return (x - self.t) @ self.R.T

    def local_to_world(self, x: torch.Tensor) -> torch.Tensor:
        """Transform points from local (CSG) to world space."""

        return x @ self.R + self.t

    def dir_world_to_local(self, d: torch.Tensor) -> torch.Tensor:
        """Transform directions from world to local space."""

        return d @ self.R.T

    def dir_local_to_world(self, d: torch.Tensor) -> torch.Tensor:
        """Transform directions from local to world space."""

        return d @ self.R


class CSGTrainingOracle:
    """World-space wrapper around a CSG-rooted primitive for training.

    The child primitive is assumed to live in CSG-local coordinates and
    implement IPrimitiveAnchor (including query_manifold on local rays).
    """

    def __init__(
        self,
        root: IPrimitiveAnchor,
        pose: Optional[RigidPose] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.root = root
        self.device = device or torch.device("cpu")
        self.pose = pose or RigidPose.identity(self.device)

    def query_manifold(self, wp_world: WavePacket3D, lod_budget: torch.Tensor) -> RoutingTensor3D:
        """Query the CSG oracle in world space.

        Steps:
          1. Transform world-space rays to CSG-local.
          2. Delegate to the root primitive in local space.
          3. Transform returned directions back to world space.
        """

        # 1) World → local
        local_origins = self.pose.world_to_local(wp_world.origins)
        local_dirs = self.pose.dir_world_to_local(wp_world.directions)
        
        local_pol = None
        if wp_world.polarization is not None:
            local_pol = self.pose.dir_world_to_local(wp_world.polarization)

        wp_local = WavePacket3D(
            origins=local_origins,
            directions=local_dirs,
            spread_omega=wp_world.spread_omega,
            wavelengths=wp_world.wavelengths,
            optical_depth=wp_world.optical_depth,
            phase=wp_world.phase,
            amplitude=wp_world.amplitude,
            coherence_mask=wp_world.coherence_mask,
            lumen_accum=wp_world.lumen_accum,
            lumen_threshold=wp_world.lumen_threshold,
            polarization=local_pol,
            device=wp_world.device,
        )

        # 2) Delegate to local CSG / primitive
        routing_local = self.root.query_manifold(wp_local, lod_budget)

        # 3) Local → world (for directions and normals)
        next_dir_world = self.pose.dir_local_to_world(routing_local.next_direction)
        normal_world = self.pose.dir_local_to_world(routing_local.surface_normal)
        
        # Transform next_position if present
        next_pos_world = None
        if routing_local.next_position is not None:
            next_pos_world = self.pose.local_to_world(routing_local.next_position)

        return RoutingTensor3D(
            next_direction=next_dir_world,
            surface_normal=normal_world,
            geometric_depth=routing_local.geometric_depth,
            hit_mask=routing_local.hit_mask,
            delta_omega=routing_local.delta_omega,
            material_id=routing_local.material_id,
            angular_divergence=routing_local.angular_divergence,
            phase_shift=routing_local.phase_shift,
            optical_path_length=routing_local.optical_path_length,
            fresnel_coeff=routing_local.fresnel_coeff,
            next_polarization=routing_local.next_polarization,
            next_position=next_pos_world
        )
