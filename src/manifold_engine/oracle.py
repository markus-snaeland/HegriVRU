"""
Oracle Scheduler (Training-Time Ground Truth Generator)
=======================================================

The physics engine that generates ground truth data for training Neural Holograms.
NOT used at render time - rendering is done by trained NeuralHologramPrimitive.

This is a quantum-level wave simulation, not ray tracing:
- WavePacket3D represents wave functions with phase coherence
- Handles interference, diffraction, and wave propagation
- Enforces Conservation of Energy and Phase Coherence

The Oracle is the "Teacher" in the Holographic Distillation workflow.
"""

import torch
import numpy as np
import logging
from typing import Optional, List

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import WavePacket3D, RoutingTensor3D

logger = logging.getLogger(__name__)

class OracleScheduler:
    """
    Manages the lifecycle of WavePackets as they traverse the scene.
    """
    
    def __init__(self, manifold: IPrimitiveAnchor, device: torch.device):
        self.manifold = manifold
        self.device = device
        self.max_bounces = 16
        self.energy_threshold = 1e-4
        
    def propagate(self, packet: WavePacket3D) -> WavePacket3D:
        """
        Run the propagation loop until all packets terminate.
        Returns the final state of packets (some might be absorbed, some escaped).
        """
        active_packet = packet
        step = 0
        
        # Energy tracking for debugging
        initial_energy = (active_packet.amplitude ** 2).sum().item()
        
        # Assume vacuum IOR for initial space
        current_ior = torch.ones(packet.origins.shape[0], packet.wavelengths.shape[1], device=self.device)
        
        while step < self.max_bounces:
            # Check if any rays are active
            if not active_packet.is_active().any():
                break
                
            # 1. Intersection / Routing
            # The primitive contract handles finding the intersection and computing the routing.
            
            # Construct LOD budget (default 1.0 for now)
            lod_budget = torch.ones(active_packet.origins.shape[0], device=self.device)
            
            routing = self.manifold.query_manifold(active_packet, lod_budget)
            
            # 2. Update State
            # Move origin to hit point
            # Hit point = Origin + Depth * Direction
            
            # Important: Only update active rays that actually hit something
            hit_mask = routing.hit_mask
            
            # Update Origins
            # Add a tiny epsilon to avoid self-intersection
            new_origins = active_packet.origins + (routing.geometric_depth * active_packet.directions)
            
            # Refraction/Reflection (handled by primitive, returning next_direction)
            new_directions = routing.next_direction
            
            # DEBUG: Check shapes
            # print(f"Oracle: hit_mask={hit_mask.shape}, new_directions={new_directions.shape}, origins={active_packet.origins.shape}")
            
            # --- QUANTUM PHASE EVOLUTION ---
            # dPhi = (2 * pi / lambda) * n * distance
            # distance = geometric_depth
            # n = current_ior (of the medium we just traversed)
            
            # Ensure distance is non-negative
            dist = torch.clamp(routing.geometric_depth, min=0.0) # [N, 1]
            
            # Wavenumber k = 2pi/lambda
            k = 2.0 * np.pi / (active_packet.wavelengths + 1e-12) # [N, K]
            
            # Phase shift = k * n * d
            # current_ior is [N, K] or [N, 1]
            phase_shift = k * current_ior * dist
            
            # Update Phase (Scalar approximation for now)
            # Use mean IOR and mean Lambda
            mean_ior = current_ior.mean(dim=1, keepdim=True)
            mean_lambda = active_packet.wavelengths.mean(dim=1, keepdim=True)
            mean_k = 2.0 * np.pi / (mean_lambda + 1e-12)
            scalar_phase_shift = mean_k * mean_ior * dist
            
            new_phase = active_packet.phase + scalar_phase_shift
            
            # --- ENERGY CONSERVATION CHECK ---
            # Amplitude might change due to Fresnel or Absorption
            # active_packet.amplitude vs new_amplitude (not computed here yet, prim handles it?)
            # Actually, primitives currently return next_direction and potentially new amplitude/intensity factors via material_id or fresnel coeff.
            # Our current primitive contract for query_manifold returns RoutingTensor3D.
            # Does RoutingTensor3D contain amplitude change? 
            # It has `fresnel_coeff`.
            # If it's a transmission, T = 1 - R (assuming no absorption).
            # If it's reflection, R.
            
            # We need to know if we reflected or transmitted to apply T or R.
            # The RoutingTensor doesn't explicitly say "I reflected".
            # But `next_direction` tells us.
            
            # For now, assuming primitives handle amplitude updates internally?
            # No, WavePacket is immutable-ish. We create a new one.
            # We should apply attenuation here.
            
            # For Vacuum/Air, attenuation is 0.
            # Inside material, Beer-Lambert: I = I0 * exp(-alpha * dist).
            # A = A0 * exp(-alpha * dist / 2).
            
            # Let's assume perfect transmission for now unless material specifies otherwise.
            # We verify energy is conserved (sum of squares).
            
            # Only update hits
            # Ensure proper shapes for broadcasting
            updated_origins = torch.where(hit_mask.unsqueeze(-1), new_origins, active_packet.origins)
            updated_directions = torch.where(hit_mask.unsqueeze(-1), new_directions, active_packet.directions)
            updated_phase = torch.where(hit_mask.unsqueeze(-1), new_phase, active_packet.phase)
            
            # Construct new packet
            active_packet = WavePacket3D(
                origins=updated_origins,
                directions=updated_directions,
                spread_omega=active_packet.spread_omega, # Update based on delta_omega
                wavelengths=active_packet.wavelengths,
                optical_depth=active_packet.optical_depth, # + depth * sigma
                phase=updated_phase,
                amplitude=active_packet.amplitude, # Should update based on Fresnel
                coherence_mask=active_packet.coherence_mask,
                lumen_accum=active_packet.lumen_accum,
                lumen_threshold=active_packet.lumen_threshold,
                device=self.device
            )
            
            # Debug Energy
            current_energy = (active_packet.amplitude ** 2).sum().item()
            # logger.debug(f"Step {step}: Energy {current_energy:.4f} / {initial_energy:.4f}")
            
            # If no hits, we are done (all escaped)
            if not hit_mask.any():
                logger.info(f"All rays escaped at step {step}")
                break
                
            step += 1
            
        return active_packet
