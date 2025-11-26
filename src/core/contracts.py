"""
Core Contracts for Physics-First Architecture

Defines the interfaces that enforce the 6 Covenant invariants and provide
the oracle abstraction layer for training-time physics solvers.

References:
- PHYSICS_FIRST_ARCHITECTURE.md: Component architecture
- PHYSICS_ORACLE.md: Oracle interface specification
- THEORY.md: Theoretical foundations
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional
import torch
import sys
from pathlib import Path

# Add project root to path for imports
# sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent)) # Add src to path

from manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB,
    PhaseTopology
)

# ==============================================================================
# PRIMITIVE CONTRACT (6 COVENANT INVARIANTS)
# ==============================================================================

class IPrimitiveAnchor(ABC):
    """
    The 6 Covenant Invariants
    
    Every geometric primitive MUST implement this contract to ensure
    neural approximations remain physics-compliant.
    
    The Covenant enforces:
    - I₁: Conservative spatial bounds (AABB containment)
    - I₂: Bounded spatial frequency (Nyquist sampling)
    - I₃: Deterministic optical routing (reproducibility)
    - I₄: Conservative divergence bounds (anti-aliasing anchor)
    - I₅: Material Lipschitz continuity (smooth refractive index)
    - I₆: Bounded divergence almost everywhere (no singularities)
    """
    
    @abstractmethod
    def get_spatial_bound(self) -> AABB:
        """
        Invariant I₁: Conservative Axis-Aligned Bounding Box (AABB)
        
        Returns:
            AABB defining the spatial extent.
        
        Constraint:
            P_bounds ⊇ {x | Φ(x) > 0}
        """
        pass
    
    @abstractmethod
    def get_frequency_bound(self) -> float:
        """
        Invariant I₂: Maximum Spatial Frequency
        
        Returns:
            f_max: Maximum ||∇Φ|| (Lipschitz constant for SDF)
        """
        pass
    
    @abstractmethod
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Invariant I₃: Deterministic Optical Routing
        
        Computes exact optical routing for wave packets intersecting
        this primitive.
        
        Args:
            local_rays: WavePacket3D in primitive's local space
            lod_budget: [N] "Ticket Price" renderer is willing to pay
        
        Returns:
            RoutingTensor3D with exact routing information.
        
        Constraint:
            Same input (x, ω, λ) → Same output (ω', δΩ, n, δφ, hit)
        """
        pass
    
    @abstractmethod
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        """
        Invariant I₄: Conservative Angular Divergence Bound
        
        Returns maximum δθ over spatial region for conservative anchor.
        """
        pass
    
    @abstractmethod
    def get_material_lipschitz(self) -> float:
        """
        Invariant I₅: Material Lipschitz Constant
        
        Returns:
            K_n: Maximum ||∇n(x)|| (refractive index gradient)
        """
        pass
    
    @abstractmethod
    def validate_bounded_divergence(self) -> bool:
        """
        Invariant I₆: Bounded Divergence Almost Everywhere
        
        Returns:
            is_bounded: True if δθ(x) < ∞ almost everywhere
        """
        pass
    
    @abstractmethod
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """
        Spatial Lipschitz constant δP = ||∂ℛ/∂x|| ≈ |∇n| + κL (Theorem 1.1).
        
        Args:
            x: [N, 3] - Positions
            omega: [N, 3] - Directions
        
        Returns:
            [N] - Spatial routing variation rate (for adaptive spatial sampling)
        """
        pass


# ==============================================================================
# SYMPLECTIC ORACLE INTERFACE (HAMILTONIAN FLOW SOLVER)
# ==============================================================================

class ISymplecticOracle(ABC):
    """
    Symplectic Oracle Interface
    
    Abstract layer for training-time Hamiltonian Flow solvers.
    Provides exact ground truth for:
    1. Optical Routing (Symplectic Flow)
    2. Manifold Discovery (Lagrangian Intersection)
    3. Phase Topology (Corridor Excavation)
    """
    
    @abstractmethod
    def query_flow(self, query: WavePacket3D) -> RoutingTensor3D:
        """
        Query oracle for exact Symplectic Flow (Hamiltonian evolution).
        
        Solves:
            H(x, p) = 1/2(|p|² - n²(x)) = 0
            dx/dt = p
            dp/dt = n∇n
            
        Args:
            query: WavePacket3D (Initial State)
        
        Returns:
            RoutingTensor3D (Final State on Boundary)
        """
        pass
    
    @abstractmethod
    def excavate_corridors(
        self, 
        emitters: WavePacket3D, 
        sensor_view: WavePacket3D
    ) -> PhaseTopology:
        """
        Perform Manifold Discovery via Gradient Descent on Action.
        
        "Digs out corridors" by finding Stationary Phase Paths connecting
        emitters and sensors.
        
        Args:
            emitters: WavePacket3D representing light sources (Pilot Wave)
            sensor_view: WavePacket3D representing sensor rays (Greedy Surfers)
            
        Returns:
            PhaseTopology: The excavated 3D flow network.
        """
        pass
        
    @abstractmethod
    def paint_hitzone(
        self, 
        sensor_rays: WavePacket3D, 
        contributor_set: set
    ) -> set:
        """
        Conservative Hitzone Painting.
        
        Expands the sensor rays into "Thick Cones" and paints any
        potential contributors (specular/refractive objects) into the set.
        
        Args:
            sensor_rays: The primary rays to expand.
            contributor_set: The current set of active primitives.
            
        Returns:
            Updated contributor_set including painted objects.
        """
        pass
    
    @abstractmethod
    def get_computational_cost(self) -> float:
        """
        Return average query time in seconds.
        """
        pass
    
    def query_routing(self, query: WavePacket3D) -> RoutingTensor3D:
        """
        Alias for query_flow (backward compatibility).
        
        Some code uses query_routing instead of query_flow.
        This provides a consistent interface.
        """
        return self.query_flow(query)


# Backward compatibility alias
IPhysicsOracle = ISymplecticOracle


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def validate_primitive_contract(primitive: IPrimitiveAnchor) -> dict:
    """
    Validate that a primitive correctly implements all 6 Covenant invariants.
    """
    results = {}
    
    # I₁: Spatial Bound
    try:
        aabb = primitive.get_spatial_bound()
        results['I1_spatial_bound'] = isinstance(aabb, AABB)
    except Exception as e:
        results['I1_spatial_bound'] = False
        results['I1_error'] = str(e)
    
    # I₂: Frequency Bound
    try:
        f_max = primitive.get_frequency_bound()
        results['I2_frequency_bound'] = f_max > 0
    except Exception as e:
        results['I2_frequency_bound'] = False
        results['I2_error'] = str(e)
    
    # I₃: Deterministic Routing
    try:
        # Create dummy WavePacket3D
        device = torch.device("cpu")
        test_wp = WavePacket3D(
            origins=torch.randn(10, 3),
            directions=torch.randn(10, 3),
            spread_omega=torch.ones(10, 1) * 0.01,
            wavelengths=torch.linspace(0.4, 0.7, 5).unsqueeze(0).expand(10, 5),
            optical_depth=torch.zeros(10, 1),
            phase=torch.zeros(10, 1),
            amplitude=torch.ones(10, 5),
            coherence_mask=torch.ones(10, 1),
            lumen_accum=torch.ones(10, 5),
            lumen_threshold=1.0/255.0,
            device=device
        )
        # Normalize directions
        test_wp.directions = test_wp.directions / torch.norm(test_wp.directions, dim=-1, keepdim=True)
        
        lod = torch.ones(10)
        
        out1 = primitive.query_manifold(test_wp, lod)
        out2 = primitive.query_manifold(test_wp, lod)
        
        results['I3_deterministic'] = torch.allclose(out1.next_direction, out2.next_direction, atol=1e-6) and \
                                      torch.allclose(out1.delta_omega, out2.delta_omega, atol=1e-6) and \
                                      torch.equal(out1.hit_mask, out2.hit_mask)
    except Exception as e:
        results['I3_deterministic'] = False
        results['I3_error'] = str(e)
    
    # I₄: Conservative Divergence
    try:
        aabb = primitive.get_spatial_bound()
        delta_max = primitive.get_conservative_divergence_bound(aabb)
        results['I4_conservative_bound'] = delta_max > 0 and delta_max < 1e6
    except Exception as e:
        results['I4_conservative_bound'] = False
        results['I4_error'] = str(e)
    
    # I₅: Material Lipschitz
    try:
        K_n = primitive.get_material_lipschitz()
        results['I5_material_lipschitz'] = K_n >= 0
    except Exception as e:
        results['I5_material_lipschitz'] = False
        results['I5_error'] = str(e)
    
    # I₆: Bounded Divergence
    try:
        results['I6_bounded_divergence'] = primitive.validate_bounded_divergence()
    except Exception as e:
        results['I6_bounded_divergence'] = False
        results['I6_error'] = str(e)
    
    return results


# ==============================================================================
# HOLOGRAM INTERFACE (RUNTIME ILLUMINATION)
# ==============================================================================

from manifold_engine.core.data_structures import IlluminationResult

class IHologram(ABC):
    """
    Runtime Interface for Neural Holograms.
    
    Supports both Emitters (Forward Illumination) and Reflectors/Transmitters (Transfer).
    """
    
    @abstractmethod
    def illuminate(self, target_points: torch.Tensor) -> IlluminationResult:
        """
        Emitter Query: "What light do you send to these points?"
        
        Used for gathering direct illumination from Light Holograms.
        
        Args:
            target_points: [N, 3] World space positions to illuminate.
            
        Returns:
            IlluminationResult containing intensity, color, and incident direction.
            For points not illuminated (e.g. occluded inside hologram logic), intensity is 0.
        """
        pass
    
    @abstractmethod
    def transfer(self, surface_points: torch.Tensor, incident_light: IlluminationResult, view_direction: torch.Tensor) -> torch.Tensor:
        """
        Reflector/Transmitter Query: "Given incident light, what goes towards view?"
        
        Applies the learned Transfer Function (BRDF/BTDF/WDF slice).
        
        Args:
            surface_points: [N, 3] Points on the surface where interaction happens.
            incident_light: Light arriving at surface (from illuminate()).
            view_direction: [N, 3] Direction towards the viewer/camera.
            
        Returns:
            [N, 3] (or [N, K]) Outgoing radiance/color towards viewer.
        """
        pass