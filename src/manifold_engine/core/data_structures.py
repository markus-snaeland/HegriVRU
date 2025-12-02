"""
Core Data Structures for HegriVRU
=================================

Implements WavePacket3D, RoutingTensor3D, and MaterialTensor with:
- Lumen contribution tracking (ALGORITHMIC_OPTIMIZATION.md §1)
- Distance-adaptive epsilon
- Structure-of-arrays GPU layout
"""

import torch
from torch import Tensor
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class WavePacket3D:
    """
    ε-cone bundles for 3D volumetric routing (Theorem 2.1).
    
    Optics-first: ΔΩ propagates via Snell Jacobian (Theorem 1.1).
    Distance-adaptive: ε(d) = ε_base × (θ_px / θ_proj) where θ_proj = 2×atan(size/(2×d))
    
    Lumen tracking: Accumulates contribution L_accum along path.
    Terminates when L_accum < threshold (typically 1/255 for 8-bit display).
    """
    # Core Geometry
    origins: Tensor          # [B, 3] - World space positions (FP32)
    directions: Tensor       # [B, 3] - Normalized direction vectors (unit)
    
    # Optical Properties
    spread_omega: Tensor     # [B, 1] - Solid angle ΔΩ (rad²) from ε²
    wavelengths: Tensor      # [B, K] - Spectral bands (K=5 typical: 0.4-0.7 μm)
    
    # Tracking
    optical_depth: Tensor    # [B, 1] - Accumulated extinction ∫σ_t ds
    
    # Wave/Quantum Properties (NEW - Feynman's Dream)
    phase: Tensor            # [B, 1] - Scalar phase φ ∈ [0, 2π)
    amplitude: Tensor        # [B, K] - Complex amplitude magnitude |A| (sqrt(Intensity))
    coherence_mask: Tensor   # [B, 1] - Coherence factor γ ∈ [0, 1] (0=incoherent, 1=coherent)

    # Lumen Tracking (NEW - ALGORITHMIC_OPTIMIZATION.md)
    lumen_accum: Tensor      # [B, K] - Accumulated contribution per spectral band
    lumen_threshold: float   # Termination threshold (default: 1/255 for 8-bit)
    
    # Wave/Quantum Properties (NEW - Feynman's Dream)
    polarization: Optional[Tensor] = None # [B, 3] - Normalized Electric Field Vector (Linear Pol) or Stokes

    # Device Management
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype: torch.dtype = torch.float32
    
    def to(self, device: torch.device) -> 'WavePacket3D':
        """Transfer all tensors to specified device."""
        return WavePacket3D(
            origins=self.origins.to(device),
            directions=self.directions.to(device),
            spread_omega=self.spread_omega.to(device),
            wavelengths=self.wavelengths.to(device),
            optical_depth=self.optical_depth.to(device),
            phase=self.phase.to(device),
            amplitude=self.amplitude.to(device),
            coherence_mask=self.coherence_mask.to(device),
            polarization=self.polarization.to(device) if self.polarization is not None else None,
            lumen_accum=self.lumen_accum.to(device),
            lumen_threshold=self.lumen_threshold,
            device=device,
            dtype=self.dtype
        )

    def __post_init__(self):
        """Validate tensor shapes and normalization."""
        B = self.origins.shape[0]
        assert self.directions.shape == (B, 3), f"Directions shape mismatch: {self.directions.shape}"
        assert self.spread_omega.shape == (B, 1), f"Spread omega shape mismatch: {self.spread_omega.shape}"
        assert self.optical_depth.shape == (B, 1), f"Optical depth shape mismatch: {self.optical_depth.shape}"
        
        # Validate Wave Properties
        assert self.phase.shape == (B, 1), f"Phase shape mismatch: {self.phase.shape}"
        assert self.amplitude.shape == self.wavelengths.shape, f"Amplitude shape mismatch: {self.amplitude.shape}"
        assert self.coherence_mask.shape == (B, 1), f"Coherence mask shape mismatch: {self.coherence_mask.shape}"
        
        if self.polarization is not None:
            assert self.polarization.shape == (B, 3), f"Polarization shape mismatch: {self.polarization.shape}"

        # Ensure directions are normalized
        norms = torch.norm(self.directions, dim=-1, keepdim=True)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
            self.directions = self.directions / (norms + 1e-8)
    
    def is_active(self) -> Tensor:
        """
        Check if packet still contributes above threshold.
        
        Returns:
            [B] boolean mask (True = active, False = terminated)
        
        Complexity: O(B·K) max reduction.
        """
        # Energy is proportional to amplitude squared
        intensity = self.amplitude ** 2
        max_contribution = intensity.max(dim=-1).values  # [B]
        return max_contribution > self.lumen_threshold
    
    def attenuate(self, transmittance: Tensor) -> 'WavePacket3D':
        """
        Apply material transmittance and update accumulated lumen/amplitude.
        
        Args:
            transmittance: [B, K] per-band attenuation in [0, 1] (Intensity factor)
        
        Returns:
            New WavePacket3D with updated amplitude.
        
        Complexity: O(B·K) element-wise multiply.
        """
        # Transmittance applies to intensity, so amplitude scales by sqrt(T)
        # But if transmittance is already amplitude factor, use directly.
        # Assuming transmittance is intensity factor (standard physics):
        amp_factor = torch.sqrt(transmittance + 1e-8)
        new_amplitude = self.amplitude * amp_factor
        
        # Update legacy lumen_accum for backward compatibility if needed, 
        # or just rely on amplitude. Keeping lumen_accum consistent with intensity.
        new_lumen = self.lumen_accum * transmittance
        
        # Update optical depth: T = exp(-tau) -> tau = -ln(T)
        # Accumulate: tau_new = tau_old - ln(T)
        delta_tau = -torch.log(torch.clamp(transmittance, min=1e-8)).mean(dim=-1, keepdim=True)
        new_optical_depth = self.optical_depth + delta_tau

        return WavePacket3D(
            origins=self.origins,
            directions=self.directions,
            spread_omega=self.spread_omega,
            wavelengths=self.wavelengths,
            optical_depth=new_optical_depth,
            phase=self.phase,
            amplitude=new_amplitude,
            coherence_mask=self.coherence_mask,
            polarization=self.polarization,
            lumen_accum=new_lumen,
            lumen_threshold=self.lumen_threshold,
            device=self.device,
            dtype=self.dtype
        )
    
    def __len__(self) -> int:
        return self.origins.shape[0]
    
    @staticmethod
    def fibonacci_sphere_samples(N: int, device: torch.device = None) -> Tensor:
        """
        Generate N uniformly distributed directions on sphere via Fibonacci spiral.
        Ensures ΔΩ ≈ 4π/N uniform coverage.
        
        Args:
            N: Number of samples (typically 4π/ε² for target solid angle ε²)
            device: Target device (defaults to CPU)
        
        Returns:
            [N, 3] - Unit directions on sphere
        
        Complexity: O(N) generation.
        """
        if device is None:
            device = torch.device("cpu")
        
        indices = torch.arange(N, dtype=torch.float32, device=device)
        golden_ratio_conjugate = (5.0 ** 0.5 + 1.0) / 2.0
        
        theta = 2 * np.pi * indices / golden_ratio_conjugate  # Golden ratio spiral
        phi = torch.acos(1 - 2 * indices / N)  # Uniform cos(φ) distribution
        
        x = torch.sin(phi) * torch.cos(theta)
        y = torch.sin(phi) * torch.sin(theta)
        z = torch.cos(phi)
        
        return torch.stack([x, y, z], dim=-1)


@dataclass
class RoutingTensor3D:
    """
    Deterministic optical routing output (Theorem 1.1 Jacobian).
    
    Critical: delta_omega = det(∂ω_out/∂ω_in) from Snell boundary conditions.
    For sphere: δΩ ≈ (cos θ_i / cos θ_t)² × (n₁/n₂)² (solid angle Jacobian)
    """
    # Optical Routing
    next_direction: Tensor      # [B, 3] - Refracted/transmitted direction (unit vector)
    surface_normal: Tensor      # [B, 3] - Gradient ∇Φ (analytic or autograd)
    
    # Geometric Information
    geometric_depth: Tensor     # [B, 1] - Distance traveled inside primitive
    hit_mask: Tensor           # [B] - Boolean: True if ray intersected primitive
    
    # Critical Metrics (Optics-First)
    delta_omega: Tensor         # [B, 1] - Solid angle Jacobian detJ (Theorem 1.1) - REQUIRED
    
    # Material Reference
    material_id: Tensor         # [B, 1] - Pointer to material field latent code

    # Exit Information (NEW - For Ray Transfer)
    next_position: Optional[Tensor] = None # [B, 3] - Exit point for thick lenses/volumes

    angular_divergence: Optional[Tensor] = None # [B, 1] - Lipschitz constant δθ (Ticket Price) - REQUIRED for Manifold
    
    # Wave/Quantum Metrics (NEW - Feynman's Dream)
    phase_shift: Optional[Tensor] = None         # [B, 1] - Phase shift δφ (OPL * k)
    optical_path_length: Optional[Tensor] = None # [B, 1] - OPL ∫ n(s) ds
    
    # Polarization (Pure Wave Theory)
    next_polarization: Optional[Tensor] = None   # [B, 3] - Transformed polarization vector P_out
    jones_matrix: Optional[Tensor] = None        # [B, 2, 2] - Local Jones matrix for polarization change
    
    # Optional Advanced Features
    fresnel_coeff: Optional[Tensor] = None  # [B, 1] - Reflection coefficient
    
    def __post_init__(self):
        """Validate consistency."""
        B = self.next_direction.shape[0]
        assert self.next_direction.shape == (B, 3)
        assert self.surface_normal.shape == (B, 3)
        assert self.delta_omega.shape == (B, 1)
        assert self.geometric_depth.shape == (B, 1)
        
        # Validate Wave Metrics if present
        if self.phase_shift is not None:
            assert self.phase_shift.shape == (B, 1), f"Phase shift shape mismatch: {self.phase_shift.shape}"
        if self.optical_path_length is not None:
            assert self.optical_path_length.shape == (B, 1), f"OPL shape mismatch: {self.optical_path_length.shape}"
        
        # Validate unit vectors (allow some tolerance for numerical errors)
        dir_norms = torch.norm(self.next_direction, dim=-1)
        normal_norms = torch.norm(self.surface_normal, dim=-1)
        assert torch.allclose(dir_norms, torch.ones_like(dir_norms), atol=1e-4), \
            f"next_direction not normalized: {dir_norms.min():.6f} - {dir_norms.max():.6f}"
        assert torch.allclose(normal_norms, torch.ones_like(normal_norms), atol=1e-4), \
            f"surface_normal not normalized: {normal_norms.min():.6f} - {normal_norms.max():.6f}"
        
        # Validate delta_omega > 0
        assert (self.delta_omega >= 0).all(), f"delta_omega has negative values: {self.delta_omega.min():.6f}"


@dataclass
class MaterialTensor:
    """
    Output of material field query.
    
    Spectral representation with K bands (default K=5: 0.4-0.7 μm).
    """
    # Spectral Properties
    refractive_index: Tensor    # [B, K] - Wavelength-dependent n(λ)
    absorption_coeff: Tensor    # [B, K] - σ_a(λ) for Beer-Lambert
    scattering_coeff: Tensor    # [B, K] - σ_s(λ) for Henyey-Greenstein
    
    # Emission (for light sources)
    emissive_radiance: Optional[Tensor] = None  # [B, K] - Spectral radiance L_e(λ)
    
    # Phase Function Parameters
    phase_anisotropy: Optional[Tensor] = None  # [B, 1] - Henyey-Greenstein g ∈ [-1, 1]
    
    # Latent Representation
    latent_code: Optional[Tensor] = None  # [B, 64] - For material interpolation
    
    @property
    def extinction_coeff(self) -> Tensor:
        """σ_t = σ_a + σ_s"""
        return self.absorption_coeff + self.scattering_coeff

    # Aliases for backward compatibility (deprecated)
    @property
    def emission(self) -> Optional[Tensor]:
        return self.emissive_radiance
    
    @property
    def g_anisotropy(self) -> Optional[Tensor]:
        return self.phase_anisotropy

    def __post_init__(self):
        """Validate physical constraints."""
        B, K = self.refractive_index.shape
        assert self.absorption_coeff.shape == (B, K)
        assert self.scattering_coeff.shape == (B, K)
        
        # Physical constraints
        assert (self.refractive_index >= 0).all(), "Refractive index must be non-negative"
        assert (self.absorption_coeff >= 0).all(), "Absorption must be non-negative"
        assert (self.scattering_coeff >= 0).all(), "Scattering must be non-negative"
        
        if self.phase_anisotropy is not None:
            assert (self.phase_anisotropy >= -1).all() and (self.phase_anisotropy <= 1).all(), \
                "Anisotropy g must be in [-1, 1]"


@dataclass
class AABB:
    """
    Axis-Aligned Bounding Box for hierarchical culling.
    """
    min_corner: Tensor  # [3] - Minimum coordinates (x, y, z)
    max_corner: Tensor  # [3] - Maximum coordinates (x, y, z)
    
    def size(self) -> Tensor:
        """Return [3] size vector."""
        return self.max_corner - self.min_corner
    
    def center(self) -> Tensor:
        """Return [3] center point."""
        return (self.min_corner + self.max_corner) / 2.0
    
    def distance_to(self, points: Tensor) -> Tensor:
        """
        Compute distance from points to AABB surface.
        
        Args:
            points: [B, 3] query points
        
        Returns:
            [B] distances (0 if inside, > 0 if outside)
        """
        # Clamp points to box
        clamped = torch.clamp(points, min=self.min_corner, max=self.max_corner)
        
        # Distance is norm of difference
        return torch.norm(points - clamped, dim=-1)
    
    def contains(self, points: Tensor) -> Tensor:
        """
        Check if points are inside AABB.
        
        Args:
            points: [B, 3] query points
        
        Returns:
            [B] boolean mask
        """
        inside_min = (points >= self.min_corner).all(dim=-1)
        inside_max = (points <= self.max_corner).all(dim=-1)
        return inside_min & inside_max


@dataclass
class PhaseTopology:
    """
    The "Light Corridor" Map (PHASE_TOPOLOGY_GI.md).
    
    Represents the excavated flow network of light in the scene.
    Used for O(1) Global Illumination lookup.
    """
    # Flow Field
    flow_density: Tensor     # [W, H, D, 1] - μ: Light intensity/flux density
    flow_direction: Tensor   # [W, H, D, 3] - ∇S: Gradient of phase (Poynting vector direction)
    phase_variance: Tensor   # [W, H, D, 1] - σ²: Turbulence/Diffusivity (Light Leakage)
    
    # Spatial Metadata
    grid_origin: Tensor      # [3] - World space origin of the grid
    grid_spacing: float      # Voxel size in world units

    # Diagnostic Data (Optional)
    corridor_mask: Optional[Tensor] = None  # [W, H, D, 1] - Binary mask of active corridors
    
    def sample(self, positions: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Sample the topology at given world positions.
        
        Args:
            positions: [B, 3] World space coordinates
            
        Returns:
            density: [B, 1]
            direction: [B, 3]
            variance: [B, 1]
        """
        # Normalize positions to grid coordinates [-1, 1] for grid_sample
        # Implementation detail: requires grid_sample logic
        pass


@dataclass
class IlluminationResult:
    """
    Result of a hologram illumination query.
    
    Used by Emitter Holograms to answer: "What light do you send to P?"
    """
    intensity: Tensor        # [N, 1] - Radiance/Flux magnitude
    color: Tensor            # [N, 3] - RGB Color (or [N, K] spectral)
    incident_direction: Tensor # [N, 3] - Direction FROM hologram TO point P
    
    def __post_init__(self):
        N = self.intensity.shape[0]
        assert self.intensity.shape == (N, 1)
        # Color: flexible, but usually 3 (RGB) or K (Spectral)
        # Direction: [N, 3], normalized
        norms = torch.norm(self.incident_direction, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), "Incident direction must be normalized"


def dist_adapt_epsilon(
    dists: Tensor,
    sizes: Tensor,
    eps_base: float = 0.01,
    theta_px: float = 1.0 / 1920.0
) -> Tensor:
    """
    Distance-adaptive epsilon for open-world scenes (Theorem 1.1 extension).
    
    ε(d) = ε_base × clamp(θ_px / θ_proj, min=1.0)
    where θ_proj = 2 × atan(size / (2×d))
    
    Args:
        dists: [N] - Distance to objects
        sizes: [N] - Object diameters
        eps_base: Base angular precision (radians)
        theta_px: Pixel angular size (default: 1/1920 for 1080p viewport)
    
    Returns:
        [N] - Per-object epsilon (clipped to ≥1.0 for numerical stability)
    
    Complexity: O(N) element-wise operations.
    """
    theta_proj = 2 * torch.atan(sizes / (2 * dists.clamp(min=1e-3)))  # Projected angular size
    epsilon_adaptive = eps_base * torch.clamp(theta_px / theta_proj, min=1.0)
    return epsilon_adaptive


def spectral_to_rgb(spectral: Tensor, wavelengths: Tensor = None) -> Tensor:
    """
    Convert spectral radiance to RGB using CIE XYZ color matching.
    
    Args:
        spectral: [..., K] spectral samples
        wavelengths: [K] wavelengths in μm (default: [0.4, 0.475, 0.55, 0.625, 0.7])
    
    Returns:
        [..., 3] RGB values
    
    Simplified version for K=5 bands (full CIE matching functions omitted).
    """
    if wavelengths is None:
        # Default 5-band spectral sampling
        wavelengths = torch.tensor([0.4, 0.475, 0.55, 0.625, 0.7], device=spectral.device)
    
    K = spectral.shape[-1]
    assert K == len(wavelengths), f"Spectral bands {K} != wavelengths {len(wavelengths)}"
    
    # Simplified RGB mapping (proper implementation would use full CIE tables)
    # For K=5: [violet, blue, green, orange, red]
    if K == 5:
        # Approximate mapping to RGB channels
        r = spectral[..., 3] * 0.7 + spectral[..., 4] * 1.0  # Orange + Red
        g = spectral[..., 1] * 0.3 + spectral[..., 2] * 1.0 + spectral[..., 3] * 0.3  # Blue + Green + Orange
        b = spectral[..., 0] * 1.0 + spectral[..., 1] * 0.7  # Violet + Blue
        
        rgb = torch.stack([r, g, b], dim=-1)
    else:
        # Fallback: Uniform sampling across visible spectrum
        # Map wavelengths to RGB peaks (R≈0.65μm, G≈0.55μm, B≈0.45μm)
        rgb_peaks = torch.tensor([0.65, 0.55, 0.45], device=spectral.device)
        
        # Gaussian weighting around RGB peaks
        rgb = []
        for peak in rgb_peaks:
            weights = torch.exp(-((wavelengths - peak) / 0.1) ** 2)  # σ=0.1μm
            weights = weights / weights.sum()
            rgb.append((spectral * weights).sum(dim=-1))
        
        rgb = torch.stack(rgb, dim=-1)
    
    # Clamp to [0, 1] and apply simple gamma correction
    rgb = torch.clamp(rgb, 0.0, 1.0)
    rgb = torch.pow(rgb, 1.0 / 2.2)  # sRGB gamma
    
    return rgb
