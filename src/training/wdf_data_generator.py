"""
WDF Training Data Generator
===========================

Bridges Angular Spectrum Method (ASM) wave optics with Wigner Distribution Function (WDF)
to generate training data for Neural Holograms.

Pipeline: Aperture/Field -> ASM Propagation -> WDF Phase Space -> Ray Samples

This is used for training holograms of diffractive objects (apertures, gratings, 
holograms) where ray optics fails and wave effects dominate.

References:
- HOLOGRAPHIC_WORKFLOW.md: Training workflow
- Goodman (2005): Introduction to Fourier Optics
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass

from src.physics.wave_optics import AngularSpectrumSolver, rect_aperture, circular_aperture
from src.physics.wigner import WignerTransformer


@dataclass
class WDFTrainingConfig:
    """Configuration for WDF-based training data generation."""
    
    # Grid parameters
    grid_size: Tuple[int, int] = (256, 256)  # (Ny, Nx)
    pixel_pitch: float = 1e-6  # 1 micron per pixel
    
    # Optical parameters
    wavelength: float = 0.5e-6  # 500nm (green)
    propagation_distances: List[float] = None  # z distances to sample
    
    # Sampling parameters
    num_samples_per_distance: int = 10000
    use_separable_wdf: bool = True  # Memory efficient mode
    
    # Device
    device: torch.device = None
    
    def __post_init__(self):
        if self.device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.propagation_distances is None:
            # Default: sample at multiple z distances
            self.propagation_distances = [10e-6, 50e-6, 100e-6, 500e-6, 1000e-6]


class WDFDataGenerator:
    """
    Generate training data from diffractive objects via Wigner bridge.
    
    Pipeline:
    1. Define aperture/field at z=0
    2. Propagate via Angular Spectrum Method to z=z_prop
    3. Compute Wigner Distribution of output field
    4. Sample (position, direction) rays from WDF
    
    The resulting rays preserve the angular correlations (coherence)
    of the diffracted field, which is critical for accurate hologram training.
    
    Attributes:
        config: WDFTrainingConfig with generation parameters
        solver: AngularSpectrumSolver for wave propagation
        transformer: WignerTransformer for phase-space conversion
    """
    
    def __init__(self, config: WDFTrainingConfig = None):
        """
        Initialize the WDF data generator.
        
        Args:
            config: Configuration parameters (uses defaults if None)
        """
        self.config = config or WDFTrainingConfig()
        
        # Initialize wave optics solver
        self.solver = AngularSpectrumSolver(
            shape=self.config.grid_size,
            dx=self.config.pixel_pitch,
            wavelength=self.config.wavelength,
            device=self.config.device
        )
        
        # Initialize Wigner transformer
        self.transformer = WignerTransformer(device=self.config.device)
    
    def generate_from_aperture(
        self,
        aperture: torch.Tensor,
        z_distances: List[float] = None,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate training data from an aperture.
        
        Args:
            aperture: [Ny, Nx] complex tensor (transmission function)
            z_distances: List of propagation distances to sample
            num_samples: Total number of ray samples to generate
            
        Returns:
            Dictionary with training data:
                - ray_origins: [N, 3] ray start positions
                - ray_directions: [N, 3] ray directions
                - z_values: [N, 1] z-coordinate of sample plane
                - wavelengths: [N, 1] wavelength values
                - intensities: [N, 1] local intensity at sample point
        """
        z_distances = z_distances or self.config.propagation_distances
        num_samples = num_samples or (self.config.num_samples_per_distance * len(z_distances))
        samples_per_z = num_samples // len(z_distances)
        
        all_origins = []
        all_directions = []
        all_z = []
        all_wavelengths = []
        all_intensities = []
        
        for z in z_distances:
            # 1. Propagate field to z
            field_z = self.solver.propagate(aperture, z)
            
            # 2. Compute Wigner distribution
            origins, directions, intensities = self._sample_from_field(
                field_z, samples_per_z
            )
            
            # 3. Adjust z-coordinate
            origins[:, 2] = z
            
            # Collect samples
            all_origins.append(origins)
            all_directions.append(directions)
            all_z.append(torch.full((len(origins), 1), z, device=self.config.device))
            all_wavelengths.append(
                torch.full((len(origins), 1), self.config.wavelength, device=self.config.device)
            )
            all_intensities.append(intensities.unsqueeze(1))
        
        return {
            'ray_origins': torch.cat(all_origins, dim=0),
            'ray_directions': torch.cat(all_directions, dim=0),
            'z_values': torch.cat(all_z, dim=0),
            'wavelengths': torch.cat(all_wavelengths, dim=0),
            'intensities': torch.cat(all_intensities, dim=0)
        }
    
    def generate_single_slit(
        self,
        slit_width: float,
        slit_height: float = None,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate training data for single slit diffraction.
        
        Args:
            slit_width: Width of slit in meters
            slit_height: Height of slit (default: full grid height)
            num_samples: Number of samples to generate
            
        Returns:
            Training data dictionary
        """
        if slit_height is None:
            slit_height = self.config.grid_size[0] * self.config.pixel_pitch
        
        # Create slit aperture
        aperture = rect_aperture(
            shape=self.config.grid_size,
            dx=self.config.pixel_pitch,
            width=slit_width,
            height=slit_height,
            device=self.config.device
        )
        
        return self.generate_from_aperture(aperture, num_samples=num_samples)
    
    def generate_double_slit(
        self,
        slit_width: float,
        slit_separation: float,
        slit_height: float = None,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate training data for double slit interference.
        
        Args:
            slit_width: Width of each slit
            slit_separation: Distance between slit centers
            slit_height: Height of slits
            num_samples: Number of samples to generate
            
        Returns:
            Training data dictionary
        """
        if slit_height is None:
            slit_height = self.config.grid_size[0] * self.config.pixel_pitch
        
        Ny, Nx = self.config.grid_size
        dx = self.config.pixel_pitch
        
        # Create coordinate grids
        y = (torch.arange(Ny, device=self.config.device) - Ny//2) * dx
        x = (torch.arange(Nx, device=self.config.device) - Nx//2) * dx
        Y, X = torch.meshgrid(y, x, indexing='ij')
        
        # Left slit
        left_center = -slit_separation / 2
        mask_left = (torch.abs(X - left_center) <= slit_width/2) & (torch.abs(Y) <= slit_height/2)
        
        # Right slit
        right_center = slit_separation / 2
        mask_right = (torch.abs(X - right_center) <= slit_width/2) & (torch.abs(Y) <= slit_height/2)
        
        aperture = (mask_left | mask_right).to(torch.complex64)
        
        return self.generate_from_aperture(aperture, num_samples=num_samples)
    
    def generate_circular_aperture(
        self,
        radius: float,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate training data for circular aperture (Airy pattern).
        
        Args:
            radius: Aperture radius in meters
            num_samples: Number of samples to generate
            
        Returns:
            Training data dictionary
        """
        aperture = circular_aperture(
            shape=self.config.grid_size,
            dx=self.config.pixel_pitch,
            radius=radius,
            device=self.config.device
        )
        
        return self.generate_from_aperture(aperture, num_samples=num_samples)
    
    def generate_from_phase_mask(
        self,
        phase_profile: torch.Tensor,
        amplitude: torch.Tensor = None,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate training data from a phase mask (e.g., lens, grating).
        
        Args:
            phase_profile: [Ny, Nx] phase in radians
            amplitude: [Ny, Nx] amplitude mask (default: uniform)
            num_samples: Number of samples to generate
            
        Returns:
            Training data dictionary
        """
        if amplitude is None:
            amplitude = torch.ones_like(phase_profile)
        
        # Create complex field: U = A * exp(i*phi)
        field = amplitude * torch.exp(1j * phase_profile)
        
        return self.generate_from_aperture(field.to(torch.complex64), num_samples=num_samples)
    
    def _sample_from_field(
        self,
        field: torch.Tensor,
        num_samples: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample rays from a complex field using WDF.
        
        Args:
            field: [Ny, Nx] complex field
            num_samples: Number of rays to sample
            
        Returns:
            origins: [N, 3] ray origins
            directions: [N, 3] ray directions
            intensities: [N] intensity at sample points
        """
        dx = self.config.pixel_pitch
        dy = self.config.pixel_pitch
        
        if self.config.use_separable_wdf:
            # Memory-efficient separable approximation
            # Compute marginal WDFs
            field_x = field.sum(dim=0)
            field_y = field.sum(dim=1)
            
            Wx, x_axis, kx_axis = self.transformer.compute_wigner_1d(field_x, dx)
            Wy, y_axis, ky_axis = self.transformer.compute_wigner_1d(field_y, dy)
            
            # Sample rays
            origins, directions = self.transformer.sample_rays_from_wigner_2d_separable(
                Wx, Wy, x_axis, y_axis, kx_axis, ky_axis,
                num_samples, self.config.wavelength
            )
        else:
            # Full 4D WDF (memory intensive)
            W, x_axis, y_axis, kx_axis, ky_axis = self.transformer.compute_wigner_2d(
                field, dx, dy
            )
            
            origins, directions = self.transformer.sample_rays_from_wigner_2d(
                W, x_axis, y_axis, kx_axis, ky_axis,
                num_samples, self.config.wavelength
            )
        
        # Compute intensity at sample points
        # Interpolate from field intensity
        intensities = self._interpolate_intensity(field, origins)
        
        return origins, directions, intensities
    
    def _interpolate_intensity(
        self,
        field: torch.Tensor,
        positions: torch.Tensor
    ) -> torch.Tensor:
        """
        Interpolate field intensity at given positions.
        
        Args:
            field: [Ny, Nx] complex field
            positions: [N, 3] positions (x, y, z)
            
        Returns:
            [N] intensity values
        """
        Ny, Nx = field.shape
        dx = self.config.pixel_pitch
        
        # Convert positions to grid indices
        # Field is centered at (0, 0)
        x_idx = (positions[:, 0] / dx + Nx / 2).long()
        y_idx = (positions[:, 1] / dx + Ny / 2).long()
        
        # Clamp to valid range
        x_idx = torch.clamp(x_idx, 0, Nx - 1)
        y_idx = torch.clamp(y_idx, 0, Ny - 1)
        
        # Sample intensity
        intensity = (field.abs() ** 2)[y_idx, x_idx]
        
        return intensity


def create_training_dataset(
    generator: WDFDataGenerator,
    aperture_type: str = 'single_slit',
    params: Dict = None,
    num_samples: int = 100000,
    train_split: float = 0.8
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Create train/test split from WDF-generated data.
    
    Args:
        generator: WDFDataGenerator instance
        aperture_type: Type of aperture ('single_slit', 'double_slit', 'circular')
        params: Parameters for the aperture type
        num_samples: Total number of samples
        train_split: Fraction for training
        
    Returns:
        (train_data, test_data) dictionaries
    """
    params = params or {}
    
    # Generate data based on aperture type
    if aperture_type == 'single_slit':
        data = generator.generate_single_slit(
            slit_width=params.get('width', 10e-6),
            num_samples=num_samples
        )
    elif aperture_type == 'double_slit':
        data = generator.generate_double_slit(
            slit_width=params.get('width', 5e-6),
            slit_separation=params.get('separation', 20e-6),
            num_samples=num_samples
        )
    elif aperture_type == 'circular':
        data = generator.generate_circular_aperture(
            radius=params.get('radius', 25e-6),
            num_samples=num_samples
        )
    else:
        raise ValueError(f"Unknown aperture type: {aperture_type}")
    
    # Split into train/test
    N = data['ray_origins'].shape[0]
    split_idx = int(N * train_split)
    indices = torch.randperm(N)
    
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    train_data = {k: v[train_indices] for k, v in data.items()}
    test_data = {k: v[test_indices] for k, v in data.items()}
    
    return train_data, test_data


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing WDF Training Data Generator")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Create generator with small grid for testing
    config = WDFTrainingConfig(
        grid_size=(64, 64),
        pixel_pitch=2e-6,
        wavelength=0.5e-6,
        propagation_distances=[50e-6, 100e-6],
        num_samples_per_distance=1000,
        use_separable_wdf=True,
        device=device
    )
    
    generator = WDFDataGenerator(config)
    
    # Test 1: Single slit
    print("\n[Test 1] Single Slit Diffraction")
    data = generator.generate_single_slit(slit_width=20e-6, num_samples=2000)
    print(f"  Generated {data['ray_origins'].shape[0]} samples")
    print(f"  Origin range X: [{data['ray_origins'][:, 0].min():.2e}, {data['ray_origins'][:, 0].max():.2e}]")
    print(f"  Direction Z mean: {data['ray_directions'][:, 2].mean():.4f}")
    
    # Test 2: Double slit
    print("\n[Test 2] Double Slit Interference")
    data = generator.generate_double_slit(
        slit_width=10e-6,
        slit_separation=40e-6,
        num_samples=2000
    )
    print(f"  Generated {data['ray_origins'].shape[0]} samples")
    
    # Test 3: Circular aperture
    print("\n[Test 3] Circular Aperture (Airy)")
    data = generator.generate_circular_aperture(radius=20e-6, num_samples=2000)
    print(f"  Generated {data['ray_origins'].shape[0]} samples")
    
    # Test 4: Train/test split
    print("\n[Test 4] Train/Test Split")
    train_data, test_data = create_training_dataset(
        generator,
        aperture_type='single_slit',
        params={'width': 20e-6},
        num_samples=5000,
        train_split=0.8
    )
    print(f"  Train samples: {train_data['ray_origins'].shape[0]}")
    print(f"  Test samples: {test_data['ray_origins'].shape[0]}")
    
    print("\n" + "=" * 70)
    print("All WDF Data Generator tests passed!")
    print("=" * 70)

