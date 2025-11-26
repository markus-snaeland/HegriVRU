"""
Angular Spectrum Method (ASM) Solver
====================================

Exact scalar wave propagation for planar fields.
Solves the Rayleigh-Sommerfeld diffraction integral in the frequency domain.

References:
- Goodman, J. W. (2005). Introduction to Fourier Optics.
- Voelz, D. G. (2011). Computational Fourier Optics.
"""

import torch
import numpy as np
import torch.fft as fft
from typing import Tuple, Optional

class AngularSpectrumSolver:
    """
    Propagates a complex optical field U(x,y,0) to U(x,y,z) using the Angular Spectrum Method.
    
    The method decomposes the field into plane waves, propagates each phase 
    by exp(i * kz * sqrt(1 - (lambda*fx)^2 - (lambda*fy)^2)), and reconstructs.
    """
    
    def __init__(self, shape: Tuple[int, int], dx: float, wavelength: float, device: torch.device = None):
        """
        Initialize the solver for a fixed grid size.
        
        Args:
            shape: (Ny, Nx) grid dimensions
            dx: Pixel pitch (meters)
            wavelength: Optical wavelength (meters)
            device: Torch device
        """
        self.Ny, self.Nx = shape
        self.dx = dx
        self.wavelength = wavelength
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Spatial Frequencies
        # fftfreq returns [0, 1, ..., n/2-1, -n/2, ..., -1] / (d*n)
        fx = fft.fftfreq(self.Nx, d=self.dx).to(self.device)
        fy = fft.fftfreq(self.Ny, d=self.dx).to(self.device)
        self.FX, self.FY = torch.meshgrid(fx, fy, indexing='xy')
        
        # Squared magnitude of frequency vector
        self.f_sq = self.FX**2 + self.FY**2
        
        # Wavenumber
        self.k = 2 * np.pi / self.wavelength

    def propagate(self, field: torch.Tensor, z: float) -> torch.Tensor:
        """
        Propagate the field by distance z.
        
        Args:
            field: [Ny, Nx] complex tensor representing U(x,y)
            z: Propagation distance (meters)
            
        Returns:
            [Ny, Nx] complex tensor representing U(x,y,z)
        """
        if field.device != self.device:
            field = field.to(self.device)
            
        # 1. Fourier Transform of input field
        A_0 = fft.fft2(field)
        
        # 2. Transfer Function H(fx, fy)
        # H = exp(j * k * z * sqrt(1 - (lambda * f)^2))
        
        # Evanscent wave handling:
        # If fx^2 + fy^2 > 1/lambda^2, the sqrt is imaginary -> exponential decay.
        # Ideally, we calculate sqrt argument.
        
        # (lambda * f)^2
        lambda_f_sq = (self.wavelength ** 2) * self.f_sq
        
        # Argument inside sqrt
        root_arg = 1.0 - lambda_f_sq
        
        # Mask for propagating vs evanescent waves
        # Propagating: root_arg >= 0
        # Evanescent: root_arg < 0
        
        # Calculate phase term
        # For propagating: exp(j * k * z * sqrt(...))
        # For evanescent: exp(- k * z * sqrt(abs(...))) -> usually ignored/damped to 0
        
        # Using complex sqrt for generality
        # We need to be careful with PyTorch complex types
        
        # Construct H
        # Phase = k * z * sqrt(1 - (lambda*f)^2)
        # Note: 2*pi * f * z is incorrect. It's k_z * z.
        # k_z = k * sqrt(1 - (lambda*f)^2)
        
        kz = self.k * torch.sqrt(root_arg.to(torch.complex64))
        
        # H = exp(1j * kz * z)
        H = torch.exp(1j * kz * z)
        
        # Filter evanescent waves (optional, but physically correct to dampen them)
        # Real part of kz corresponds to phase (propagating)
        # Imaginary part corresponds to decay (evanescent)
        # The complex sqrt handles this, but strictly evanescent waves decay extremely fast.
        
        # 3. Apply Transfer Function
        A_z = A_0 * H
        
        # 4. Inverse Fourier Transform
        U_z = fft.ifft2(A_z)
        
        return U_z

# --- Aperture Generation Tools ---

def rect_aperture(shape: Tuple[int, int], dx: float, width: float, height: float, device: torch.device) -> torch.Tensor:
    """Creates a rectangular aperture (single slit)."""
    Ny, Nx = shape
    y = (torch.arange(Ny, device=device) - Ny//2) * dx
    x = (torch.arange(Nx, device=device) - Nx//2) * dx
    Y, X = torch.meshgrid(y, x, indexing='ij')
    
    mask = (torch.abs(X) <= width/2) & (torch.abs(Y) <= height/2)
    return mask.to(torch.complex64)

def double_slit(shape: Tuple[int, int], dx: float, slit_width: float, separation: float, height: float, device: torch.device) -> torch.Tensor:
    """Creates a double slit aperture."""
    # Left slit centered at -separation/2
    left = rect_aperture(shape, dx, slit_width, height, device)
    # Right slit centered at +separation/2
    # We can't simply call rect_aperture twice because of centering.
    # Let's do it manually.
    Ny, Nx = shape
    y = (torch.arange(Ny, device=device) - Ny//2) * dx
    x = (torch.arange(Nx, device=device) - Nx//2) * dx
    Y, X = torch.meshgrid(y, x, indexing='ij')
    
    mask_left = (torch.abs(X + separation/2) <= slit_width/2) & (torch.abs(Y) <= height/2)
    mask_right = (torch.abs(X - separation/2) <= slit_width/2) & (torch.abs(Y) <= height/2)
    
    return (mask_left | mask_right).float().complex()

def circular_aperture(shape: Tuple[int, int], dx: float, radius: float, device: torch.device) -> torch.Tensor:
    """Creates a circular aperture."""
    Ny, Nx = shape
    y = (torch.arange(Ny, device=device) - Ny//2) * dx
    x = (torch.arange(Nx, device=device) - Nx//2) * dx
    Y, X = torch.meshgrid(y, x, indexing='ij')
    
    mask = (X**2 + Y**2) <= radius**2
    return mask.to(torch.complex64)

