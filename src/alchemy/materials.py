"""
Materials and Spectra (Alchemy)
===============================

Defines spectral curves and material properties for pure analytic rendering.
"""

import torch
from dataclasses import dataclass
from typing import Callable, Dict

# Spectral range (Visible Light)
LAMBDA_MIN = 0.4 # microns
LAMBDA_MAX = 0.7 # microns

class SpectralCurve:
    """
    Represents a continuous function of wavelength I(lambda).
    Implemented as an analytic function or interpolated table.
    """
    def __init__(self, func: Callable[[torch.Tensor], torch.Tensor]):
        self.func = func
        
    def __call__(self, wavelengths: torch.Tensor) -> torch.Tensor:
        return self.func(wavelengths)

# Standard Illuminants
def d65_spectrum(wavelengths):
    # Approximate D65 (Daylight)
    # Normalized to peak at 1.0
    # Simple Gaussian approx for now
    return torch.exp(-((wavelengths - 0.55) / 0.15)**2)

# CIE Color Matching Functions (Gaussian approximations)
def cie_x(wavelengths):
    return 1.0 * torch.exp(-((wavelengths - 0.600) / 0.035)**2) + \
           0.3 * torch.exp(-((wavelengths - 0.450) / 0.030)**2)

def cie_y(wavelengths):
    return 1.0 * torch.exp(-((wavelengths - 0.555) / 0.045)**2)

def cie_z(wavelengths):
    return 1.7 * torch.exp(-((wavelengths - 0.450) / 0.030)**2)

@dataclass
class MaterialProfile:
    """
    Material definition with full spectral properties.
    """
    name: str
    ior_real: SpectralCurve # n(lambda)
    ior_imag: SpectralCurve # kappa(lambda)
    
    def get_complex_ior(self, wavelengths: torch.Tensor) -> torch.Tensor:
        n = self.ior_real(wavelengths)
        k = self.ior_imag(wavelengths)
        return torch.complex(n, k)

# Concrete Materials
def const_ior(val): return lambda w: torch.full_like(w, val)

AIR = MaterialProfile("Air", 
                      ior_real=SpectralCurve(const_ior(1.0003)), 
                      ior_imag=SpectralCurve(const_ior(0.0)))

GLASS_BK7 = MaterialProfile("BK7",
                            # Sellmeier equation approximation or simple Cauchy
                            ior_real=SpectralCurve(lambda w: 1.5046 + 0.0042 / (w**2)),
                            ior_imag=SpectralCurve(const_ior(0.0)))

# Absorbing (Gold)
GOLD = MaterialProfile("Gold",
                       ior_real=SpectralCurve(lambda w: 0.18 + 1.0 * (w - 0.4)), # Fake curve
                       ior_imag=SpectralCurve(lambda w: 2.0 + 2.0 * (w - 0.4)))

MATERIAL_LIBRARY = {
    "air": AIR,
    "glass": GLASS_BK7,
    "gold": GOLD
}
