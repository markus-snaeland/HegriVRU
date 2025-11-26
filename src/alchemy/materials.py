"""
Materials and Spectra (Alchemy)
===============================

Defines spectral curves and material properties for pure analytic rendering.
Includes a library of physically accurate presets using Sellmeier equations.
"""

import torch
from dataclasses import dataclass
from typing import Callable, Dict, Optional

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

class MaterialLibrary:
    """
    Static library of physical material presets.
    Uses Sellmeier equations where applicable.
    """
    
    @staticmethod
    def sellmeier_glass(B1, B2, B3, C1, C2, C3):
        """
        Returns a callable for n(lambda) using the Sellmeier equation.
        Lambda in microns.
        n^2 = 1 + B1*L^2/(L^2-C1) + B2*L^2/(L^2-C2) + B3*L^2/(L^2-C3)
        """
        def n_func(w):
            # w in microns
            w2 = w**2
            n2 = 1.0 + \
                 (B1 * w2) / (w2 - C1) + \
                 (B2 * w2) / (w2 - C2) + \
                 (B3 * w2) / (w2 - C3)
            return torch.sqrt(torch.clamp(n2, min=1.0))
        return n_func

    # --- Presets ---
    
    # 1. Air (Standard Atmosphere)
    AIR = MaterialProfile("Air", 
                          ior_real=SpectralCurve(const_ior(1.0003)), 
                          ior_imag=SpectralCurve(const_ior(0.0)))

    # 2. BK7 (N-BK7 Schott) - The workhorse optical glass
    # Coefficients from refractiveindex.info
    BK7 = MaterialProfile("N-BK7",
                          ior_real=SpectralCurve(sellmeier_glass(
                              1.03961212, 0.231792344, 1.01046945,
                              0.00600069867, 0.0200179144, 103.560653
                          )),
                          ior_imag=SpectralCurve(const_ior(0.0)))

    # 3. Fused Silica (SiO2) - UV transmission
    FUSED_SILICA = MaterialProfile("Fused Silica",
                                   ior_real=SpectralCurve(sellmeier_glass(
                                       0.6961663, 0.4079426, 0.8974794,
                                       0.00467914826, 0.0135120631, 97.9340025
                                   )),
                                   ior_imag=SpectralCurve(const_ior(0.0)))

    # 4. SF11 (Dense Flint) - High dispersion
    SF11 = MaterialProfile("N-SF11",
                           ior_real=SpectralCurve(sellmeier_glass(
                               1.73759695, 0.313747346, 1.89878101,
                               0.013188707, 0.0623068142, 155.23629
                           )),
                           ior_imag=SpectralCurve(const_ior(0.0)))

    # 5. Polycarbonate (Plastic)
    # Approximate Cauchy: n = 1.586 + 0.00596/lambda^2 + ...
    POLYCARBONATE = MaterialProfile("Polycarbonate",
                                    ior_real=SpectralCurve(lambda w: 1.586 + 0.00596 / (w**2)),
                                    ior_imag=SpectralCurve(const_ior(0.0)))

    # 6. Water (H2O at 20C)
    WATER = MaterialProfile("Water",
                            ior_real=SpectralCurve(lambda w: 1.31848 + 0.006662 / (w**2 - 0.01292)),
                            ior_imag=SpectralCurve(const_ior(1e-9))) # Very low absorption in visible

    # 7. Gold (Au) - Metal (Drude-Lorentz approximation needed, using simple interpolation here)
    # Using Johnson and Christy data interpolation
    GOLD = MaterialProfile("Gold",
                       ior_real=SpectralCurve(lambda w: 0.18 + 1.0 * (w - 0.4)), # Placeholder for complex metal
                       ior_imag=SpectralCurve(lambda w: 2.0 + 2.0 * (w - 0.4)))

    @classmethod
    def get_preset(cls, name: str) -> MaterialProfile:
        presets = {
            "Air": cls.AIR,
            "N-BK7": cls.BK7,
            "Fused Silica": cls.FUSED_SILICA,
            "N-SF11": cls.SF11,
            "Polycarbonate": cls.POLYCARBONATE,
            "Water": cls.WATER,
            "Gold": cls.GOLD
        }
        return presets.get(name, cls.BK7)
        
    @classmethod
    def list_presets(cls):
        return ["Air", "N-BK7", "Fused Silica", "N-SF11", "Polycarbonate", "Water", "Gold"]

# Legacy Dict for compatibility
MATERIAL_LIBRARY = {
    "air": MaterialLibrary.AIR,
    "glass": MaterialLibrary.BK7,
    "gold": MaterialLibrary.GOLD
}
