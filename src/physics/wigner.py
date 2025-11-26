"""
Wigner Distribution Function (WDF) Transformer
==============================================

Implements the Wigner-Ville Distribution to bridge Wave Optics and Neural Hologram Training.
Converts complex wavefields U(x) into phase-space density W(x, k) for training data generation.

References:
- Bastiaans, M. J. (1979). "Wigner distribution function and its application to first-order optics."
- Lohmann, A. W. (1980). "The Wigner distribution function and its optical production."
"""

import torch
import torch.fft as fft
import numpy as np
from typing import Tuple, Optional

class WignerTransformer:
    """
    Computes the Wigner Distribution Function for optical fields.
    
    W(x, k) = Integral [ U(x + xi/2) * U*(x - xi/2) * exp(-i * k * xi) ] d_xi
    
    Attributes:
        device: Torch device (CPU/CUDA)
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def compute_wigner_1d(self, field: torch.Tensor, dx: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute WDF for a 1D slice of a field U(x).
        
        Args:
            field: [N] complex tensor U(x)
            dx: Spatial step size
            
        Returns:
            W: [N, N] real tensor W(x, k)
            x_axis: [N] spatial coordinates
            k_axis: [N] spatial frequency coordinates
        
        Method:
        1. Form the autocorrelation matrix R(x, xi) = U(x + xi/2) * U*(x - xi/2)
        2. FFT along xi axis to get W(x, k)
        """
        N = field.shape[0]
        if field.device != self.device:
            field = field.to(self.device)
            
        # Spatial axis
        x_axis = (torch.arange(N, device=self.device) - N//2) * dx
        
        # Frequency axis (k = 2*pi*f)
        # The FFT of the autocorrelation gives K space.
        # The range of xi is [-L, L], so resolution in k is 2*pi / L
        # Standard FFT freq range
        freqs = fft.fftshift(fft.fftfreq(N, d=dx)) # [cycles/meter]
        k_axis = 2 * np.pi * freqs # [rad/meter]
        
        # --- Efficient Vectorized Implementation ---
        # We need to compute U(x + xi/2) * U*(x - xi/2)
        # This requires shifting the signal.
        # Construct a 2D matrix of shifted versions.
        
        # Grid indices
        # We want matrix M[x_idx, xi_idx]
        # x varies along dim 0, xi along dim 1
        
        n = torch.arange(N, device=self.device)
        x_idx = n.unsqueeze(1) # Column vector 0..N-1
        xi_idx = n.unsqueeze(0) - N//2 # Row vector -N/2..N/2
        
        # Indices for U:
        # i1 = x + xi/2
        # i2 = x - xi/2
        # Note: WDF is usually defined for continuous variables. 
        # For discrete, we often oversample by 2x to avoid aliasing, 
        # or use the definition where xi steps by 2 grid points.
        
        # Standard Discrete WDF (Claasen-Mecklenbrauker):
        # W(n, theta) = 2 * Sum_{m} U(n+m) U*(n-m) exp(-i 2 theta m)
        # Here m plays the role of xi/2.
        # Sum is over integer m. So xi jumps by 2.
        
        # Let's implement this loop-free.
        # U_plus: shift U left by m
        # U_minus: shift U right by m
        
        # We can construct the correlation matrix R[n, m] = U(n+m) * U*(n-m)
        # Then FFT along m.
        
        # Pad field to handle boundaries (zero padding)
        pad_size = N // 2
        padded_field = torch.nn.functional.pad(field, (pad_size, pad_size))
        
        # Create grid for n (original domain) and m (shift)
        # n goes from 0 to N-1 (mapped to pad_size to pad_size+N-1 in padded)
        # m goes from -N/2 to N/2
        
        m = torch.arange(-N//2, N//2, device=self.device) # Length N
        n_range = torch.arange(N, device=self.device) + pad_size
        
        # Broadcast
        # indices[n, m]
        idx_plus = n_range.unsqueeze(1) + m.unsqueeze(0) # [N, N]
        idx_minus = n_range.unsqueeze(1) - m.unsqueeze(0) # [N, N]
        
        # Gather values
        u_plus = padded_field[idx_plus]
        u_minus = torch.conj(padded_field[idx_minus])
        
        # Autocorrelation Matrix
        R = u_plus * u_minus # [N, N]
        
        # FFT along m dimension (dim 1)
        # Scale factor 2 is standard convention for DWDF
        W = 2 * fft.fftshift(fft.fft(R, dim=1), dim=1).real
        
        # Note on K-axis scaling for Discrete WDF:
        # The period in frequency is pi (not 2pi) due to the 2m step.
        # Effectively, the computed spectrum is over the range [-pi, pi] for theta.
        # So k_axis computed earlier is correct relative to the sample spacing.
        
        return W, x_axis, k_axis

    def sample_rays_from_wigner(self, W: torch.Tensor, x_axis: torch.Tensor, k_axis: torch.Tensor, num_rays: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate Monte Carlo rays from the Wigner distribution.
        
        Args:
            W: [Nx, Nk] Wigner density
            x_axis: [Nx] spatial coords
            k_axis: [Nk] momentum coords
            num_rays: Number of rays to sample
            
        Returns:
            ray_origins: [num_rays] x positions
            ray_directions: [num_rays] k values (angles)
        """
        # Wigner function can be negative!
        # This represents non-classical interference.
        # For ray sampling, we typically sample from the absolute value |W| 
        # or the positive part W+. 
        # Using W+ is a common approximation (smoothing out interference).
        # Using |W| treats destructive interference as "energy" which is wrong for conservation,
        # but useful for finding "where rays might be".
        
        # Best approach for "Ray Probability": Clamp to 0.
        # Negative regions are "borrowed" energy that cancels out.
        # We can't emit "negative rays".
        
        probs = torch.clamp(W, min=0.0)
        
        # Normalize to PDF
        total_prob = probs.sum()
        if total_prob == 0:
            return torch.zeros(num_rays, device=self.device), torch.zeros(num_rays, device=self.device)
            
        probs = probs / total_prob
        
        # Flatten for sampling
        flat_probs = probs.view(-1)
        indices = torch.multinomial(flat_probs, num_rays, replacement=True)
        
        # Unravel indices
        Nk = W.shape[1]
        x_indices = indices // Nk
        k_indices = indices % Nk
        
        # Lookup real values
        origins = x_axis[x_indices]
        directions = k_axis[k_indices]
        
        # Add sub-pixel jitter?
        # dx = x_axis[1] - x_axis[0]
        # dk = k_axis[1] - k_axis[0]
        # origins += (torch.rand_like(origins) - 0.5) * dx
        # directions += (torch.rand_like(directions) - 0.5) * dk
        
        return origins, directions

