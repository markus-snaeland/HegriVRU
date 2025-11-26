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
    
    The Wigner Distribution serves as a map of "Throughput" or "Radiance".
    Values represent the energy density flowing through position x with momentum k.
    
    In the context of Backward Causality (Targeted Rendering):
    - We query W(x, k_out) to determine the probability/weight of light
      arriving from various directions k_in.
    
    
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

    def compute_wigner_2d(
        self, 
        field: torch.Tensor, 
        dx: float, 
        dy: float = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute WDF for a 2D field U(x, y).
        
        The 2D Wigner function is a 4D phase space: W(x, y, kx, ky)
        
        Args:
            field: [Ny, Nx] complex tensor U(x, y)
            dx: Spatial step size in x
            dy: Spatial step size in y (defaults to dx)
            
        Returns:
            W: [Ny, Nx, Nky, Nkx] real tensor W(x, y, kx, ky)
            x_axis: [Nx] spatial x coordinates
            y_axis: [Ny] spatial y coordinates
            kx_axis: [Nkx] spatial frequency x coordinates
            ky_axis: [Nky] spatial frequency y coordinates
        
        Note:
            For memory efficiency with large fields, consider using
            compute_wigner_2d_separable() which approximates the 2D WDF
            as a product of 1D WDFs.
        """
        if dy is None:
            dy = dx
            
        if field.device != self.device:
            field = field.to(self.device)
        
        Ny, Nx = field.shape
        
        # Spatial axes
        x_axis = (torch.arange(Nx, device=self.device) - Nx//2) * dx
        y_axis = (torch.arange(Ny, device=self.device) - Ny//2) * dy
        
        # Frequency axes
        freqs_x = fft.fftshift(fft.fftfreq(Nx, d=dx))
        freqs_y = fft.fftshift(fft.fftfreq(Ny, d=dy))
        kx_axis = 2 * np.pi * freqs_x
        ky_axis = 2 * np.pi * freqs_y
        
        # For 2D WDF, we need to compute:
        # W(x, y, kx, ky) = ∫∫ U(x + ξx/2, y + ξy/2) U*(x - ξx/2, y - ξy/2) 
        #                    × exp(-i(kx·ξx + ky·ξy)) dξx dξy
        #
        # This is a 4D output from 2D input - memory intensive!
        # We use the separable approximation for efficiency:
        # First compute R(x, y, ξx, ξy) then 2D FFT over (ξx, ξy)
        
        # Pad field for boundary handling
        pad_x = Nx // 2
        pad_y = Ny // 2
        padded_field = torch.nn.functional.pad(field, (pad_x, pad_x, pad_y, pad_y))
        
        # Create shift grids
        mx = torch.arange(-Nx//2, Nx//2, device=self.device)
        my = torch.arange(-Ny//2, Ny//2, device=self.device)
        
        # Output tensor [Ny, Nx, Ny, Nx] = [y, x, ky, kx]
        # This can be very large! For 256x256, this is 256^4 = 4GB at float32
        # We'll compute it but warn about memory
        
        # For reasonable sizes (< 128), compute full WDF
        # For larger, use sliced computation or separable approximation
        if Nx * Ny > 128 * 128:
            # Use separable approximation for large fields
            return self._compute_wigner_2d_separable(field, dx, dy)
        
        # Full 4D computation for small fields
        W = torch.zeros(Ny, Nx, Ny, Nx, device=self.device)
        
        n_x = torch.arange(Nx, device=self.device) + pad_x
        n_y = torch.arange(Ny, device=self.device) + pad_y
        
        # Build 4D autocorrelation tensor
        # R[y, x, my, mx] = U(y + my, x + mx) * U*(y - my, x - mx)
        for iy, y_idx in enumerate(n_y):
            for ix, x_idx in enumerate(n_x):
                # Indices for U(y + my, x + mx)
                idx_y_plus = y_idx + my  # [Ny]
                idx_x_plus = x_idx + mx  # [Nx]
                
                # Indices for U(y - my, x - mx)
                idx_y_minus = y_idx - my
                idx_x_minus = x_idx - mx
                
                # Get shifted field values
                u_plus = padded_field[idx_y_plus.unsqueeze(1), idx_x_plus.unsqueeze(0)]  # [Ny, Nx]
                u_minus = torch.conj(padded_field[idx_y_minus.unsqueeze(1), idx_x_minus.unsqueeze(0)])
                
                # Autocorrelation at this (x, y)
                R_xy = u_plus * u_minus  # [Ny, Nx]
                
                # 2D FFT to get W(x, y, kx, ky)
                W_xy = 4 * fft.fftshift(fft.fft2(R_xy)).real
                W[iy, ix, :, :] = W_xy
        
        return W, x_axis, y_axis, kx_axis, ky_axis
    
    def _compute_wigner_2d_separable(
        self,
        field: torch.Tensor,
        dx: float,
        dy: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Approximate 2D WDF using separable computation (memory efficient).
        
        Computes W(x, y, kx, ky) ≈ Wx(x, kx) × Wy(y, ky)
        where Wx and Wy are marginal 1D Wigner functions.
        
        This is exact for separable fields U(x, y) = Ux(x) × Uy(y)
        and a good approximation for many practical cases.
        """
        Ny, Nx = field.shape
        
        # Marginal in x (sum over y, then 1D WDF)
        field_x = field.sum(dim=0)  # [Nx]
        Wx, x_axis, kx_axis = self.compute_wigner_1d(field_x, dx)
        
        # Marginal in y (sum over x, then 1D WDF)
        field_y = field.sum(dim=1)  # [Ny]
        Wy, y_axis, ky_axis = self.compute_wigner_1d(field_y, dy)
        
        # Combine: W(x, y, kx, ky) ≈ Wx(x, kx) × Wy(y, ky)
        # Reshape for broadcasting: [1, Nx, 1, Nkx] × [Ny, 1, Nky, 1]
        Wx_4d = Wx.unsqueeze(0).unsqueeze(2)  # [1, Nx, 1, Nkx]
        Wy_4d = Wy.unsqueeze(1).unsqueeze(3)  # [Ny, 1, Nky, 1]
        
        # Normalize
        Wx_4d = Wx_4d / (Wx_4d.sum() + 1e-10)
        Wy_4d = Wy_4d / (Wy_4d.sum() + 1e-10)
        
        W = Wx_4d * Wy_4d  # [Ny, Nx, Nky, Nkx]
        
        # Normalize total
        W = W / (W.sum() + 1e-10) * (field.abs()**2).sum()
        
        return W, x_axis, y_axis, kx_axis, ky_axis
    
    def compute_wigner_2d_sliced(
        self,
        field: torch.Tensor,
        dx: float,
        dy: float = None,
        slice_axis: str = 'x',
        slice_index: int = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute 2D WDF slice along one spatial axis.
        
        Memory-efficient alternative to full 4D WDF.
        Returns W(x, kx) at a fixed y (or W(y, ky) at fixed x).
        
        Args:
            field: [Ny, Nx] complex tensor
            dx, dy: Spatial step sizes
            slice_axis: 'x' for W(x, kx) slice, 'y' for W(y, ky) slice
            slice_index: Index along the orthogonal axis (default: center)
            
        Returns:
            W: [N, N] Wigner slice
            pos_axis: Spatial axis
            k_axis: Frequency axis
        """
        if dy is None:
            dy = dx
            
        Ny, Nx = field.shape
        
        if slice_axis == 'x':
            idx = slice_index if slice_index is not None else Ny // 2
            field_slice = field[idx, :]  # [Nx]
            return self.compute_wigner_1d(field_slice, dx)
        else:
            idx = slice_index if slice_index is not None else Nx // 2
            field_slice = field[:, idx]  # [Ny]
            return self.compute_wigner_1d(field_slice, dy)

    def sample_rays_from_wigner_2d(
        self,
        W: torch.Tensor,
        x_axis: torch.Tensor,
        y_axis: torch.Tensor,
        kx_axis: torch.Tensor,
        ky_axis: torch.Tensor,
        num_rays: int,
        wavelength: float = 0.5e-6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate 3D ray samples from 2D Wigner distribution.
        
        Converts phase-space (x, y, kx, ky) samples to ray representation
        (origin, direction) for neural hologram training.
        
        Args:
            W: [Ny, Nx, Nky, Nkx] Wigner distribution
            x_axis, y_axis: Spatial coordinates
            kx_axis, ky_axis: Frequency coordinates
            num_rays: Number of rays to sample
            wavelength: Optical wavelength (for k to angle conversion)
            
        Returns:
            ray_origins: [num_rays, 3] (x, y, 0) positions
            ray_directions: [num_rays, 3] normalized direction vectors
        """
        # Clamp negative values (non-classical regions)
        probs = torch.clamp(W, min=0.0)
        
        # Normalize to PDF
        total_prob = probs.sum()
        if total_prob == 0:
            zeros = torch.zeros(num_rays, 3, device=self.device)
            return zeros, zeros + torch.tensor([0, 0, 1], device=self.device)
        
        probs = probs / total_prob
        
        # Flatten for multinomial sampling
        flat_probs = probs.view(-1)
        indices = torch.multinomial(flat_probs, num_rays, replacement=True)
        
        # Unravel 4D indices: [Ny, Nx, Nky, Nkx]
        Ny, Nx, Nky, Nkx = W.shape
        
        y_indices = indices // (Nx * Nky * Nkx)
        remainder = indices % (Nx * Nky * Nkx)
        x_indices = remainder // (Nky * Nkx)
        remainder = remainder % (Nky * Nkx)
        ky_indices = remainder // Nkx
        kx_indices = remainder % Nkx
        
        # Lookup coordinates
        x_samples = x_axis[x_indices]
        y_samples = y_axis[y_indices]
        kx_samples = kx_axis[kx_indices]
        ky_samples = ky_axis[ky_indices]
        
        # Convert (kx, ky) to direction angles
        # kx = k0 * sin(theta) * cos(phi)
        # ky = k0 * sin(theta) * sin(phi)
        # kz = k0 * cos(theta)
        # where k0 = 2*pi / wavelength
        
        k0 = 2 * np.pi / wavelength
        
        # Paraxial approximation: sin(theta) ≈ theta for small angles
        # theta_x ≈ kx / k0, theta_y ≈ ky / k0
        sin_theta_x = torch.clamp(kx_samples / k0, -0.99, 0.99)
        sin_theta_y = torch.clamp(ky_samples / k0, -0.99, 0.99)
        
        # Direction vector (paraxial)
        dir_x = sin_theta_x
        dir_y = sin_theta_y
        dir_z = torch.sqrt(torch.clamp(1 - dir_x**2 - dir_y**2, min=0.01))
        
        # Stack into ray format
        ray_origins = torch.stack([x_samples, y_samples, torch.zeros_like(x_samples)], dim=1)
        ray_directions = torch.stack([dir_x, dir_y, dir_z], dim=1)
        
        # Normalize directions
        ray_directions = ray_directions / (torch.norm(ray_directions, dim=1, keepdim=True) + 1e-8)
        
        return ray_origins, ray_directions

    def sample_rays_from_wigner_2d_separable(
        self,
        Wx: torch.Tensor,
        Wy: torch.Tensor,
        x_axis: torch.Tensor,
        y_axis: torch.Tensor,
        kx_axis: torch.Tensor,
        ky_axis: torch.Tensor,
        num_rays: int,
        wavelength: float = 0.5e-6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample rays from separable 2D Wigner (more memory efficient).
        
        Samples independently from Wx(x, kx) and Wy(y, ky).
        
        Args:
            Wx: [Nx, Nkx] Wigner in x
            Wy: [Ny, Nky] Wigner in y
            x_axis, y_axis, kx_axis, ky_axis: Coordinate axes
            num_rays: Number of rays to sample
            wavelength: Optical wavelength
            
        Returns:
            ray_origins: [num_rays, 3] positions
            ray_directions: [num_rays, 3] directions
        """
        # Sample from x marginal
        x_samples, kx_samples = self.sample_rays_from_wigner(Wx, x_axis, kx_axis, num_rays)
        
        # Sample from y marginal (independent)
        y_samples, ky_samples = self.sample_rays_from_wigner(Wy, y_axis, ky_axis, num_rays)
        
        # Convert to 3D rays
        k0 = 2 * np.pi / wavelength
        
        sin_theta_x = torch.clamp(kx_samples / k0, -0.99, 0.99)
        sin_theta_y = torch.clamp(ky_samples / k0, -0.99, 0.99)
        
        dir_x = sin_theta_x
        dir_y = sin_theta_y
        dir_z = torch.sqrt(torch.clamp(1 - dir_x**2 - dir_y**2, min=0.01))
        
        ray_origins = torch.stack([x_samples, y_samples, torch.zeros_like(x_samples)], dim=1)
        ray_directions = torch.stack([dir_x, dir_y, dir_z], dim=1)
        ray_directions = ray_directions / (torch.norm(ray_directions, dim=1, keepdim=True) + 1e-8)
        
        return ray_origins, ray_directions

