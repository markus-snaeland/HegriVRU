"""
Dyadic Green's Function Solver
==============================

Implements the exact vector wave propagator for free space.
Calculates the electric field E(r) given a distribution of source currents J(r').

Formula:
    E(r) = i * omega * mu_0 * integral( G(r, r') . J(r') dV' )

    where G(r, r') is the Dyadic Green's Function:
    G(R) = (I + 1/k^2 * grad * grad) * (exp(ikR) / 4piR)
         = exp(ikR)/(4piR) * [ (1 + i/kR - 1/k^2R^2) * I + (-1 - 3i/kR + 3/k^2R^2) * R_hat * R_hat ]

    R = r - r'
    R_hat = R / |R|

References:
    - Jackson, J. D. Classical Electrodynamics.
    - Novotny, L., & Hecht, B. Principles of Nano-Optics.
"""

import torch
import numpy as np
from typing import Tuple, Optional

class DyadicGreensSolver:
    """
    Solver for vector wave propagation using the Dyadic Green's Function.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Constants (assuming vacuum/air for now)
        self.mu_0 = 4 * np.pi * 1e-7
        self.c = 299792458.0
        
    def free_space_kernel(self, R_vec: torch.Tensor, k: float) -> torch.Tensor:
        """
        Computes the free-space Dyadic Green's function tensor G(R).
        
        Args:
            R_vec: [..., 3] Displacement vector (r - r')
            k: Wavenumber (scalar)
            
        Returns:
            G: [..., 3, 3] Complex tensor representing the dyadic
        """
        # Distance R
        R = torch.norm(R_vec, dim=-1, keepdim=True) # [..., 1]
        
        # Avoid division by zero at self-interaction (R=0)
        # For R -> 0, the Green's function has a singularity.
        # We mask it or add epsilon.
        mask_zero = (R < 1e-9).squeeze(-1)
        R_safe = torch.where(mask_zero.unsqueeze(-1), torch.ones_like(R), R)
        
        # Unit vector R_hat
        R_hat = R_vec / R_safe # [..., 3]
        
        # Outer product R_hat * R_hat
        # [..., 3, 1] * [..., 1, 3] -> [..., 3, 3]
        RR = torch.matmul(R_hat.unsqueeze(-1), R_hat.unsqueeze(-2))
        
        # Identity tensor
        I = torch.eye(3, device=self.device, dtype=R_vec.dtype)
        # Expand to batch dimensions if necessary
        # If R_vec is [B, 3], I should be [1, 3, 3] broadcastable
        
        # Scalar terms
        # A = 1 + i/kR - 1/(kR)^2
        # B = -1 - 3i/kR + 3/(kR)^2
        
        kR = k * R_safe
        inv_kR = 1.0 / kR
        inv_kR2 = inv_kR ** 2
        
        # Complex scalar coefficients
        # We construct them carefully
        
        # Term 1: (1 - 1/k^2R^2) + i(1/kR)
        A_real = 1.0 - inv_kR2
        A_imag = inv_kR
        A = torch.complex(A_real, A_imag)
        
        # Term 2: (-1 + 3/k^2R^2) + i(-3/kR)
        B_real = -1.0 + 3.0 * inv_kR2
        B_imag = -3.0 * inv_kR
        B = torch.complex(B_real, B_imag)
        
        # Scalar Green's function part: exp(ikR) / 4piR
        phase = torch.exp(1j * kR)
        amplitude = 1.0 / (4 * np.pi * R_safe)
        scalar_G = amplitude * phase # [..., 1] (Complex)
        
        # Construct Dyadic
        # G_dyad = scalar_G * (A * I + B * RR)
        
        # Broadcast A and B to [..., 1, 1]
        A = A.unsqueeze(-1)
        B = B.unsqueeze(-1)
        scalar_G = scalar_G.unsqueeze(-1)
        
        # I is [3, 3], RR is [..., 3, 3]
        term_I = A * I
        term_RR = B * RR
        
        G = scalar_G * (term_I + term_RR)
        
        # Handle singularity (R=0)
        # Ideally, we integrate over the singularity volume, but for point sources we skip self-term
        # or set to zero if source and obs are distinct sets.
        if mask_zero.any():
            G[mask_zero] = 0.0
            
        return G

    def propagate(self, 
                  source_points: torch.Tensor, 
                  source_currents: torch.Tensor, 
                  obs_points: torch.Tensor, 
                  k: float,
                  chunk_size: int = 1024) -> torch.Tensor:
        """
        Propagate vector field from sources to observation points.
        
        E(r) = i * omega * mu_0 * Sum( G(r, r') . J(r') )
        
        Args:
            source_points: [N, 3] Source positions
            source_currents: [N, 3] Vector source currents J (Complex)
            obs_points: [M, 3] Observation positions
            k: Wavenumber
            chunk_size: Number of observation points to process at once
            
        Returns:
            E_field: [M, 3] Complex electric field vector at observation points
        """
        N = source_points.shape[0]
        M = obs_points.shape[0]
        
        # Pre-factor: i * omega * mu_0
        # omega = k * c
        omega = k * self.c
        prefactor = 1j * omega * self.mu_0
        
        E_field = torch.zeros((M, 3), dtype=torch.complex64, device=self.device)
        
        # Process observation points in chunks to save memory
        # Matrix size: [Chunk, N, 3, 3] can be large
        
        for i in range(0, M, chunk_size):
            end = min(i + chunk_size, M)
            
            # Chunk of observation points: [Chunk, 1, 3]
            r_obs = obs_points[i:end].unsqueeze(1)
            
            # Source points: [1, N, 3]
            r_src = source_points.unsqueeze(0)
            
            # Displacement R = r_obs - r_src
            # [Chunk, N, 3]
            R_vec = r_obs - r_src
            
            # Compute Dyadic Kernel G: [Chunk, N, 3, 3]
            G = self.free_space_kernel(R_vec, k)
            
            # Source currents J: [1, N, 3] -> [1, N, 3, 1] for matmul
            J = source_currents.unsqueeze(0).unsqueeze(-1)
            
            # Matrix multiplication: G . J
            # [Chunk, N, 3, 3] @ [1, N, 3, 1] -> [Chunk, N, 3, 1]
            # We broadcast J over the Chunk dimension
            GJ = torch.matmul(G, J)
            
            # Sum over sources (N)
            # [Chunk, N, 3, 1] -> [Chunk, 3, 1]
            integral = torch.sum(GJ, dim=1)
            
            # Apply prefactor and store
            E_chunk = prefactor * integral.squeeze(-1)
            E_field[i:end] = E_chunk
            
        return E_field
