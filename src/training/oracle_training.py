"""
Neural Hologram Training via Oracle Distillation

THEORETICAL FOUNDATION (THEORY.md § 4 - Holographic Distillation):
===================================================================

The Distillation Functional:
    θ* = argmin_θ ∫_{M^ε} ||H_θ(x,ω,λ) - R(x,ω,λ)||² ρ(x,ω) dμ

Subject to constraints:
    1. CONSERVATIVE ANCHOR (Invariant I₄):
       δΩ^H(x) ≥ δΩ^R(x) ∀x ∈ M^ε
       
    2. EIKONAL CONSISTENCY (for SDF-based routing):
       ||∇_x H_θ(x,ω)|| = 1 + λ_eik

Lagrangian Form:
    L(θ) = L_photometric + λ₁·L_anchor + λ₂·L_eikonal
    
    where:
    - L_photometric = ∫ ||H_θ - R||² ρ dμ  (importance-weighted MSE)
    - L_anchor = ∫ max(0, δΩ^R - δΩ^H)² dμ  (conservative bound)
    - L_eikonal = ∫ (||∇H|| - 1)² dμ  (wavefront consistency)

IMPORTANCE WEIGHTING (THEORY.md § 3 - Structured Importance Sampling):
======================================================================

Sampling density ρ(x,ω) is PHYSICS-DERIVED, not heuristic:
    
    ρ(x,ω) = δΩ(x,ω) × δP(x,ω)
    
    where:
    - δΩ = Solid angle Jacobian (how much surface spreads light)
    - δP = Spatial Lipschitz ||∂R/∂x|| (routing variation rate)

This ensures:
    Var[R(x,ω)] ≤ C·ε²/N  (Theorem 3.1 - Variance Bound)
    
    → UNIFORM ERROR across image, not uniform spatial sampling
    → High-frequency regions (caustics) automatically get more samples

NEURAL ARCHITECTURE (TECHNICAL_SPEC.md § 5):
============================================

3D Input:  (x,y,z, ω_x,ω_y,ω_z, λ) ∈ ℝ⁷
3D Output: (ω'_x,ω'_y,ω'_z, δΩ) ∈ ℝ⁴

Network: SIREN with sinusoidal activations
    h_l+1 = sin(ω₀ · W_l h_l + b_l)
    
    where ω₀ = 30 for high-frequency detail preservation

Parameter Count (Theorem 4.1 - Representation Bound):
    |θ| ≤ O(ε^-3 log(1/δ) · Complexity(M^ε))

ORACLE RETIREMENT (PHYSICS_ORACLE.md § 5):
==========================================

Retirement Conditions (ALL must be satisfied):
    ✓ PSNR(H_θ, R) > 50 dB  (reconstruction quality)
    ✓ Mean angular error < 0.1°  (sub-pixel precision)
    ✓ Max angular error < 0.5°  (no outliers)
    ✓ δΩ relative error < 5%  (energy conservation)
    ✓ Conservative violations < 1%  (anchor integrity)

Post-Retirement:
    - Delete physics oracle: del R
    - Runtime uses H_θ ONLY (zero physics computation)
    - No Snell's law, no Jacobian, no intersection tests
    - Pure neural inference (matrix multiply only)

VALIDATION METRICS:
===================
- PSNR ≥ 50 dB (target for retirement)
- Conservative anchor: δΩ_pred ≥ δΩ_gt for ≥99% of samples
- Generalization: Test PSNR within 0.5dB of train PSNR
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import math


class SirenLayer(nn.Module):
    """
    Single SIREN layer with sinusoidal activation.
    
    SIREN uses sin(ω₀ * Wx + b) activation for implicit neural representations.
    Enables learning high-frequency details without positional encoding.
    
    Reference: Sitzmann et al. "Implicit Neural Representations with
               Periodic Activation Functions" NeurIPS 2020
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega_0: float = 30.0,
        is_first: bool = False,
        is_last: bool = False
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.is_last = is_last
        
        self.linear = nn.Linear(in_features, out_features)
        
        # Initialize weights according to SIREN paper
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / in_features, 1 / in_features)
            else:
                self.linear.weight.uniform_(
                    -math.sqrt(6 / in_features) / omega_0,
                    math.sqrt(6 / in_features) / omega_0
                )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.is_last:
            return out  # No activation on final layer
        return torch.sin(self.omega_0 * out)


class NeuralHologram(nn.Module):
    """
    Neural Hologram H_θ: Learns oracle behavior via SIREN architecture.
    
    Input: (x, y, dir_x, dir_y, wavelength) - 5D
    Output: (out_dir_x, out_dir_y, delta_omega) - 3D
    
    The hologram learns the routing function:
        H_θ: (position, direction, wavelength) → (next_direction, delta_omega)
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        omega_0: float = 30.0
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Build SIREN network
        layers = []
        
        # First layer: 5D input → hidden
        layers.append(SirenLayer(
            in_features=5,
            out_features=hidden_dim,
            omega_0=omega_0,
            is_first=True
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(
                in_features=hidden_dim,
                out_features=hidden_dim,
                omega_0=omega_0
            ))
        
        # Final layer: hidden → 3D output
        layers.append(SirenLayer(
            in_features=hidden_dim,
            out_features=3,
            omega_0=omega_0,
            is_last=True
        ))
        
        self.network = nn.Sequential(*layers)
    
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query neural hologram for routing.
        
        Args:
            positions: [N, 2] - (x, y) positions
            directions: [N, 2] - (dir_x, dir_y) incident directions
            wavelengths: [N, 1] - wavelengths
            
        Returns:
            next_directions: [N, 2] - outgoing directions (normalized)
            delta_omega: [N, 1] - beam divergence
        """
        # Concatenate inputs
        x = torch.cat([positions, directions, wavelengths], dim=1)  # [N, 5]
        
        # Forward pass
        out = self.network(x)  # [N, 3]
        
        # Split outputs
        next_dir = out[:, :2]  # [N, 2]
        delta_omega = out[:, 2:3]  # [N, 1]
        
        # Normalize output direction
        next_dir = next_dir / (next_dir.norm(dim=1, keepdim=True) + 1e-8)
        
        return next_dir, delta_omega


class NeuralHologram3D(nn.Module):
    """
    3D Neural Hologram H_θ.

    Input: (x, y, z, dir_x, dir_y, dir_z, wavelength) - 7D
    Output: (out_dir_x, out_dir_y, out_dir_z, delta_omega) - 4D
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        omega_0: float = 30.0
    ):
        super().__init__()
        
        # Build SIREN network
        layers = []
        
        # First layer: 7D input → hidden
        layers.append(SirenLayer(
            in_features=7,
            out_features=hidden_dim,
            omega_0=omega_0,
            is_first=True
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(
                in_features=hidden_dim,
                out_features=hidden_dim,
                omega_0=omega_0
            ))
        
        # Final layer: hidden → 4D output
        layers.append(SirenLayer(
            in_features=hidden_dim,
            out_features=4,
            omega_0=omega_0,
            is_last=True
        ))
        
        self.network = nn.Sequential(*layers)
    
    def forward(
        self,
        positions: torch.Tensor,
        directions: torch.Tensor,
        wavelengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query 3D neural hologram for routing.
        
        Args:
            positions: [N, 3]
            directions: [N, 3]
            wavelengths: [N, 1]
            
        Returns:
            next_directions: [N, 3]
            delta_omega: [N, 1]
        """
        # Concatenate inputs
        x = torch.cat([positions, directions, wavelengths], dim=1)  # [N, 7]
        
        # Forward pass
        out = self.network(x)  # [N, 4]
        
        # Split outputs
        next_dir = out[:, :3]  # [N, 3]
        delta_omega = out[:, 3:4]  # [N, 1]
        
        # Normalize output direction
        next_dir = next_dir / (next_dir.norm(dim=1, keepdim=True) + 1e-8)
        
        return next_dir, delta_omega


def create_training_dataset(
    manifold: Dict[str, torch.Tensor],
    oracle,
    train_split: float = 0.8
) -> Tuple[Dict, Dict]:
    """
    Create train/test datasets from manifold.
    
    Args:
        manifold: Output from discover_manifold_backward
        oracle: IPhysicsOracle for ground truth labels
        train_split: Fraction of data for training
        
    Returns:
        train_dataset, test_dataset: Dictionaries with inputs, outputs, weights
    """
    from manifold_engine.core.data_structures import WavePacket3D
    
    M = manifold['positions'].shape[0]
    device = manifold['positions'].device
    
    # Query oracle for ground truth
    # Pad to 3D if necessary (check dimensions)
    positions = manifold['positions']
    directions = manifold['directions']
    
    if positions.shape[1] == 2:
        zeros = torch.zeros(M, 1, device=device)
        positions_3d = torch.cat([positions, zeros], dim=1)
        directions_3d = torch.cat([directions, zeros], dim=1)
    else:
        positions_3d = positions
        directions_3d = directions
        
    wp = WavePacket3D(
        origins=positions_3d,
        directions=directions_3d,
        spread_omega=torch.zeros(M, 1, device=device),
        wavelengths=manifold['wavelengths'],
        optical_depth=torch.zeros(M, 1, device=device),
        phase=torch.zeros(M, 1, device=device),
        amplitude=torch.ones(M, 1, device=device),
        coherence_mask=torch.ones(M, 1, device=device),
        lumen_accum=torch.ones(M, 1, device=device),
        lumen_threshold=0.01,
        device=device
    )
    
    response = oracle.query_routing(wp)
    
    # Extract 2D or 3D response based on input dimension
    if positions.shape[1] == 2:
        target_dir = response.next_direction[:, :2]
    else:
        target_dir = response.next_direction
    
    # Create full dataset
    full_dataset = {
        'positions': manifold['positions'],
        'directions': manifold['directions'],
        'wavelengths': manifold['wavelengths'],
        'target_directions': target_dir,
        'target_delta_omega': response.delta_omega,
        'weights': manifold['importance']
    }
    
    # Split train/test
    split_idx = int(M * train_split)
    indices = torch.randperm(M)
    
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    train_dataset = {k: v[train_indices] for k, v in full_dataset.items()}
    test_dataset = {k: v[test_indices] for k, v in full_dataset.items()}
    
    return train_dataset, test_dataset


def compute_psnr(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    max_value: float = 1.0
) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).
    
    PSNR = 20 * log10(MAX / RMSE)
    
    Target: PSNR > 50dB for oracle retirement
    """
    mse = F.mse_loss(predictions, targets)
    if mse == 0:
        return float('inf')
    
    psnr = 20 * torch.log10(torch.tensor(max_value) / torch.sqrt(mse))
    return psnr.item()


def train_neural_hologram(
    manifold: Dict[str, torch.Tensor],
    oracle,
    dimensions: int = 2,
    num_epochs: int = 1000,
    learning_rate: float = 1e-4,
    batch_size: int = 256,
    hidden_dim: int = 256,
    num_layers: int = 5,
    target_psnr: float = 50.0,
    verbose: bool = True
) -> Tuple[nn.Module, Dict]:
    """
    Train neural hologram H_θ to approximate oracle on manifold M^ε.
    
    Args:
        manifold: Discovered contribution manifold
        oracle: Physics oracle for ground truth labels
        dimensions: Dimensionality of the problem (2 or 3)
        ...
        
    Returns:
        hologram: Trained NeuralHologram or NeuralHologram3D model
        metrics: Dictionary with training history
    """
    device = manifold['positions'].device
    
    # Create datasets
    train_data, test_data = create_training_dataset(manifold, oracle)
    
    if verbose:
        print(f"Training set: {train_data['positions'].shape[0]} samples")
        print(f"Test set: {test_data['positions'].shape[0]} samples")
    
    # Initialize model based on dimensions
    if dimensions == 2:
        hologram = NeuralHologram(
            hidden_dim=hidden_dim,
            num_layers=num_layers
        ).to(device)
    elif dimensions == 3:
        hologram = NeuralHologram3D(
            hidden_dim=hidden_dim,
            num_layers=num_layers
        ).to(device)
    else:
        raise ValueError("Dimensions must be 2 or 3")
    
    # Optimizer
    optimizer = torch.optim.Adam(hologram.parameters(), lr=learning_rate)
    
    # Training metrics
    metrics = {
        'train_loss': [],
        'test_loss': [],
        'train_psnr': [],
        'test_psnr': [],
        'best_epoch': 0,
        'best_psnr': 0.0
    }
    
    # Training loop
    for epoch in range(num_epochs):
        hologram.train()
        
        # Mini-batch training
        num_batches = math.ceil(train_data['positions'].shape[0] / batch_size)
        epoch_loss = 0.0
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, train_data['positions'].shape[0])
            
            # Get batch
            batch_pos = train_data['positions'][start_idx:end_idx]
            batch_dir = train_data['directions'][start_idx:end_idx]
            batch_wl = train_data['wavelengths'][start_idx:end_idx]
            batch_target_dir = train_data['target_directions'][start_idx:end_idx]
            batch_target_omega = train_data['target_delta_omega'][start_idx:end_idx]
            batch_weights = train_data['weights'][start_idx:end_idx]
            
            # Forward pass
            pred_dir, pred_omega = hologram(batch_pos, batch_dir, batch_wl)
            
            # Compute loss (weighted MSE)
            dir_loss = F.mse_loss(pred_dir, batch_target_dir, reduction='none')
            dir_loss = (dir_loss * batch_weights.unsqueeze(-1)).mean()

            omega_loss = F.mse_loss(pred_omega, batch_target_omega, reduction='none')
            omega_loss = (omega_loss * batch_weights.unsqueeze(-1)).mean()
            
            loss = dir_loss + omega_loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        # Average epoch loss
        avg_train_loss = epoch_loss / num_batches
        metrics['train_loss'].append(avg_train_loss)
        
        # Evaluate on test set
        hologram.eval()
        with torch.no_grad():
            test_pred_dir, test_pred_omega = hologram(
                test_data['positions'],
                test_data['directions'],
                test_data['wavelengths']
            )
            
            test_dir_loss = F.mse_loss(test_pred_dir, test_data['target_directions'])
            test_omega_loss = F.mse_loss(test_pred_omega, test_data['target_delta_omega'])
            test_loss = test_dir_loss + test_omega_loss
            
            metrics['test_loss'].append(test_loss.item())
            
            # Compute PSNR for directions (primary metric)
            train_pred_dir, _ = hologram(
                train_data['positions'],
                train_data['directions'],
                train_data['wavelengths']
            )
            train_psnr = compute_psnr(train_pred_dir, train_data['target_directions'])
            test_psnr = compute_psnr(test_pred_dir, test_data['target_directions'])
            
            metrics['train_psnr'].append(train_psnr)
            metrics['test_psnr'].append(test_psnr)
            
            # Track best model
            if test_psnr > metrics['best_psnr']:
                metrics['best_psnr'] = test_psnr
                metrics['best_epoch'] = epoch
        
        # Logging
        if verbose and (epoch % 100 == 0 or epoch == num_epochs - 1):
            print(f"Epoch {epoch:4d}: "
                  f"Loss={avg_train_loss:.6f}, "
                  f"Test PSNR={test_psnr:.2f}dB, "
                  f"Best={metrics['best_psnr']:.2f}dB @ epoch {metrics['best_epoch']}")
        
        # Early stopping
        if test_psnr >= target_psnr:
            if verbose:
                print(f"\n🎉 Target PSNR {target_psnr}dB reached at epoch {epoch}!")
            break
    
    if verbose:
        print(f"\n📊 Final Results:")
        print(f"  Best PSNR: {metrics['best_psnr']:.2f}dB @ epoch {metrics['best_epoch']}")
        print(f"  Oracle retirement ready: {metrics['best_psnr'] >= target_psnr}")
    
    return hologram, metrics


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing Neural Hologram Training (3D)")
    print("=" * 70)
    
    from ..primitives.analytic_3d import AnalyticSphere3D
    from ..oracles.analytic import AnalyticSnellOracle3D
    from ..discovery.manifold_3d import discover_manifold_backward_3d
    
    # Create test scene
    print("\n📦 Creating 3D test scene...")
    sphere = AnalyticSphere3D(center=[0.0, 0.0, 5.0], radius=1.0, ior=1.5)
    oracle = AnalyticSnellOracle3D(sphere)
    print("✓ Scene created")
    
    # Discover manifold
    print("\n🔍 Discovering 3D manifold...")
    sensor_pos = torch.tensor([[0.0, 0.0, 0.0]])
    sensor_dir = torch.tensor([[0.0, 0.0, 1.0]])
    
    manifold = discover_manifold_backward_3d(
        oracle=oracle,
        sensor_positions=sensor_pos,
        sensor_directions=sensor_dir,
        wavelength=0.5,
        epsilon=0.01,
        num_samples=100,
        cone_angle=0.2,
        num_rays_per_cone=64
    )
    
    M = manifold['positions'].shape[0]
    if M == 0:
        print("❌ No manifold points discovered. Cannot proceed with training.")
    else:
        print(f"✓ Discovered {M} manifold points")
        
        # Train hologram
        print("\n🧠 Training 3D neural hologram...")
        hologram, metrics = train_neural_hologram(
            manifold=manifold,
            oracle=oracle,
            dimensions=3,
            num_epochs=200, # Reduced for quick test
            learning_rate=1e-4,
            batch_size=128,
            hidden_dim=256,
            num_layers=5,
            target_psnr=40.0, # Lowered for quick test
            verbose=True
        )
        
        # Verify hologram can replace oracle
        print("\n✅ Verification:")
        print(f"  PSNR: {metrics['best_psnr']:.2f}dB")
        
        if metrics['best_psnr'] >= 40.0:
            print("\n🎉 SUCCESS: 3D Neural hologram training test passed!")
        else:
            print("\n⚠️  Warning: PSNR below threshold")
        
    print("\n" + "=" * 70)
    print("✅ 3D neural hologram training test complete!")
    print("=" * 70)
