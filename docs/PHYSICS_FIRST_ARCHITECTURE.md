# Physics-First Architecture for HegriVRU

**Correct Component Flow Matching Physical Light Propagation**

Version: 1.0  
Date: November 24, 2025  
Status: Architectural Specification

---

## **Table of Contents**

1. [Executive Summary](#1-executive-summary)
2. [The Fundamental Separation](#2-the-fundamental-separation)
3. [Component Architecture](#3-component-architecture)
4. [Physical Light Flow Diagram](#4-physical-light-flow-diagram)
5. [Implementation Audit](#5-implementation-audit)
6. [Required Components](#6-required-components)
7. [Rebuild Roadmap](#7-rebuild-roadmap)

---

## **1. Executive Summary**

### **The Core Principle**

> **HegriVRU renders images by querying a neural approximation (H_θ) of a physics oracle (ℛ). The physics oracle provides EXACT ground truth during training, then is permanently deleted. Runtime uses ONLY the neural hologram with zero physics computation.**

### **Why Previous Implementation Failed**

The "Phase A" implementation attempted to:
1. Train neural network directly on manifold samples
2. Learn routing function without querying physics
3. Skip the oracle layer entirely

**This violates Theorem 4.1:** "Let ℛ be a physics oracle... Let H_θ be trained on oracle data."

### **What Must Be Built**

```
TRAINING PHASE (Physics Oracle Active)
┌───────────────────────────────────────────────────────────────┐
│                                                               │
│  IPrimitiveAnchor (Contract-Compliant Primitives)            │
│         ↓                                                     │
│  IPhysicsOracle (Analytic Snell or Maxwell FDTD)             │
│         ↓                                                     │
│  Contribution Manifold Discovery (M^ε via reverse cones)     │
│         ↓                                                     │
│  Training Dataset Generation (Query oracle on M^ε)           │
│         ↓                                                     │
│  Neural Hologram Training (H_θ ← ℛ with anchor constraint)   │
│         ↓                                                     │
│  Oracle Retirement Validation (PSNR > 50dB)                  │
│         ↓                                                     │
│  DELETE PHYSICS ORACLE (del oracle)                          │
│                                                               │
└───────────────────────────────────────────────────────────────┘

RUNTIME PHASE (Physics-Free)
┌───────────────────────────────────────────────────────────────┐
│                                                               │
│  Plenoptic Query: L(x,ω) = H_θ(x,ω)                          │
│  - Pure neural inference (matrix multiply only)              │
│  - No Snell's law, no Jacobian, no FDTD                      │
│  - Deterministic, O(1) per pixel                             │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

---

## **2. The Fundamental Separation**

### **2.1 Training-Time vs Runtime**

| Phase | Active Components | Purpose | Output |
|-------|------------------|---------|--------|
| **Training** | Physics Oracle ℛ | Provide exact ground truth | Training dataset T |
| | Primitive Contract | Enforce invariants I₁-I₆ | Conservative bounds |
| | Manifold Discovery | Find M^ε sparsely | Sample locations |
| | Neural Hologram H_θ | Learn ℛ approximation | Trained weights |
| **Runtime** | Neural Hologram H_θ ONLY | Query learned routing | Pixel radiances |

### **2.2 The Physics Oracle (ℛ)**

**Definition:** A computational system that answers the question:

> "Given light at position **x** traveling in direction **ω** with wavelength **λ**, what direction **ω'** does it exit, and what is the angular divergence **δθ**?"

**Implementations:**

1. **Analytic Oracle** (Fast, Exact for Simple Materials)
   - Quadratic ray-primitive intersection
   - Snell's law refraction: `ω' = η·ω + (η·cos_i - cos_t)·n`
   - Jacobian: `δθ = |n₁·cos_i / n₂·cos_t|`
   - Cost: ~10 μs per query

2. **Maxwell FDTD Oracle** (Slow, Exact for Complex Materials)
   - Full electromagnetic wave solver
   - Drude dispersion, plasmonic resonance
   - Extract routing from Poynting vector S = E × H
   - Cost: ~500 ms per query

**Critical:** Oracle is used ONLY during training to generate dataset T = {(x,ω,λ) → (ω',δθ,n)}.

### **2.3 The Neural Hologram (H_θ)**

**Definition:** A learned function that approximates the physics oracle:

$$H_\theta(x, \omega, \lambda) \approx \mathcal{R}(x, \omega, \lambda)$$

**Architecture (2D):**
- Input: `(x, y, θ_in, λ)` ∈ ℝ⁴
- Hidden: 2-3 SIREN layers (`sin(ω₀·x)` activation)
- Output: `(θ_out, δθ)` ∈ ℝ²

**Training Loss:**
```python
L = L_MSE + λ₁·L_anchor + λ₂·L_eikonal

L_MSE = ∫ ||H_θ - ℛ||² ρ_i dμ  # Importance-weighted reconstruction
L_anchor = ∫ max(0, δθ_ℛ - δθ_H)² dμ  # Conservative constraint (I₄)
L_eikonal = ∫ (||∇H|| - 1)² dμ  # Wavefront consistency (optional)
```

**Post-Training:** Oracle ℛ is deleted. Runtime queries H_θ only.

---

## **3. Component Architecture**

### **3.1 Layer 1: IPrimitiveAnchor (Contract)**

**Purpose:** Enforce the 6 Covenant invariants that anchor neural approximations in physics.

**Interface:**
```python
from abc import ABC, abstractmethod
import torch

class IPrimitiveAnchor(ABC):
    """
    Every primitive MUST implement this contract.
    The Covenant ensures neural approximations remain physics-compliant.
    """
    
    @abstractmethod
    def get_spatial_bound(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Invariant I₁: Return AABB (min, max) bounding box.
        Conservative: All non-zero density must be inside AABB.
        """
        pass
    
    @abstractmethod
    def get_frequency_bound(self) -> float:
        """
        Invariant I₂: Return max ||∇Φ|| (Lipschitz constant).
        Purpose: Nyquist sampling rate = 2·f_max
        """
        pass
    
    @abstractmethod
    def query_routing_analytic(self, x: torch.Tensor, omega: torch.Tensor, 
                               wavelength: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Invariant I₃: Provide deterministic optical routing.
        
        Returns:
            omega_out: [N, 3] - Refracted/transmitted direction
            delta_omega: [N, 1] - Angular divergence (Jacobian)
            normal: [N, 3] - Surface normal
        
        If routing has discontinuities (facets, edges), must signal explicitly.
        """
        pass
    
    @abstractmethod
    def get_conservative_divergence_bound(self, region: torch.Tensor) -> float:
        """
        Invariant I₄: Return max(δθ) over spatial region.
        
        Conservative Anchor: Neural approximation must satisfy
        δθ_neural(x) ≥ δθ_exact(x) for all x.
        
        This prevents under-sampling and aliasing.
        """
        pass
    
    @abstractmethod
    def get_material_lipschitz(self) -> float:
        """
        Invariant I₅: Return max ||∇n|| (refractive index gradient).
        
        For homogeneous materials: return 0.0
        For GRIN: return max spatial frequency of n(x)
        """
        pass
    
    @abstractmethod
    def validate_bounded_divergence(self) -> bool:
        """
        Invariant I₆: Verify δθ(x) < ∞ almost everywhere.
        
        Singularities (cusps, vertices) must be flagged and handled.
        """
        pass
```

**Example Implementation (2D Circle):**
```python
class AnalyticCircle2D(IPrimitiveAnchor):
    def __init__(self, center: torch.Tensor, radius: float, ior: float):
        self.center = center
        self.radius = radius
        self.ior = ior
    
    def get_spatial_bound(self):
        return (
            self.center - self.radius,
            self.center + self.radius
        )
    
    def get_frequency_bound(self):
        return 1.0  # ||∇Φ|| = 1 for SDF
    
    def query_routing_analytic(self, x, omega, wavelength):
        # 1. Ray-circle intersection (quadratic formula)
        oc = x - self.center
        a = torch.sum(omega**2, dim=-1, keepdim=True)
        b = 2.0 * torch.sum(oc * omega, dim=-1, keepdim=True)
        c = torch.sum(oc**2, dim=-1, keepdim=True) - self.radius**2
        
        disc = b**2 - 4*a*c
        t = (-b - torch.sqrt(torch.clamp(disc, min=0))) / (2*a)
        
        # 2. Surface normal
        hit_point = x + t * omega
        normal = (hit_point - self.center) / self.radius
        
        # 3. Snell's law
        n1, n2 = 1.0, self.ior
        cos_i = -torch.sum(omega * normal, dim=-1, keepdim=True)
        eta = n1 / n2
        
        cos_t = torch.sqrt(1 - eta**2 * (1 - cos_i**2))
        omega_out = eta * omega + (eta * cos_i - cos_t) * normal
        
        # 4. Jacobian (angular divergence)
        delta_omega = torch.abs((n1 * cos_i) / (n2 * cos_t))
        
        return omega_out, delta_omega, normal
    
    def get_conservative_divergence_bound(self, region):
        # For sphere: max divergence at grazing incidence
        return (self.ior / 0.1)  # Conservative (cos_t → 0)
    
    def get_material_lipschitz(self):
        return 0.0  # Homogeneous
    
    def validate_bounded_divergence(self):
        return True  # Circle has no cusps
```

### **3.2 Layer 2: IPhysicsOracle (Ground Truth Provider)**

**Purpose:** Abstract interface for physics solvers (analytic or numerical).

**Interface:**
```python
from dataclasses import dataclass

@dataclass
class OracleQuery:
    positions: torch.Tensor      # [N, d] - d=2 for 2D, d=3 for 3D
    directions: torch.Tensor     # [N, d]
    wavelengths: torch.Tensor    # [N, K] - K spectral bands

@dataclass
class OracleResponse:
    next_direction: torch.Tensor      # [N, d]
    delta_omega: torch.Tensor         # [N, 1] - Angular divergence
    surface_normal: torch.Tensor      # [N, d]
    refractive_index: torch.Tensor    # [N, K]
    geometric_depth: torch.Tensor     # [N, 1]
    hit_mask: torch.Tensor            # [N, 1] - Bool

class IPhysicsOracle(ABC):
    """
    Training-time physics solver.
    Provides exact ground truth for neural hologram training.
    """
    
    @abstractmethod
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        """
        Return exact optical routing for given wave packets.
        
        This is the 'ℛ' function from Theorem 4.1.
        """
        pass
    
    @abstractmethod
    def get_computational_cost(self) -> float:
        """
        Return average query time in seconds.
        
        Used to decide:
        - < 1ms: On-the-fly queries during training
        - > 10ms: Pre-compute training dataset offline
        """
        pass
```

**Implementations:**

1. **AnalyticSnellOracle** (wraps IPrimitiveAnchor)
```python
class AnalyticSnellOracle(IPhysicsOracle):
    def __init__(self, primitive: IPrimitiveAnchor):
        self.primitive = primitive
    
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        omega_out, delta_omega, normal = self.primitive.query_routing_analytic(
            query.positions, query.directions, query.wavelengths
        )
        
        return OracleResponse(
            next_direction=omega_out,
            delta_omega=delta_omega,
            surface_normal=normal,
            # ... fill other fields
        )
    
    def get_computational_cost(self):
        return 1e-5  # 10 microseconds
```

2. **MaxwellFDTDOracle** (full wave solver)
```python
class MaxwellFDTDOracle(IPhysicsOracle):
    def __init__(self, grid_res: float, material: DrudeMaterial):
        self.solver = ADEFDTDSolver(...)
    
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        # Run FDTD simulation
        # Extract routing from Poynting vector
        # ...
        return response
    
    def get_computational_cost(self):
        return 0.5  # 500 milliseconds
```

### **3.3 Layer 3: Contribution Manifold Discovery**

**Purpose:** Find sparse subset M^ε of spacetime that contributes to image.

**Algorithm (Reverse Cone-Tracing):**
```python
def discover_contribution_manifold(
    oracle: IPhysicsOracle,
    retinal_segment: Tuple[float, float],  # 2D: (x_min, x_max)
    focal_direction: torch.Tensor,         # [2] - Look direction
    epsilon: float = 0.01                  # Angular precision
) -> torch.Tensor:
    """
    Phase 1: Discover M^ε via backward ray tracing from sensor.
    
    Implements Theorem 2.1: Contribution Manifold Discovery
    
    Returns:
        manifold: [M, 6] - (x, y, θ_in, λ, importance, oracle_id)
        where M = O(ε⁻²) in 2D, O(ε⁻²) in 3D
    """
    # 1. Sample retinal sensor
    N_retina = int((retinal_segment[1] - retinal_segment[0]) / (epsilon / 2))
    retinal_x = torch.linspace(retinal_segment[0], retinal_segment[1], N_retina)
    
    # 2. Cast backward cones with angular spread ε
    N_angular = int(2 * np.pi / (epsilon**2))
    angles = torch.linspace(0, 2*np.pi, N_angular)
    
    # 3. Query oracle for intersections
    manifold_samples = []
    for x_retinal in retinal_x:
        for angle in angles:
            direction = torch.tensor([torch.cos(angle), torch.sin(angle)])
            origin = torch.tensor([x_retinal, 0.0])
            
            query = OracleQuery(
                positions=origin.unsqueeze(0),
                directions=direction.unsqueeze(0),
                wavelengths=torch.tensor([[0.5]])  # Monochrome for structure
            )
            
            response = oracle.query_routing(query)
            
            if response.hit_mask[0]:
                manifold_samples.append({
                    'position': response.positions[0],
                    'angle': angle,
                    'delta_omega': response.delta_omega[0],
                    'wavelength': 0.5
                })
    
    # 4. Validate sparsity
    manifold = torch.stack([torch.cat([s['position'], torch.tensor([s['angle'], s['wavelength']])]) 
                           for s in manifold_samples])
    
    sparsity = len(manifold) / (N_retina * N_angular)
    print(f"Manifold sparsity: {sparsity:.4f} (expected O(ε) ~ {epsilon})")
    
    return manifold
```

### **3.4 Layer 4: Training Dataset Generation**

**Purpose:** Query oracle on M^ε to generate ground truth targets.

```python
def generate_training_dataset(
    oracle: IPhysicsOracle,
    manifold: torch.Tensor,
    use_importance_sampling: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Phase 2: Query oracle on contribution manifold to generate T.
    
    Returns training dataset T = {inputs, targets, importance_weights}
    """
    # 1. Compute importance density ρ = δΩ × δP
    queries = OracleQuery(
        positions=manifold[:, :2],
        directions=spherical_to_cartesian(manifold[:, 2:3]),
        wavelengths=manifold[:, 3:4]
    )
    
    responses = oracle.query_routing(queries)
    
    # 2. Importance sampling (Theorem 3.1)
    if use_importance_sampling:
        delta_omega = responses.delta_omega
        delta_p = compute_spatial_lipschitz(manifold[:, :2])
        
        importance = delta_omega * delta_p
        importance = importance / importance.sum()
        
        # Stratified sampling
        N_samples = int((2 * np.pi / epsilon) * np.log(1 / epsilon))
        indices = torch.multinomial(importance, N_samples, replacement=True)
        
        dataset = {
            'inputs': manifold[indices],
            'targets': torch.cat([
                responses.next_direction[indices],
                responses.delta_omega[indices]
            ], dim=-1),
            'importance': importance[indices]
        }
    else:
        dataset = {
            'inputs': manifold,
            'targets': torch.cat([
                responses.next_direction,
                responses.delta_omega
            ], dim=-1),
            'importance': torch.ones(len(manifold))
        }
    
    return dataset
```

### **3.5 Layer 5: Neural Hologram Training**

**Purpose:** Train H_θ to approximate oracle ℛ with conservative anchor.

```python
class LightNeuralHologram(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=64, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        
        self.net = nn.Sequential(
            SIRENLayer(in_dim, hidden_dim, omega_0, is_first=True),
            SIRENLayer(hidden_dim, hidden_dim, omega_0),
            SIRENLayer(hidden_dim, hidden_dim, omega_0),
            nn.Linear(hidden_dim, 3)  # [θ_out, δθ, confidence]
        )
        self.softplus = nn.Softplus()
    
    def forward(self, x, theta_in, wavelength):
        inp = torch.cat([x, theta_in, wavelength], dim=-1)
        out = self.net(inp)
        return {
            'theta_out': out[:, 0:1],
            'delta_theta': self.softplus(out[:, 1:2]),  # Enforce ≥0
            'confidence': torch.sigmoid(out[:, 2:3])
        }

def train_hologram(
    hologram: LightNeuralHologram,
    dataset: Dict[str, torch.Tensor],
    oracle: IPhysicsOracle,  # For validation only
    epochs: int = 1000,
    lambda_anchor: float = 0.1
):
    optimizer = torch.optim.Adam(hologram.parameters(), lr=1e-3)
    
    for epoch in range(epochs):
        # Sample batch
        batch_idx = torch.randint(0, len(dataset['inputs']), (256,))
        inputs = dataset['inputs'][batch_idx]
        targets = dataset['targets'][batch_idx]
        importance = dataset['importance'][batch_idx]
        
        # Forward pass
        pred = hologram(inputs[:, :2], inputs[:, 2:3], inputs[:, 3:4])
        
        # Importance-weighted MSE
        loss_mse = (
            ((pred['theta_out'] - targets[:, 0:1])**2) * importance
        ).mean()
        
        # Conservative anchor (Invariant I₄)
        anchor_violation = torch.relu(targets[:, 1:2] - pred['delta_theta'])
        loss_anchor = (anchor_violation**2).mean()
        
        # Total loss
        loss = loss_mse + lambda_anchor * loss_anchor
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: L={loss.item():.6f}")
    
    return hologram
```

### **3.6 Layer 6: Oracle Retirement**

**Purpose:** Validate H_θ matches oracle, then delete oracle.

```python
def retire_oracle(
    hologram: LightNeuralHologram,
    oracle: IPhysicsOracle,
    test_manifold: torch.Tensor,
    min_psnr: float = 50.0
) -> bool:
    # Test accuracy
    query = OracleQuery(...)
    gt = oracle.query_routing(query)
    pred = hologram(...)
    
    psnr = compute_psnr(pred, gt)
    
    if psnr > min_psnr:
        del oracle  # PERMANENT DELETION
        print("✓ Oracle retired - runtime will use H_θ only")
        return True
    else:
        print("✗ Oracle retirement failed - continue training")
        return False
```

---

## **4. Physical Light Flow Diagram**

```
TRAINING PHASE
══════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────┐
│ SCENE DEFINITION                                                │
├─────────────────────────────────────────────────────────────────┤
│ • IPrimitiveAnchor implementations (Circle, Sphere, Box)        │
│ • Material properties (n, σ_a, σ_s, P)                          │
│ • CSG composition (Union, Subtract, Intersect)                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ PHYSICS ORACLE SELECTION                                        │
├─────────────────────────────────────────────────────────────────┤
│ IF homogeneous → AnalyticSnellOracle                            │
│ IF dispersive → MaxwellFDTDOracle                               │
│                                                                 │
│ Oracle wraps primitives, provides exact ℛ(x,ω,λ)                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ CONTRIBUTION MANIFOLD DISCOVERY (Theorem 2.1)                   │
├─────────────────────────────────────────────────────────────────┤
│ 1. Reverse cone-trace from retinal sensor Σ                     │
│ 2. Cast rays with angular spread ε                              │
│ 3. Query oracle for intersections                               │
│ 4. Accumulate M^ε = {(x,ω,λ) : visible from Σ}                  │
│ 5. Validate sparsity: μ(M^ε) = O(ε⁻²) in 3D                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ IMPORTANCE SAMPLING (Theorem 3.1)                               │
├─────────────────────────────────────────────────────────────────┤
│ 1. Query oracle on M^ε to get (ω', δΩ, n)                       │
│ 2. Compute importance ρ = δΩ × δP                               │
│ 3. Stratified sampling: N = O(ε⁻² log(1/ε))                     │
│ 4. Generate training dataset T = {(x,ω,λ) → (ω',δΩ)}            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ NEURAL HOLOGRAM TRAINING (Theorem 4.1)                          │
├─────────────────────────────────────────────────────────────────┤
│ Architecture: SIREN (sin(ω₀·x) activations)                     │
│ Loss: L_MSE + λ₁·L_anchor + λ₂·L_eikonal                        │
│                                                                 │
│ L_MSE: Importance-weighted ||H_θ - ℛ||²                         │
│ L_anchor: Conservative constraint δθ_H ≥ δθ_ℛ                   │
│                                                                 │
│ Train until PSNR > 50dB on held-out test set                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ ORACLE RETIREMENT VALIDATION                                    │
├─────────────────────────────────────────────────────────────────┤
│ 1. Test H_θ accuracy vs oracle ℛ                                │
│ 2. Verify conservative anchor constraint satisfied             │
│ 3. If PSNR > 50dB: DELETE ORACLE                                │
│ 4. Verify H_θ works without oracle access                       │
│                                                                 │
│ ✓ Physics oracle ℛ is now PERMANENTLY DELETED                   │
└─────────────────────────────────────────────────────────────────┘

RUNTIME PHASE (Physics-Free)
══════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────┐
│ PLENOPTIC QUERY                                                 │
├─────────────────────────────────────────────────────────────────┤
│ For each pixel (u,v):                                           │
│   1. Compute ray direction ω(u,v)                               │
│   2. Query hologram: L = H_θ(x_camera, ω, λ)                    │
│   3. NO physics computation (Snell, FDTD, etc.)                 │
│   4. Pure neural inference (matrix multiply)                    │
│                                                                 │
│ Result: Deterministic, O(1) per pixel, noise-free              │
└─────────────────────────────────────────────────────────────────┘
```

---

## **5. Implementation Audit**

### **5.1 What We Have (Existing Code)**

| Component | File | Status | Notes |
|-----------|------|--------|-------|
| **Primitives** | `manifold.py`, `poc.py` | ⚠️ Partial | Has circle/sphere, but missing IPrimitiveAnchor interface |
| **Analytic Routing** | `manifold.py` lines 120-175 | ✅ Good | Quadratic solve + Snell's law correct |
| **Jacobian** | `manifold.py` line 165 | ⚠️ Verify | Formula `δθ = |n₁·cos_i / n₂·cos_t|` needs validation |
| **FDTD Solver** | `physics/emwave_standalone.ipynb` | ✅ Exists | Full Maxwell solver for Drude materials |
| **Manifold Discovery** | `manifold.py` lines 430-500 | ❌ Wrong | Forward ray march, not reverse cone-trace |
| **Neural Hologram** | `poc.py` lines 234-280 | ⚠️ Partial | Has SIREN, but trains directly (no oracle query) |
| **Oracle Interface** | None | ❌ Missing | No IPhysicsOracle or IPrimitiveAnchor |

### **5.2 What's Missing**

**Critical Gaps:**

1. **IPrimitiveAnchor Contract** (not implemented)
   - No interface definition
   - Existing primitives don't implement 6 invariants
   - No conservative divergence bounds

2. **IPhysicsOracle Layer** (not implemented)
   - No abstract oracle interface
   - No AnalyticSnellOracle wrapper
   - No MaxwellFDTDOracle integration

3. **Correct Manifold Discovery** (not implemented)
   - Current version does forward ray march (volumetric rendering)
   - Need backward cone-trace from retina
   - No sparsity validation

4. **Training Dataset Generation** (not implemented)
   - No oracle querying step
   - Neural network trains on manifold directly
   - Missing importance weighting from oracle responses

5. **Oracle Retirement Protocol** (not implemented)
   - No validation before oracle deletion
   - No PSNR testing
   - No verification that H_θ works without oracle

---

## **6. Required Components**

### **6.1 Core Interfaces (Must Implement)**

```python
# File: HegriVRU/core/contracts.py

class IPrimitiveAnchor(ABC):
    """6 Covenant invariants"""
    pass

class IPhysicsOracle(ABC):
    """Training-time ground truth provider"""
    pass

@dataclass
class OracleQuery:
    """Standard input format"""
    pass

@dataclass
class OracleResponse:
    """Standard output format"""
    pass
```

### **6.2 Analytic Implementations (2D)**

```python
# File: HegriVRU/oracles/analytic_2d.py

class AnalyticCircle2D(IPrimitiveAnchor):
    """Contract-compliant circle with exact routing"""
    
    def query_routing_analytic(self, x, omega, wavelength):
        # Quadratic intersection + Snell + Jacobian
        pass

class AnalyticSnellOracle2D(IPhysicsOracle):
    """Wraps analytic primitives as oracle"""
    
    def query_routing(self, query: OracleQuery):
        return self.primitive.query_routing_analytic(...)
```

### **6.3 FDTD Integration (Complex Materials)**

```python
# File: HegriVRU/oracles/maxwell_fdtd.py

class MaxwellFDTDOracle(IPhysicsOracle):
    """Full wave solver for dispersive materials"""
    
    def query_routing(self, query: OracleQuery):
        # Run FDTD simulation
        # Extract routing from Poynting vector
        pass
```

### **6.4 Manifold Discovery (Correct Algorithm)**

```python
# File: HegriVRU/discovery/manifold.py

def discover_contribution_manifold_2d(
    oracle: IPhysicsOracle,
    retinal_segment: Tuple[float, float],
    epsilon: float
) -> torch.Tensor:
    """
    Reverse cone-trace from sensor (Theorem 2.1).
    Returns M^ε with validated sparsity.
    """
    pass
```

### **6.5 Training Pipeline**

```python
# File: HegriVRU/training/pipeline.py

def train_from_oracle(
    oracle: IPhysicsOracle,
    scene_config: Dict,
    hologram_arch: str = 'siren',
    epsilon: float = 0.01
) -> NeuralHologram:
    """
    Complete training pipeline:
    1. Discover M^ε
    2. Generate dataset T from oracle
    3. Train H_θ with conservative anchor
    4. Validate and retire oracle
    5. Return physics-free hologram
    """
    pass
```

---

## **7. Rebuild Roadmap**

### **Phase 1: Core Interfaces (Week 1)**

- [ ] Define `IPrimitiveAnchor` with 6 Covenant methods
- [ ] Define `IPhysicsOracle` with `query_routing()`
- [ ] Create `OracleQuery` and `OracleResponse` dataclasses
- [ ] Write validation tests for contract compliance

### **Phase 2: Analytic Oracle (Week 1-2)**

- [ ] Port existing circle routing to `AnalyticCircle2D(IPrimitiveAnchor)`
- [ ] Verify Jacobian formula against THEORY.md
- [ ] Implement `AnalyticSnellOracle2D(IPhysicsOracle)`
- [ ] Test oracle queries return correct (ω', δΩ, n)

### **Phase 3: Manifold Discovery (Week 2)**

- [ ] Rewrite `discover_manifold_2d()` as backward cone-trace
- [ ] Remove forward ray marching code
- [ ] Validate sparsity: μ(M^ε) = O(ε) in 2D
- [ ] Test with circle primitive

### **Phase 4: Training Dataset Generation (Week 2-3)**

- [ ] Implement `generate_training_dataset()` that queries oracle on M^ε
- [ ] Add importance sampling ρ = δΩ × δP
- [ ] Verify dataset contains oracle ground truth, not direct samples

### **Phase 5: Neural Hologram Training (Week 3)**

- [ ] Update training loop to use dataset from oracle
- [ ] Add conservative anchor loss (Invariant I₄)
- [ ] Train until PSNR > 50dB
- [ ] Create held-out test set

### **Phase 6: Oracle Retirement (Week 3)**

- [ ] Implement `retire_oracle()` validation protocol
- [ ] Test hologram works after `del oracle`
- [ ] Verify PSNR unchanged post-retirement

### **Phase 7: FDTD Integration (Week 4)**

- [ ] Wrap `emwave_standalone.ipynb` as `MaxwellFDTDOracle`
- [ ] Extract routing from E-field Poynting vector
- [ ] Pre-compute FDTD dataset for expensive materials
- [ ] Train hologram on gold nanoparticle (Drude dispersion)

### **Phase 8: 3D Scaling (Week 5-6)**

- [ ] 3D versions of all components (dimensional lift)
- [ ] AnalyticSphere3D, AnalyticBox3D
- [ ] Manifold discovery in 3D (μ(M^ε) = O(ε⁻²))
- [ ] TCNN HashGrid encoding for neural hologram

---

## **Success Criteria**

### **Architectural Compliance**

- [ ] All primitives implement IPrimitiveAnchor with 6 invariants
- [ ] Oracle layer exists and provides ground truth during training
- [ ] Neural hologram trained on oracle output, NOT direct samples
- [ ] Oracle successfully retired after validation
- [ ] Runtime uses ONLY neural hologram (zero physics)

### **Theoretical Validation**

- [ ] Theorem 1.1: Jacobian accuracy within numerical precision
- [ ] Theorem 2.1: Manifold sparsity = O(ε)
- [ ] Theorem 3.1: Importance sampling reduces variance vs uniform
- [ ] Theorem 4.1: PSNR(H_θ, ℛ) > 50dB
- [ ] Invariant I₄: Conservative anchor constraint satisfied

### **Physical Correctness**

- [ ] Light flow matches physical caustics (no neural hallucinations)
- [ ] Snell's law exact for analytic primitives
- [ ] Dispersion correct for FDTD materials
- [ ] Multi-bounce routing deterministic

---

## **Conclusion**

**The architecture must match the physics:**

```
Physical Light → Primitives → Oracle → Manifold → Neural Hologram → Query
```

**NOT:**

```
Primitives → Neural Network (direct learning)
```

**Next Step:** Implement Phase 1 (Core Interfaces) in `HegriVRU/core/contracts.py`

