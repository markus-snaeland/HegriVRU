# Physics Oracle Specification

**Physics-as-Oracle Training Paradigm for HegriVRU**

Version: 1.0  
Date: November 24, 2025  
Status: Definitive Training Protocol

---

## **Table of Contents**

1. [Executive Summary](#1-executive-summary)
2. [Oracle Interface Specification](#2-oracle-interface-specification)
3. [Training Data Generation Protocol](#3-training-data-generation-protocol)
4. [Maxwell FDTD Solver Integration](#4-maxwell-fdtd-solver-integration)
5. [Oracle Retirement Validation](#5-oracle-retirement-validation)
6. [Cookbook Examples](#6-cookbook-examples)

---

## **1. Executive Summary**

### **Core Paradigm**

> **Physics solvers (Snell's law, Maxwell equations, FDTD) serve as TRAINING ORACLES ONLY. At runtime, HegriVRU uses pure neural inference with zero physics computation.**

### **Oracle Lifecycle**

```
┌─────────────────────────────────────────────────────────────┐
│ TRAINING PHASE (Oracle Active)                              │
├─────────────────────────────────────────────────────────────┤
│ 1. Configure physics solver (analytic Snell or FDTD)        │
│ 2. Query oracle for ground truth routing on manifold M^ε    │
│ 3. Generate training dataset T = {(x,ω,λ) → (ω',δΩ,n)}     │
│ 4. Train neural hologram H_θ to approximate oracle          │
│ 5. Validate: PSNR(H_θ, oracle) > 50 dB                      │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│ ORACLE RETIREMENT                                            │
├─────────────────────────────────────────────────────────────┤
│ 6. Delete physics oracle: del oracle                        │
│ 7. Validate H_θ works without oracle access                 │
│ 8. Verify PSNR unchanged (oracle no longer needed)          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│ RUNTIME PHASE (Physics-Free)                                │
├─────────────────────────────────────────────────────────────┤
│ 9. Query hologram: L(x,ω) = H_θ(x,ω)                        │
│ 10. NO physics computation (Snell, FDTD, Jacobian, etc.)    │
│ 11. Pure neural inference (matrix multiply only)            │
└─────────────────────────────────────────────────────────────┘
```

### **Key Benefits**

- ✅ **Training Accuracy**: Maxwell-level physics ensures ground truth quality
- ✅ **Runtime Performance**: Neural inference eliminates PDE solves
- ✅ **Deterministic Latency**: No adaptive sampling, no variance
- ✅ **Hardware Acceleration**: GPU/TPU neural ops, no physics libraries
- ✅ **Deployment Simplicity**: No physics dependencies at runtime

---

## **2. Oracle Interface Specification**

### **2.1 Abstract Oracle Interface**

All physics oracles (analytic or numerical) must implement:

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch

@dataclass
class OracleQuery:
    """Input to physics oracle."""
    positions: torch.Tensor      # [N, 3] - Spatial coordinates
    directions: torch.Tensor     # [N, 3] - Incident wave directions
    wavelengths: torch.Tensor    # [N, K] - Spectral bands
    time: Optional[torch.Tensor] = None  # [N, 1] - For time-varying media

@dataclass
class OracleResponse:
    """Ground truth output from physics oracle."""
    next_direction: torch.Tensor      # [N, 3] - Refracted/transmitted direction
    delta_omega: torch.Tensor         # [N, 1] - Angular divergence (Jacobian)
    surface_normal: torch.Tensor      # [N, 3] - Interface normal
    refractive_index: torch.Tensor    # [N, K] - Spectral n(λ)
    geometric_depth: torch.Tensor     # [N, 1] - Distance to exit
    hit_mask: torch.Tensor            # [N, 1] - Boolean (intersection occurred)

class IPhysicsOracle(ABC):
    """
    Training-time physics solver interface.
    Implementations: AnalyticSnellOracle, MaxwellFDTDOracle.
    """
    
    @abstractmethod
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        """
        Provide ground truth optical routing for training data generation.
        
        This method is called ONLY during training to generate datasets.
        Runtime queries use the trained neural hologram instead.
        """
        pass
    
    @abstractmethod
    def get_computational_cost(self) -> float:
        """
        Return average query time in seconds.
        Used to decide between on-the-fly vs pre-computed training data.
        """
        pass
```

### **2.2 Analytic Oracle (Fast Path)**

For simple homogeneous materials, use analytic Snell's law:

```python
class AnalyticSnellOracle(IPhysicsOracle):
    """
    Fast analytic oracle for refractive primitives.
    Suitable for: Glass, water, diamond (constant n).
    """
    
    def __init__(self, primitive: IPrimitiveAnchor, n_inside: float):
        self.primitive = primitive
        self.n = n_inside
    
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        # 1. Ray-primitive intersection (quadratic for sphere, etc.)
        t, normal, hit = self.primitive.intersect(
            query.positions, 
            query.directions
        )
        
        # 2. Snell's law refraction
        cos_i = -torch.sum(query.directions * normal, dim=-1, keepdim=True)
        eta = 1.0 / self.n
        sin_t = eta * torch.sqrt(1 - cos_i**2)
        
        # 3. Jacobian (angular divergence)
        delta_omega = (cos_i / torch.sqrt(1 - sin_t**2))**2 * eta**2
        
        # 4. Refracted direction (Rodrigues formula)
        next_dir = eta * query.directions + (eta * cos_i - torch.sqrt(1 - sin_t**2)) * normal
        
        return OracleResponse(
            next_direction=next_dir,
            delta_omega=delta_omega,
            surface_normal=normal,
            refractive_index=torch.full_like(query.wavelengths, self.n),
            geometric_depth=t,
            hit_mask=hit
        )
    
    def get_computational_cost(self) -> float:
        return 1e-5  # ~10 microseconds per query (fast)
```

### **2.3 Maxwell FDTD Oracle (High Fidelity)**

For complex dispersive materials, use full electromagnetic wave solver:

```python
from physics.emwave_standalone import ADEFDTDSolver, DrudeMaterial, YeeGrid2D

class MaxwellFDTDOracle(IPhysicsOracle):
    """
    High-fidelity electromagnetic wave physics oracle.
    Suitable for: Metamaterials, plasmonic nanostructures, gradient-index optics.
    """
    
    def __init__(
        self, 
        material: DrudeMaterial,
        grid_resolution: float = 5e-9,  # 5 nm
        num_timesteps: int = 500
    ):
        self.material = material
        self.grid_res = grid_resolution
        self.num_steps = num_timesteps
        
        # Pre-allocate FDTD grid (reused across queries)
        self.grid = YeeGrid2D(
            Nx=300, Ny=300, 
            dx=grid_resolution, dy=grid_resolution,
            dt=0.5 * (grid_resolution / c) / np.sqrt(2)  # CFL safety
        )
        self.solver = ADEFDTDSolver(self.grid, material)
    
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        """
        Run FDTD simulation to extract routing from E-field.
        
        WARNING: Slow (100-1000ms per query). Recommend pre-computing
        training dataset rather than on-the-fly queries.
        """
        responses = []
        
        for i in range(len(query.positions)):
            # 1. Configure emitter at query position
            emitter = Emitter(
                position=tuple(query.positions[i, :2]),
                waveform_func=lambda t: gaussian_pulse(t, omega=2*np.pi*c/query.wavelengths[i,0])
            )
            
            # 2. Reset grid and run FDTD
            self.grid.Ez.zero_()
            self.grid.Hx.zero_()
            self.grid.Hy.zero_()
            
            for step in range(self.num_steps):
                emitter.inject(self.grid, step * self.grid.dt)
                self.solver.step()
            
            # 3. Extract routing from Poynting vector S = E × H
            Ex, Ey = self.grid.Ez, torch.zeros_like(self.grid.Ez)
            Hx, Hy = self.grid.Hx, self.grid.Hy
            
            Sx = Ey * self.grid.Hz - Ez * Hy  # Simplified 2D
            Sy = Ez * Hx - Ex * self.grid.Hz
            S_magnitude = torch.sqrt(Sx**2 + Sy**2)
            
            next_dir = torch.stack([
                Sx / (S_magnitude + 1e-8),
                Sy / (S_magnitude + 1e-8)
            ], dim=-1)
            
            # 4. Compute divergence from field gradients
            delta_omega = compute_divergence(next_dir, self.grid.dx)
            
            responses.append(OracleResponse(
                next_direction=next_dir.mean(dim=(0,1)),  # Spatial average
                delta_omega=delta_omega,
                surface_normal=compute_normal_from_efield(Ex, Ey),
                refractive_index=torch.tensor([self.material.epsilon_freq_domain(2*np.pi*c/wl).real**0.5 
                                               for wl in query.wavelengths[i]]),
                geometric_depth=torch.tensor([0.0]),  # Not directly available from FDTD
                hit_mask=torch.tensor([True])
            ))
        
        # Batch results
        return OracleResponse(
            next_direction=torch.stack([r.next_direction for r in responses]),
            delta_omega=torch.stack([r.delta_omega for r in responses]),
            # ... (stack all fields)
        )
    
    def get_computational_cost(self) -> float:
        return 0.5  # ~500ms per query (expensive)
```

---

## **3. Training Data Generation Protocol**

### **3.1 On-the-Fly vs Pre-Computed**

**Decision Tree:**

```
Oracle computational cost?
├─ < 1ms (analytic): Use on-the-fly queries during training
└─ > 10ms (FDTD): Pre-compute training dataset offline

Training dataset size?
├─ < 1GB: Store in RAM, sample randomly
└─ > 1GB: Stream from disk, use memory-mapped arrays
```

### **3.2 Pre-Compute FDTD Training Dataset**

For expensive FDTD oracles, generate dataset once and reuse:

```python
def generate_fdtd_training_dataset(
    oracle: MaxwellFDTDOracle,
    manifold: torch.Tensor,  # [N, 6] - (x, y, z, θ, φ, λ) contribution manifold
    output_path: str,
    batch_size: int = 100
):
    """
    Pre-compute ground truth routing from FDTD for all manifold samples.
    Run once offline, then train hologram on cached results.
    """
    dataset = []
    
    print(f"Generating FDTD dataset: {len(manifold)} queries...")
    for i in tqdm(range(0, len(manifold), batch_size)):
        batch = manifold[i:i+batch_size]
        
        query = OracleQuery(
            positions=batch[:, :3],
            directions=spherical_to_cartesian(batch[:, 3:5]),
            wavelengths=batch[:, 5:6]
        )
        
        response = oracle.query_routing(query)
        
        dataset.append({
            'input': batch,
            'output_direction': response.next_direction,
            'output_divergence': response.delta_omega,
            'output_normal': response.surface_normal,
            'output_n': response.refractive_index
        })
    
    # Save as memory-mapped array for efficient streaming
    torch.save(dataset, output_path)
    print(f"✓ Dataset saved to {output_path}")
    print(f"  Total size: {os.path.getsize(output_path) / 1e9:.2f} GB")
    print(f"  Oracle no longer needed for training")

# Usage
oracle = MaxwellFDTDOracle(DrudeMaterial(omega_p_THz=2175))
generate_fdtd_training_dataset(oracle, contribution_manifold, 'fdtd_gold_dataset.pt')
del oracle  # Can delete oracle after dataset generation
```

### **3.3 Training Loop with Oracle**

```python
def train_hologram_from_oracle(
    hologram: NeuralHologram,
    oracle: IPhysicsOracle,  # Analytic or FDTD
    manifold: torch.Tensor,
    epochs: int = 1000,
    use_precomputed: bool = False
):
    """
    Train neural hologram to emulate physics oracle.
    """
    optimizer = torch.optim.Adam(hologram.parameters(), lr=1e-3)
    
    if use_precomputed:
        # Load pre-computed FDTD dataset
        dataset = torch.load('fdtd_gold_dataset.pt')
        oracle = None  # Not needed
    
    for epoch in range(epochs):
        # Sample from contribution manifold
        indices = torch.randint(0, len(manifold), (batch_size,))
        batch = manifold[indices]
        
        if use_precomputed:
            # Use cached ground truth
            gt = dataset[indices]
        else:
            # Query oracle on-the-fly
            query = OracleQuery(
                positions=batch[:, :3],
                directions=batch[:, 3:6],
                wavelengths=batch[:, 6:]
            )
            gt = oracle.query_routing(query)
        
        # Neural hologram prediction
        pred = hologram(batch[:, :3], batch[:, 3:6], batch[:, 6:])
        
        # Loss (MSE + conservative anchor)
        loss_mse = F.mse_loss(pred.next_direction, gt.next_direction)
        loss_anchor = torch.relu(gt.delta_omega - pred.delta_omega).mean()
        
        loss = loss_mse + 0.1 * loss_anchor
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss={loss.item():.6f}")
    
    return hologram
```

---

## **4. Maxwell FDTD Solver Integration**

### **4.1 Extracting Routing from E-field**

**Challenge:** FDTD solver outputs electric field `E(x,y,t)`, but we need routing vectors `ω_out(x,y)`.

**Solution:** Use Poynting vector for energy flow direction:

```python
def extract_routing_from_efield(
    E_field: torch.Tensor,  # [Nx, Ny, 3] - Electric field vector
    H_field: torch.Tensor,  # [Nx, Ny, 3] - Magnetic field vector
    dx: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute routing direction and divergence from electromagnetic fields.
    
    Returns:
        omega_out: [Nx, Ny, 3] - Energy flow direction (unit vector)
        delta_omega: [Nx, Ny, 1] - Angular divergence
    """
    # 1. Poynting vector S = E × H (energy flux density)
    S = torch.cross(E_field, H_field, dim=-1)
    S_magnitude = torch.norm(S, dim=-1, keepdim=True)
    
    # 2. Routing direction = normalized Poynting vector
    omega_out = S / (S_magnitude + 1e-8)
    
    # 3. Angular divergence = ∇ · ω (divergence of routing field)
    div_omega_x = (omega_out[1:, :, 0] - omega_out[:-1, :, 0]) / dx
    div_omega_y = (omega_out[:, 1:, 1] - omega_out[:, :-1, 1]) / dx
    
    delta_omega = (div_omega_x[:-1, :] + div_omega_y[:, :-1]).unsqueeze(-1)
    
    return omega_out, delta_omega
```

### **4.2 When to Use Maxwell vs Analytic**

| Material Type | Recommended Oracle | Justification |
|---------------|-------------------|---------------|
| Homogeneous dielectric (glass, water) | Analytic Snell | Exact, 10⁵× faster |
| Thin film interference | Analytic (Fresnel multilayer) | Closed-form solution exists |
| Gradient-index (GRIN) lens | Analytic (ray equation) | ODE solve faster than FDTD |
| Plasmonic nanoparticles (gold, silver) | **Maxwell FDTD** | Drude dispersion requires wave solver |
| Photonic crystals | **Maxwell FDTD** | Bragg scattering needs periodicity |
| Metamaterials (negative index) | **Maxwell FDTD** | No ray-optics approximation |
| Subwavelength structures | **Maxwell FDTD** | Evanescent waves, near-field effects |

**Rule of Thumb:** If feature size < 10λ and material is dispersive → use FDTD

---

## **5. Oracle Retirement Validation**

### **5.1 Retirement Protocol**

```python
def validate_oracle_retirement(
    hologram: NeuralHologram,
    oracle: IPhysicsOracle,
    test_manifold: torch.Tensor,
    min_psnr: float = 50.0
) -> bool:
    """
    Verify oracle can be safely deleted without degrading quality.
    
    Returns True if retirement conditions met.
    """
    print("=== Oracle Retirement Validation ===")
    
    # 1. Measure accuracy WITH oracle present
    query = OracleQuery(
        positions=test_manifold[:, :3],
        directions=test_manifold[:, 3:6],
        wavelengths=test_manifold[:, 6:]
    )
    gt = oracle.query_routing(query)
    pred = hologram(test_manifold[:, :3], test_manifold[:, 3:6], test_manifold[:, 6:])
    
    psnr_with_oracle = compute_psnr(pred.next_direction, gt.next_direction)
    print(f"PSNR (with oracle): {psnr_with_oracle:.2f} dB")
    
    # 2. Check conservative anchor
    anchor_violations = (pred.delta_omega < gt.delta_omega * 0.95).sum()
    constraint_satisfied = (anchor_violations == 0)
    
    # 3. Check retirement conditions
    conditions_met = (
        psnr_with_oracle > min_psnr and
        psnr_without_oracle > min_psnr and
        abs(psnr_with_oracle - psnr_without_oracle) < 0.5 and
        constraint_satisfied
    )
    
    if conditions_met:
        print("✓ Oracle retirement APPROVED")
        print("  Runtime will use neural hologram only (zero physics)")
        return True
    else:
        print("✗ Oracle retirement FAILED - continue training")
        return False
```

---

## **6. Cookbook Examples**

### **6.1 Example: Train 2D Circle with Analytic Oracle**

```python
# Physics oracle (analytic Snell's law)
circle = CircleManifold(center=[0, 0], radius=1.0, ior=1.5)
oracle = AnalyticSnellOracle(circle, n_inside=1.5)

# Discover contribution manifold
manifold = discover_manifold_2d(circle, retinal_segment=(-2, 2), epsilon=0.01)

# Train neural hologram
hologram = LightNeuralHologram(in_dim=3, hidden_dim=64)
hologram = train_hologram_from_oracle(hologram, oracle, manifold, epochs=500)

# Validate and retire oracle
if validate_oracle_retirement(hologram, oracle, test_manifold):
    # Runtime: hologram only, no physics
    prediction = hologram(query_x, query_theta)
```

### **6.2 Example: Train Gold Nanoparticle with FDTD Oracle**

```python
# Physics oracle (Maxwell FDTD solver)
gold_material = DrudeMaterial(eps_inf=1.0, omega_p_THz=2175, gamma_THz=35)
oracle = MaxwellFDTDOracle(gold_material, grid_resolution=5e-9)

# Generate training dataset (offline, slow)
manifold = discover_manifold_3d(...)
generate_fdtd_training_dataset(oracle, manifold, 'gold_nanoparticle_fdtd.pt')

# Train hologram from pre-computed dataset
hologram = NeuralHologram3D()
dataset = torch.load('gold_nanoparticle_fdtd.pt')
hologram = train_from_precomputed_dataset(hologram, dataset, epochs=2000)

# Oracle already deleted after dataset generation
# Runtime: pure neural inference
```

---

## **Appendix: Integration Checklist**

### **For Each New Material/Primitive:**

- [ ] Choose oracle type (analytic vs FDTD) based on complexity
- [ ] Implement `IPhysicsOracle.query_routing()`
- [ ] Measure `get_computational_cost()` → decide pre-compute vs on-the-fly
- [ ] Generate training dataset from contribution manifold
- [ ] Train neural hologram with conservative anchor constraint
- [ ] Validate PSNR > 50 dB, conservative anchor constraint satisfied
- [ ] Delete oracle, verify hologram works
- [ ] Deploy hologram to runtime (zero physics computation)

### **Expected Training Times:**

| Oracle Type | Queries/sec | Dataset Size | Training Time | Total Time |
|-------------|-------------|--------------|---------------|------------|
| Analytic Snell | 100,000 | 10⁴ samples | 5 min | 5 min |
| Analytic GRIN | 10,000 | 10⁵ samples | 1 hour | 1 hour |
| FDTD 2D | 2 | 10³ samples | 2 hours | 10 min + 2 hours |
| FDTD 3D | 0.1 | 10⁴ samples | 24 hours | 28 hours + 24 hours |

**Recommendation:** For FDTD oracles, pre-compute dataset on HPC cluster, train hologram on workstation.

---

**The End of Physics at Runtime**

With this protocol, HegriVRU achieves Maxwell-level accuracy during training while maintaining pure neural inference at runtime—combining the best of both worlds.
