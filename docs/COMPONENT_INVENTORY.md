# HegriVRU Component Inventory & Gap Analysis

**What We Have vs What We Need for Physics-First Architecture**

Date: November 24, 2025  
Status: Implementation Gap Analysis

---

## **Executive Summary**

### **Current State**
- ✅ **Have:** Analytic routing primitives (circle, sphere) with Snell's law
- ✅ **Have:** Full Maxwell FDTD solver for complex materials
- ✅ **Have:** SIREN neural network architecture
- ❌ **Missing:** IPrimitiveAnchor contract interface
- ❌ **Missing:** IPhysicsOracle abstraction layer
- ❌ **Missing:** Correct manifold discovery (reverse cone-trace)
- ❌ **Missing:** Oracle-based training pipeline

### **Required Work**
1. **Create contract interfaces** (IPrimitiveAnchor, IPhysicsOracle)
2. **Refactor existing primitives** to implement contracts
3. **Rewrite manifold discovery** from forward march → backward cone-trace
4. **Add oracle querying layer** between manifold and neural training
5. **Implement oracle retirement protocol**

---

## **1. Physics Oracle Components**

### **1.1 Analytic Routing (2D Circle)**

**Location:** `HegriVRU/manifold.py` lines 84-175, `HegriVRU/poc.py` lines 45-105

**What We Have:**
```python
class CircleManifold(Primitive2D):
    def query_manifold(self, packet: WavePacket2D) -> RoutingTensor2D:
        # ✅ Quadratic ray-circle intersection
        # ✅ Snell's law refraction
        # ✅ Jacobian computation
        # ✅ TIR detection
```

**What's Correct:**
- ✅ Quadratic formula for intersection: `t = (-b ± √(b²-4ac)) / 2a`
- ✅ Surface normal: `n = (hit_point - center) / radius`
- ✅ Snell refraction: `ω' = η·ω + (η·cos_i - cos_t)·n`
- ✅ Delta omega tracking (angular divergence)

**What's Missing:**
- ❌ No `IPrimitiveAnchor` interface implementation
- ❌ No 6 Covenant invariant methods
- ❌ No conservative divergence bounds
- ❌ Jacobian formula unverified (empirical deviation observed in tests)

**Status:** 🟡 **Needs Refactoring** - Core logic correct, interface missing

---

### **1.2 Analytic Routing (3D Sphere)**

**Location:** `HegriVRU/poc3d.py` lines 184-280

**What We Have:**
```python
class AnalyticSphere:
    def intersect_and_refract(self, origins, directions, wavelengths):
        # ✅ 3D quadratic intersection
        # ✅ Snell's law in 3D
        # ✅ Spectral dispersion
```

**Status:** 🟡 **Needs Refactoring** - Same as 2D, interface missing

---

### **1.3 Maxwell FDTD Solver**

**Location:** `physics/emwave_standalone.ipynb`

**What We Have:**
- ✅ Full Yee grid FDTD implementation
- ✅ ADE (Auxiliary Differential Equations) for Drude materials
- ✅ Drude model: `ε(ω) = ε_∞ - ω_p²/(ω² + iγω)`
- ✅ 2D simulation with PML boundaries
- ✅ Visualization of E-field and H-field

**Example Output:**
```python
# Gold nanoparticle with plasmonic resonance
gold = DrudeMaterial(eps_inf=1.0, omega_p_THz=2175, gamma_THz=35)
solver = ADEFDTDSolver(grid, gold)

for step in range(num_steps):
    solver.step()

# E-field and H-field available for Poynting vector computation
```

**What's Missing:**
- ❌ No `IPhysicsOracle` wrapper interface
- ❌ No routing extraction from E-field (Poynting vector)
- ❌ No batch querying for manifold samples
- ❌ Not integrated with training pipeline

**Status:** 🟡 **Needs Integration** - Solver works, needs oracle wrapper

---

### **1.4 CSG Composition**

**Location:** `HegriVRU/manifold.py` lines 240-320 (BoxCutter)

**What We Have:**
```python
class BoxCutter(Primitive2D):
    def get_density(self, p):
        # ✅ AABB SDF
        return (max_d < self.size).float()
```

**What's Missing:**
- ❌ No CSG operators (Union, Subtract, Intersect)
- ❌ No hierarchical BVH for multiple primitives
- ❌ No conservative divergence bounds for CSG trees
- ❌ No routing through CSG boundaries

**Status:** 🔴 **Incomplete** - Only density composition, no optical routing

---

## **2. Contribution Manifold Discovery**

### **2.1 Current Implementation (WRONG)**

**Location:** `HegriVRU/manifold.py` lines 430-500 (discover_manifold_2d)

**What It Does:**
```python
def discover_manifold_2d(...):
    # ❌ FORWARD ray marching from retina into scene
    # ❌ Scans all (x, θ) pairs uniformly
    # ❌ Accumulates hits (volumetric rendering style)
```

**Why It's Wrong:**
- Uses forward ray tracing (like path tracing)
- No reverse cone construction from sensor
- Not physics oracle-based (queries primitives directly)
- Doesn't validate sparsity μ(M^ε) = O(ε)

**Status:** 🔴 **MUST REWRITE** - Violates Theorem 2.1

---

### **2.2 Required Implementation (CORRECT)**

**Algorithm:**
```python
def discover_contribution_manifold_2d(
    oracle: IPhysicsOracle,  # ← KEY: Query oracle, not primitives
    retinal_segment: Tuple[float, float],
    epsilon: float
) -> torch.Tensor:
    """
    REVERSE cone-tracing from sensor Σ:
    1. Sample retinal points: N_retina ~ 1/θ_px
    2. For each retinal point:
       - Cast backward cone with spread ε²
       - Query ORACLE for intersections (not primitives)
       - Record (x, ω, δΩ) where oracle returns hit
    3. Validate sparsity: |M^ε| / |full_space| = O(ε)
    """
    
    manifold = []
    
    for x_retinal in retinal_samples:
        for angle in angular_samples:
            query = OracleQuery(
                position=x_retinal,
                direction=direction_from_angle(angle),
                wavelength=0.5
            )
            
            response = oracle.query_routing(query)  # ← Oracle, not primitive
            
            if response.hit_mask:
                manifold.append({
                    'position': response.hit_position,
                    'angle': angle,
                    'delta_omega': response.delta_omega  # ← From oracle
                })
    
    # Validate sparsity
    assert len(manifold) / total_samples < 0.5, "Manifold not sparse"
    
    return torch.tensor(manifold)
```

**Key Differences:**
- Queries `IPhysicsOracle`, not primitives directly
- Oracle provides ground truth (ω', δΩ, n)
- Sparsity validation enforced
- Reverse cone direction (sensor → scene)

**Status:** 🔴 **NOT IMPLEMENTED**

---

## **3. Neural Hologram Training**

### **3.1 Current Implementation (INCOMPLETE)**

**Location:** `HegriVRU/poc.py` lines 234-280, `HegriVRU/validate_2d.py`

**What We Have:**
```python
class LightNeuralHologram(nn.Module):
    # ✅ SIREN layers with sin(ω₀·x)
    # ✅ Softplus for δθ ≥ 0
    # ✅ Conservative anchor in loss

def train_hologram_2d(T, epochs=500):
    # ⚠️ Trains on manifold samples directly
    # ❌ No oracle querying in training loop
    # ❌ Importance weights not from oracle responses
```

**What's Wrong:**
- Training dataset `T` is manifold samples, NOT oracle responses
- No ground truth from physics oracle
- Importance weights computed from manifold geometry, not oracle δΩ

**Status:** 🟡 **Needs Refactoring** - Architecture correct, data source wrong

---

### **3.2 Required Implementation (CORRECT)**

**Algorithm:**
```python
def train_hologram_from_oracle(
    hologram: LightNeuralHologram,
    oracle: IPhysicsOracle,  # ← Ground truth provider
    manifold: torch.Tensor,
    epochs: int
):
    # STEP 1: Generate training dataset by querying oracle
    dataset = []
    
    for sample in manifold:
        query = OracleQuery(
            position=sample[:2],
            direction=sample[2:3],
            wavelength=sample[3:4]
        )
        
        response = oracle.query_routing(query)  # ← Get ground truth from oracle
        
        dataset.append({
            'input': sample,
            'target_direction': response.next_direction,  # ← From oracle
            'target_divergence': response.delta_omega,    # ← From oracle
            'importance': response.delta_omega * compute_delta_p(sample)
        })
    
    # STEP 2: Train hologram to approximate oracle
    for epoch in range(epochs):
        batch = random.sample(dataset, batch_size)
        
        # Ground truth from oracle (cached)
        gt_direction = batch['target_direction']
        gt_divergence = batch['target_divergence']
        
        # Neural prediction
        pred = hologram(batch['input'])
        
        # Loss: Match oracle output
        loss_mse = ((pred.direction - gt_direction)**2 * batch['importance']).mean()
        loss_anchor = torch.relu(gt_divergence - pred.divergence).mean()
        
        loss = loss_mse + 0.1 * loss_anchor
        # ...
```

**Key Differences:**
- Dataset generated by querying oracle
- Training targets are oracle outputs, not manifold samples
- Importance weights from oracle's δΩ responses

**Status:** 🔴 **NOT IMPLEMENTED**

---

## **4. Missing Core Interfaces**

### **4.1 IPrimitiveAnchor Contract**

**Status:** ❌ **DOES NOT EXIST**

**Required:**
```python
# File: HegriVRU/core/contracts.py

class IPrimitiveAnchor(ABC):
    """
    The 6 Covenant Invariants
    Every primitive MUST implement this.
    """
    
    @abstractmethod
    def get_spatial_bound(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Invariant I₁: AABB"""
        pass
    
    @abstractmethod
    def get_frequency_bound(self) -> float:
        """Invariant I₂: max ||∇Φ||"""
        pass
    
    @abstractmethod
    def query_routing_analytic(self, x, omega, wavelength):
        """Invariant I₃: Deterministic routing"""
        pass
    
    @abstractmethod
    def get_conservative_divergence_bound(self, region) -> float:
        """Invariant I₄: max(δθ) for conservative anchor"""
        pass
    
    @abstractmethod
    def get_material_lipschitz(self) -> float:
        """Invariant I₅: max ||∇n||"""
        pass
    
    @abstractmethod
    def validate_bounded_divergence(self) -> bool:
        """Invariant I₆: No singularities"""
        pass
```

---

### **4.2 IPhysicsOracle Interface**

**Status:** ❌ **DOES NOT EXIST**

**Required:**
```python
# File: HegriVRU/core/contracts.py

@dataclass
class OracleQuery:
    positions: torch.Tensor      # [N, d]
    directions: torch.Tensor     # [N, d]
    wavelengths: torch.Tensor    # [N, K]

@dataclass
class OracleResponse:
    next_direction: torch.Tensor      # [N, d]
    delta_omega: torch.Tensor         # [N, 1]
    surface_normal: torch.Tensor      # [N, d]
    refractive_index: torch.Tensor    # [N, K]
    geometric_depth: torch.Tensor     # [N, 1]
    hit_mask: torch.Tensor            # [N, 1]

class IPhysicsOracle(ABC):
    """Training-time ground truth provider"""
    
    @abstractmethod
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        """Provide exact routing for training"""
        pass
    
    @abstractmethod
    def get_computational_cost(self) -> float:
        """Average query time (seconds)"""
        pass
```

---

### **4.3 Oracle Implementations**

**Status:** ❌ **DO NOT EXIST**

**Required:**
```python
# File: HegriVRU/oracles/analytic.py

class AnalyticSnellOracle(IPhysicsOracle):
    """Wraps IPrimitiveAnchor primitives as oracle"""
    
    def __init__(self, primitive: IPrimitiveAnchor):
        self.primitive = primitive
    
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        # Call primitive.query_routing_analytic()
        # Wrap results in OracleResponse format
        pass

# File: HegriVRU/oracles/maxwell.py

class MaxwellFDTDOracle(IPhysicsOracle):
    """Full wave solver oracle"""
    
    def __init__(self, grid_resolution: float, material: DrudeMaterial):
        # Wrap emwave_standalone FDTD solver
        pass
    
    def query_routing(self, query: OracleQuery) -> OracleResponse:
        # Run FDTD simulation
        # Extract routing from Poynting vector S = E × H
        pass
```

---

## **5. Validation & Testing**

### **5.1 Contract Validation**

**Status:** ❌ **NOT IMPLEMENTED**

**Required:**
```python
# File: HegriVRU/validation/contract_tests.py

def test_primitive_contract(primitive: IPrimitiveAnchor):
    """Validate all 6 Covenant invariants"""
    
    # Test I₁: Spatial bound
    aabb_min, aabb_max = primitive.get_spatial_bound()
    assert torch.all(aabb_max > aabb_min), "Invalid AABB"
    
    # Test I₂: Frequency bound
    f_max = primitive.get_frequency_bound()
    assert f_max > 0, "Frequency bound must be positive"
    
    # Test I₃: Routing determinism
    x_test = torch.randn(100, 3)
    omega_test = torch.randn(100, 3)
    omega_test = omega_test / torch.norm(omega_test, dim=-1, keepdim=True)
    
    omega_out_1 = primitive.query_routing_analytic(x_test, omega_test, 0.5)
    omega_out_2 = primitive.query_routing_analytic(x_test, omega_test, 0.5)
    
    assert torch.allclose(omega_out_1, omega_out_2), "Routing not deterministic"
    
    # Test I₄: Conservative anchor
    # ... test that δθ_neural ≥ δθ_exact
    
    # Test I₅: Material Lipschitz
    # ... test ||∇n|| ≤ K
    
    # Test I₆: Bounded divergence
    assert primitive.validate_bounded_divergence(), "Unbounded divergence"
```

---

### **5.2 Oracle Retirement Validation**

**Status:** ❌ **NOT IMPLEMENTED**

**Required:**
```python
# File: HegriVRU/validation/oracle_retirement.py

def validate_oracle_retirement(
    hologram: NeuralHologram,
    oracle: IPhysicsOracle,
    test_manifold: torch.Tensor,
    min_psnr: float = 50.0
) -> bool:
    """
    Verify hologram can replace oracle before deletion.
    """
    
    # 1. Query oracle for ground truth
    query = OracleQuery(...)
    gt = oracle.query_routing(query)
    
    # 2. Query hologram
    pred = hologram(query)
    
    # 3. Compute PSNR
    psnr = compute_psnr(pred, gt)
    
    # 4. Check conservative anchor
    anchor_violations = (pred.delta_omega < gt.delta_omega * 0.95).sum()
    pass_rate = 1.0 - anchor_violations / len(test_manifold)
    
    # 5. Validate retirement conditions
    if psnr > min_psnr and pass_rate > 0.99:
        print("✓ Oracle retirement APPROVED")
        del oracle  # PERMANENT DELETION
        return True
    else:
        print("✗ Oracle retirement FAILED")
        return False
```

---

## **6. Gap Summary Matrix**

| Component | Exists? | Correct? | Contract-Compliant? | Status |
|-----------|---------|----------|---------------------|--------|
| **Primitives** |
| Circle 2D | ✅ | ✅ | ❌ | 🟡 Refactor |
| Sphere 3D | ✅ | ✅ | ❌ | 🟡 Refactor |
| Box/Cutter | ⚠️ | ⚠️ | ❌ | 🔴 Incomplete |
| CSG Operators | ❌ | - | ❌ | 🔴 Missing |
| **Oracle Layer** |
| IPrimitiveAnchor | ❌ | - | - | 🔴 Missing |
| IPhysicsOracle | ❌ | - | - | 🔴 Missing |
| AnalyticSnellOracle | ❌ | - | - | 🔴 Missing |
| MaxwellFDTDOracle | ⚠️ | ✅ | ❌ | 🟡 Needs wrapper |
| **Manifold Discovery** |
| Reverse Cone-Trace | ❌ | - | - | 🔴 Wrong algorithm |
| Sparsity Validation | ❌ | - | - | 🔴 Missing |
| **Training Pipeline** |
| Oracle-based Dataset | ❌ | - | - | 🔴 Wrong data source |
| Importance from Oracle | ❌ | - | - | 🔴 Missing |
| Conservative Anchor | ✅ | ✅ | ⚠️ | 🟡 Partial |
| **Validation** |
| Contract Tests | ❌ | - | - | 🔴 Missing |
| Oracle Retirement | ❌ | - | - | 🔴 Missing |
| PSNR Validation | ⚠️ | ⚠️ | - | 🟡 Incomplete |

---

## **7. Priority Work Items**

### **Critical Path (Must Complete First)**

1. **Create Core Interfaces** (2-3 days)
   - Define `IPrimitiveAnchor` with 6 methods
   - Define `IPhysicsOracle` with query interface
   - Create `OracleQuery` and `OracleResponse` dataclasses

2. **Refactor Circle Primitive** (1 day)
   - Implement `IPrimitiveAnchor` methods
   - Add conservative divergence bounds
   - Fix Jacobian formula (verify against theory)

3. **Create AnalyticSnellOracle** (1 day)
   - Wrap refactored circle primitive
   - Implement `IPhysicsOracle.query_routing()`
   - Test oracle returns correct ground truth

4. **Rewrite Manifold Discovery** (2 days)
   - Backward cone-trace from sensor
   - Query oracle for intersections
   - Validate sparsity μ(M^ε) = O(ε)

5. **Refactor Training Pipeline** (2 days)
   - Generate dataset from oracle queries
   - Use oracle responses as training targets
   - Implement oracle retirement validation

**Total Estimated Time:** 8-10 days for 2D physics-first implementation

---

## **8. What We Can Reuse**

### **Keep (Good Code)**

✅ **Analytic routing logic** in `CircleManifold.query_manifold()`
- Quadratic intersection formula correct
- Snell's law vector form correct
- Just needs interface wrapper

✅ **SIREN architecture** in `LightNeuralHologram`
- sin(ω₀·x) activations correct
- Weight initialization correct
- Just needs oracle-based training data

✅ **FDTD solver** in `physics/emwave_standalone.ipynb`
- Maxwell equations correct
- Drude model correct
- Just needs oracle wrapper

✅ **Conservative anchor loss** in training loop
- max(0, δθ_gt - δθ_pred)² correct
- Softplus for δθ ≥ 0 correct
- Already implements Invariant I₄

### **Discard (Wrong Approach)**

❌ **Manifold discovery** in `discover_manifold_2d()`
- Forward ray marching (wrong direction)
- Queries primitives directly (should query oracle)
- No sparsity validation

❌ **Training dataset generation** in `adaptive_sample_manifold_2d()`
- Uses manifold samples as targets (should use oracle responses)
- Importance from geometry (should be from oracle δΩ)

---

## **9. Next Steps**

**Immediate Actions:**

1. Create `HegriVRU/core/contracts.py` with interfaces
2. Refactor `CircleManifold` → `AnalyticCircle2D(IPrimitiveAnchor)`
3. Create `AnalyticSnellOracle2D` wrapper
4. Rewrite `discover_contribution_manifold_2d()` with oracle queries
5. Update training pipeline to use oracle-generated dataset

**Success Criteria:**

- [ ] All primitives implement IPrimitiveAnchor
- [ ] Oracle layer provides ground truth
- [ ] Manifold discovery uses reverse cone-trace
- [ ] Training dataset from oracle queries
- [ ] PSNR(H_θ, oracle) > 50dB
- [ ] Oracle successfully retired
- [ ] Runtime uses only neural hologram

---

**The path is clear. The components exist. They just need to be connected in the correct physics-first flow.**

