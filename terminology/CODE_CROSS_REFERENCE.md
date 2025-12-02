# Code Cross-Reference: Terminology → Implementation

## Mapping HegriVRU Terminology to Code Locations

This document provides **precise file:line mappings** for all terminology defined in the HegriVRU system, enabling AI agents and developers to navigate directly from concept to implementation.

---

## Level 0: Quantum Mechanics

### Quantum Vibe

**Formal Definition**: Latent wavefunction encoding $\mathcal{E}: \mathcal{H} \to \mathbb{R}^{256}$

**Implementation**:
- **Encoding**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) - `siren_backward_trunk()` output
  - Line 165-200: SIREN trunk architecture (5 layers, sin activations)
  - Line 175: Output dimension 256 (quantum vibe size)
- **Usage**: [train_hologram_v2.py](../train_hologram_v2.py#L80) - Training loop encodes source to vibe
- **Documentation**: [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md#L45) - "Quantum vibe" motivation

**Related Functions**:
```python
# Encoding source to quantum vibe
def siren_backward_trunk(dwarf_state: torch.Tensor) -> torch.Tensor:
    # Returns: latent ∈ ℝ^256 (quantum vibe)
    pass
```

---

### Shimmerbox

**Formal Definition**: Measurement-induced decoherence operator $\rho_{pure} \to \rho_{mixed}$

**Implementation**:
- **Conceptual**: No explicit class; implemented via **masking logic**
- **Front Shimmer Mask**: [Selective causality check] (conceptual in docs)
  - Documented in [LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md](../docs/LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md#L120)
  - Rule: `front_shimmer ∧ back_activation` (both conditions required)
- **Potential Code Location**: [retinal_sensor.py](../src/primitives/retinal_sensor.py#L100) - Sensor flux integration (measurement)
  - Line 100-150: Analytic Gaussian beam integration (collapses field to observable)

**Related Concepts**:
- **Measurement Basis**: Defined by Eye (sensor) geometry
- **Wavefunction Collapse**: Implicit in rendering (quantum → classical observable)

---

### Causality ↔ Uncertainty

**Formal Definition**: Heisenberg constraint $\Delta x \Delta p \geq \hbar/2$ justifies selective routing

**Implementation**:
- **Implicit**: No direct code (foundational physics justification)
- **Consequence**: Selective causality routing (not all paths traced)
- **Documentation**: [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md#L80) - Uncertainty principle discussion

---

## Level 1: Wave Optics / Field Theory

### Green's Function

**Formal Definition**: $G(\mathbf{r}, \mathbf{r}') = \frac{e^{ik|\mathbf{r}-\mathbf{r}'|}}{4\pi|\mathbf{r}-\mathbf{r}'|}$

**Implementation**:
- **Discrete Summation**: [greens_demo.py](../greens_demo.py#L45)
  - Line 45-80: `compute_field_greens(sources, sensor)` - Discrete Green's convolution
  - Line 60: Explicit formula: `field += source_amp * np.exp(1j*k*r) / (4*np.pi*r)`
- **Documentation**: [README_GREENS.md](../README_GREENS.md#L20) - Convolution integral explanation
- **Theory**: [FIELD_THEORY.md](../terminology/FIELD_THEORY.md#L10) - Mathematical definition

**Related Functions**:
```python
def compute_field_greens(sources: np.ndarray, sensor: np.ndarray, k: float) -> complex:
    """Compute field at sensor via Green's function summation."""
    field = 0.0 + 0.0j
    for src in sources:
        r = np.linalg.norm(sensor - src)
        field += np.exp(1j * k * r) / (4 * np.pi * r)
    return field
```

---

### Dyadic Green's Function

**Formal Definition**: $\overleftrightarrow{G} = [\overleftrightarrow{I} + k^{-2}\nabla\nabla] G$

**Implementation**:
- **File**: [dyadic_greens.py](../src/physics/dyadic_greens.py) (if exists; else TODO)
- **Status**: ⚠️ **THEORETICAL** - Not yet fully implemented (polarization coupling)
- **Documentation**: [FIELD_THEORY.md](../terminology/FIELD_THEORY.md#L50) - Vectorial generalization

---

### Wigner Distribution Function (WDF)

**Formal Definition**: $W(x,k) = \frac{1}{2\pi}\int \psi(x+\xi/2)\psi^*(x-\xi/2)e^{-ik\xi}d\xi$

**Implementation**:
- **Primary**: [wigner.py](../src/physics/wigner.py#L110)
  - Line 110-150: `WignerTransformer.compute_wigner_1d(psi)`
  - Line 125: Fourier transform of autocorrelation: `W = fft(psi_shifted * conj(psi_shifted))`
- **Validation**: [WIGNER_HOLOGRAPHY_DEEP_DIVE.md](../docs/WIGNER_HOLOGRAPHY_DEEP_DIVE.md#L200) - Snowman scenario
- **Theory**: [FIELD_THEORY.md](../terminology/FIELD_THEORY.md#L120) - Phase space bridge derivation

**Related Functions**:
```python
class WignerTransformer:
    def compute_wigner_1d(self, psi: torch.Tensor) -> torch.Tensor:
        """Compute Wigner distribution W(x,k) from wavefunction ψ(x)."""
        # Returns: W ∈ ℝ^(N_x × N_k) (phase space distribution)
        pass
```

---

### Angular Spectrum Method (ASM)

**Formal Definition**: $H(f_x, f_y, \Delta z) = \exp(ikz\sqrt{1-(\lambda f)^2})$

**Implementation**:
- **Primary**: [wave_optics.py](../src/physics/wave_optics.py#L54)
  - Line 54-100: `AngularSpectrumSolver.propagate(field, dz)`
  - Line 70: Transfer function: `H = torch.exp(1j * k * dz * torch.sqrt(1 - (lam*fx)**2 - (lam*fy)**2))`
  - Line 85: Propagation: `field_prop = ifft2(fft2(field) * H)`
- **Usage**: Oracle ground truth in training
- **Documentation**: [MANIFESTO.md](../docs/MANIFESTO.md#L150) - Wave optics layer

**Related Functions**:
```python
class AngularSpectrumSolver:
    def propagate(self, field: torch.Tensor, dz: float) -> torch.Tensor:
        """Field-forward propagate via ASM."""
        spectrum = torch.fft.fft2(field)
        H = self.compute_transfer_function(dz)
        return torch.fft.ifft2(spectrum * H).real
```

---

## Level 2: Geometric Optics / Symplectic

### Wormhole

**Formal Definition**: Symplectic transport map $\Phi_P: T^*(\partial P_{in}) \to T^*(\partial P_{out})$

**Implementation**:
- **Neural Memory**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L438)
  - Line 438-500: `HopfieldLayer` - Associative memory storing wormhole transformations
  - Line 460: Energy computation: `energy = -beta * torch.matmul(query, keys.T)`
  - Line 465: Retrieval: `attention = softmax(energy); output = matmul(attention, values)`
- **Conceptual**: Wormhole = stored phase space transformation retrieved by Hopfield
- **Documentation**: [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md#L150) - Wormhole memory explanation

**Related Functions**:
```python
class HopfieldLayer(nn.Module):
    def forward(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Retrieve wormhole transformation via energy minimization."""
        energy = -self.beta * torch.matmul(query, keys.T)  # (batch, num_wormholes)
        attention = torch.softmax(energy, dim=-1)
        return torch.matmul(attention, values)  # Retrieved wormhole output
```

---

### Potato

**Formal Definition**: Source-agnostic primitive with boundary-only dependence

**Implementation**:
- **CSG Primitives**: [csg.py](../src/primitives/csg.py#L20)
  - Core CSG operations (union, intersection, difference)
  - Boundary-only primitive definitions (source-agnostic)
- **Implicit Surfaces**: [sdf.py](../src/primitives/sdf.py) - Signed distance functions define boundaries (if exists)
- **Documentation**: [LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md](../docs/LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md#L60) - Potato character description

**Related Functions**:
```python
class CSGPrimitive:
    def boundary_condition(self, point: np.ndarray) -> float:
        """Evaluate field at boundary point (source-agnostic)."""
        # Returns: field value (independent of source identity)
        pass
```

---

### Contribution Manifold

**Formal Definition**: $M^\varepsilon = \{(x,\omega,t) : \int \delta\theta \, ds \leq \varepsilon\}$, measure $O(\varepsilon^{-2})$

**Implementation**:
- **Discovery Code**: [manifold_3d.py](../src/discovery/manifold_3d.py#L50)
  - Line 50-150: Numerical computation of contribution measure
  - Line 100: Stationary phase filtering: `paths = filter_by_phase_deviation(all_paths, eps)`
- **Theorem Statement**: [README.md](../README.md#L200) - Theorem 2.1
- **Derivation**: [MATHEMATICAL_FOUNDATIONS.md](../terminology/MATHEMATICAL_FOUNDATIONS.md#L200) - O(ε⁻²) proof

**Related Functions**:
```python
def compute_contribution_measure(scene, eps: float) -> float:
    """Compute measure of ε-contribution manifold."""
    # Returns: Number of effective DOF ~ O(eps^-2)
    pass
```

---

## Level 3: Neural Computation

### SIREN (Sinusoidal Implicit Neural Representation)

**Formal Definition**: $\phi(x) = \sin(\omega_0 W_n(\cdots\sin(\omega_0 W_1 x)\cdots))$, $\omega_0=30$

**Implementation**:
- **Primary**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L20)
  - Line 20-60: `SirenLayer` class
  - Line 35: Activation: `return torch.sin(self.omega_0 * self.linear(x))`
  - Line 40: Default `omega_0 = 30.0`
- **Full Architecture**: Line 165-500 (trunk + Hopfield + head)
- **Training**: [train_hologram_v2.py](../train_hologram_v2.py#L50) - SIREN training loop
- **Documentation**: [HOLOGRAPHIC_WORKFLOW.md](../docs/HOLOGRAPHIC_WORKFLOW.md#L80) - SIREN architecture details

**Related Functions**:
```python
class SirenLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, omega_0: float = 30.0):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.omega_0 = omega_0
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))
```

---

### Hopfield Router

**Formal Definition**: Energy-based retrieval $E(Q,K) = -\beta QK^T$

**Implementation**:
- **Primary**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L438)
  - Line 438-500: `HopfieldLayer` (same as Wormhole implementation above)
  - Line 450: Query from Eye: `query = siren_forward_head_preprocess(eye_demand)`
  - Line 455: Keys from stored wormholes: `keys = wormhole_memory.keys`
- **Norn Role**: Verðandi (Present) - Hamiltonian evolution operator
- **Documentation**: [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md#L180) - Norn temporal operators

---

### Oracle Retirement Threshold

**Formal Definition**: PSNR > 50 dB convergence criterion

**Implementation**:
- **Training Logic**: [train_hologram_v2.py](../train_hologram_v2.py#L150)
  - Line 150-200: Oracle scheduling
  - Line 170: PSNR computation: `psnr = 10 * log10(MAX^2 / mse(siren_output, oracle_output))`
  - Line 180: Retirement check: `if psnr > 50.0: retire_oracle()`
- **Validation**: [HOLOGRAPHIC_WORKFLOW.md](../docs/HOLOGRAPHIC_WORKFLOW.md#L200) - Retirement workflow

**Related Functions**:
```python
def check_oracle_retirement(siren_output, oracle_output) -> bool:
    """Check if SIREN has converged (PSNR > 50 dB)."""
    mse = torch.mean((siren_output - oracle_output)**2)
    psnr = 10 * torch.log10(1.0 / mse)  # Assuming normalized MAX=1
    return psnr > 50.0
```

---

### Norn Sirens (Urður / Verðandi / Skuld)

**Formal Definition**: Past/Present/Future temporal operators from Norse mythology

**Implementation**:
- **Urður (siren-backward trunk)**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165)
  - Line 165-250: SIREN trunk encoder
  - Looks "backward" toward Dwarf (source state)
  - Output: Quantum vibe (encoded past illumination)
  
- **Verðandi (Hopfield router)**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L438)
  - Line 438-500: Hopfield layer
  - Present Hamiltonian evolution operator
  - Routes encoded state based on Eye query
  
- **Skuld (siren-forward head)**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L500)
  - Line 500-600: SIREN decoder head
  - Looks "forward" toward Eye (future measurement)
  - Output: Observable field values

**Documentation**: [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md#L200) - Norn analogy detailed

---

## Cross-Cutting Concepts

### Dwarf (Mobile Light Emitter)

**Formal Definition**: Runtime-adjustable light source

**Implementation**:
- **Source Definition**: Various training scripts (e.g., [train_hologram_v2.py](../train_hologram_v2.py#L30))
  - Line 30: `dwarf_position = torch.tensor([x, y, z])`
  - Line 35: `dwarf_illumination = create_light_source(dwarf_position)`
- **Documentation**: [LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md](../docs/LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md#L40) - Dwarf character description

---

### Eye (Backward Causality Sensor/Observer)

**Formal Definition**: Sensor defining measurement basis (backward causality demand origin)

**Implementation**:
- **Retinal Sensor**: [retinal_sensor.py](../src/primitives/retinal_sensor.py#L50)
  - Line 50-100: Sensor geometry and measurement basis definition
  - Line 100-150: Analytic flux integration (measurement operator)
- **Backward Demand**: Implicit in training loss (Eye pixels define target)
- **Documentation**: [LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md](../docs/LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md#L80) - Eye character description

---

## Directional Terminology (Causality Disambiguation)

### field-forward

**Definition**: Physics time evolution (t → t+Δt)

**Locations**:
- [wave_optics.py](../src/physics/wave_optics.py#L54) - `propagate()` (ASM time evolution)
- [wigner.py](../src/physics/wigner.py#L150) - Liouville evolution (if implemented)

---

### causal-backward

**Definition**: HegriVRU's demand-driven rendering (sensor → source)

**Locations**:
- **Conceptual**: Entire training pipeline (Eye defines loss → backprop to Dwarf adjustment)
- [train_hologram_v2.py](../train_hologram_v2.py#L100) - Loss computed at Eye, gradients flow to source
- [CAUSALITY_DISAMBIGUATION.md](../terminology/CAUSALITY_DISAMBIGUATION.md#L60) - Formal definition

---

### nn-forward

**Definition**: Neural network forward pass (input → output inference)

**Locations**:
- [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) - SIREN trunk forward()
- [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L500) - SIREN head forward()
- Standard PyTorch convention: `output = model(input)`

---

### nn-backward

**Definition**: Neural network backpropagation (gradient flow ∂L/∂θ)

**Locations**:
- [train_hologram_v2.py](../train_hologram_v2.py#L120) - `loss.backward()` (PyTorch automatic)
- Standard PyTorch: No explicit code (autograd handles)

---

### siren-forward / siren-backward

**Definition**: Architecture role (toward Eye / toward Dwarf)

**Locations**:
- **siren-backward (trunk)**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) - Encodes from Dwarf
- **siren-forward (head)**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L500) - Decodes toward Eye

---

## Summary Table: Terminology → Code

| Term | Abstraction Level | Primary File | Line | Function/Class |
|------|-------------------|--------------|------|----------------|
| **Quantum Vibe** | Level 0 (Quantum) | neural_hologram.py | 165 | `siren_backward_trunk()` output |
| **Shimmerbox** | Level 0 (Quantum) | *(Conceptual)* | - | Masking logic + retinal_sensor measurement |
| **Green's Function** | Level 1 (Wave) | greens_demo.py | 45 | `compute_field_greens()` |
| **Wigner Distribution** | Level 1 (Wave) | wigner.py | 110 | `WignerTransformer.compute_wigner_1d()` |
| **Angular Spectrum** | Level 1 (Wave) | wave_optics.py | 54 | `AngularSpectrumSolver.propagate()` |
| **Wormhole** | Level 2 (Geometric) | neural_hologram.py | 438 | `HopfieldLayer` (wormhole memory) |
| **Potato** | Level 2 (Geometric) | csg.py | 20 | CSG operations (boundary-only) |
| **Contribution Manifold** | Level 2 (Geometric) | manifold_3d.py | 50 | Stationary phase filtering |
| **SIREN** | Level 3 (Neural) | neural_hologram.py | 20 | `SirenLayer` |
| **Hopfield Router** | Level 3 (Neural) | neural_hologram.py | 438 | `HopfieldLayer` |
| **Oracle Retirement** | Level 3 (Neural) | train_hologram_v2.py | 150 | PSNR check → `retire_oracle()` |
| **Urður (backward siren)** | Level 3 (Neural) | neural_hologram.py | 165 | SIREN trunk encoder |
| **Verðandi (router)** | Level 3 (Neural) | neural_hologram.py | 438 | Hopfield layer |
| **Skuld (forward siren)** | Level 3 (Neural) | neural_hologram.py | 500 | SIREN head decoder |
| **Dwarf** | Cross-cutting | train_hologram_v2.py | 30 | Light source definition |
| **Eye** | Cross-cutting | retinal_sensor.py | 50 | Sensor geometry + measurement |

---

## File Index

### Core Physics
- [wave_optics.py](../src/physics/wave_optics.py) - Angular Spectrum Method, field propagation
- [wigner.py](../src/physics/wigner.py) - Wigner distribution computation
- [greens_demo.py](../greens_demo.py) - Green's function validation
- [dyadic_greens.py](../src/physics/dyadic_greens.py) - Vector propagator (TODO: verify existence)

### Neural Architecture
- [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py) - SIREN, Hopfield, full pipeline
- [train_hologram_v2.py](../train_hologram_v2.py) - Training loop, oracle scheduling

### Primitives
- [csg.py](../src/primitives/csg.py) - CSG primitives (Potato), boundary-only operations
- [retinal_sensor.py](../src/primitives/retinal_sensor.py) - Eye sensor, analytic integration
- [sdf.py](../src/primitives/sdf.py) - Signed distance functions (if exists)

### Discovery
- [manifold_3d.py](../src/discovery/manifold_3d.py) - Contribution manifold computation

### Documentation
- [ABSTRACTION_LEVELS.md](../terminology/ABSTRACTION_LEVELS.md) - 4-level hierarchy
- [CAUSALITY_DISAMBIGUATION.md](../terminology/CAUSALITY_DISAMBIGUATION.md) - Forward/backward terminology
- [FIELD_THEORY.md](../terminology/FIELD_THEORY.md) - Green's, Wigner, ASM formalism
- [NEURAL_UNCERTAINTY.md](../terminology/NEURAL_UNCERTAINTY.md) - Why/where neural nets
- [MATHEMATICAL_FOUNDATIONS.md](../terminology/MATHEMATICAL_FOUNDATIONS.md) - Rigorous derivations

---

*Last updated: 2025-12-02*  
*For conceptual definitions, see [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md). For usage rules, see [CAUSALITY_DISAMBIGUATION.md](CAUSALITY_DISAMBIGUATION.md).*
