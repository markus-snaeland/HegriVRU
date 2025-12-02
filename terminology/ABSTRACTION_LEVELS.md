# Abstraction Level Hierarchy

## The Four-Level Physics Stack

HegriVRU terminology operates across **four distinct abstraction levels**, each with its own mathematical formalism and computational requirements. Understanding which level a term belongs to is critical for correct usage.

---

## Level 0: Quantum Mechanics (Foundational)

**Domain**: Hilbert space, wavefunctions, quantum measurement  
**Characteristic Scale**: ℏ (Planck's constant), wavefunction dimensionality O(ε⁻⁵)  
**Computational Feasibility**: **Intractable** for real scenes (infinite-dimensional)

### Core Terminology

#### **Quantum Vibe**
- **Colloquial**: "The vibe of the quantum state"
- **Formal**: Latent wavefunction encoding $\mathcal{E}: \mathcal{H} \to \mathbb{R}^{256}$
- **Mathematical Definition**: 
  $$\text{vibe} = \mathcal{E}(|\psi\rangle) \in \mathbb{R}^{256} \quad \text{where } |\psi\rangle \in \mathcal{H}_{EM}$$
  Compresses infinite-dimensional electromagnetic Hilbert space to tractable latent vector.
- **Why It Exists**: Direct quantum simulation of $|\psi\rangle$ for macroscopic scenes is computationally impossible. The "vibe" captures essential wavefunction features (frequency content, coherence structure) in neural latent space.
- **Code Reference**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) - SIREN trunk encoder output
- **Physical Justification**: Heisenberg uncertainty $\Delta x \Delta p \geq \hbar/2$ implies we cannot fully know quantum state; encoding to finite dimensions is physically motivated approximation.

#### **Shimmerbox**
- **Colloquial**: "The causality zone where waves collapse"
- **Formal**: Measurement-induced decoherence operator
- **Mathematical Definition**:
  $$\rho_{pure} = |\psi\rangle\langle\psi| \xrightarrow{\text{shimmerbox}} \rho_{mixed} = \sum_m P_m |\psi\rangle\langle\psi| P_m$$
  where $P_m = |m\rangle\langle m|$ are projection operators onto measurement basis $\{|m\rangle\}$ defined by Eye.
- **Why It Exists**: Quantum mechanics requires measurement basis. The Eye (sensor) defines this basis, and the shimmerbox applies selective projection—only light "shimmering" in the Eye's direction collapses to classical observables.
- **Code Reference**: Conceptual—implemented as `front_shimmer ∧ back_activation` masks in routing logic
- **Physical Justification**: Von Neumann measurement postulate; decoherence theory explains why macroscopic systems appear classical.

#### **Causality ↔ Uncertainty Principle**
- **Colloquial**: "You can't trace all light paths because Heisenberg forbids it"
- **Formal**: Measurement basis selection constrains accessible phase space
- **Mathematical Definition**:
  $$\Delta x \Delta p \geq \frac{\hbar}{2} \implies \text{Cannot simultaneously know all ray paths and wavelengths}$$
  Eye's measurement basis choice (e.g., position eigenstates) forces momentum uncertainty.
- **Why It Exists**: HegriVRU's backward causality requires **selective** routing—not all paths contribute. Quantum mechanics provides physical justification: measuring position (Eye location) intrinsically blurs momentum (ray directions).
- **Code Reference**: Implicit in selective causality rule (LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md)
- **Physical Justification**: Fundamental quantum constraint; basis-dependent measurement outcomes.

---

## Level 1: Wave Optics / Field Theory (Continuous)

**Domain**: Maxwell equations, Green's functions, Wigner distributions  
**Characteristic Scale**: λ (wavelength), field coherence length  
**Computational Feasibility**: **Tractable** with convolution kernels, but expensive for large scenes

### Core Terminology

#### **Green's Function**
- **Colloquial**: "How light spreads from a point source"
- **Formal**: Electromagnetic field propagator
- **Mathematical Definition**:
  $$G(\mathbf{r}, \mathbf{r}') = \frac{e^{ik|\mathbf{r}-\mathbf{r}'|}}{4\pi|\mathbf{r}-\mathbf{r}'|}$$
  Field at $\mathbf{r}$ due to point source at $\mathbf{r}'$. Full field via convolution:
  $$E(\mathbf{r}) = \int_S J(\mathbf{r}') G(\mathbf{r}, \mathbf{r}') dS'$$
  where $J$ is current density on surface $S$.
- **Why It Exists**: Solves Helmholtz equation $(\nabla^2 + k^2)G = -\delta(\mathbf{r}-\mathbf{r}')$. Fundamental solution to wave propagation; connects source (Dwarf) to field everywhere.
- **Code Reference**: [greens_demo.py](../greens_demo.py#L45) - Discrete summation implementation  
  [README_GREENS.md](../README_GREENS.md) - Convolution formula validation
- **Physical Justification**: Huygens' principle—every point on wavefront acts as secondary source. Green's function is rigorous Huygens formulation.

#### **Dyadic Green's Function**
- **Colloquial**: "Vectorial light spreading (polarization-aware)"
- **Formal**: Tensor propagator for vector fields
- **Mathematical Definition**:
  $$\mathbf{E}(\mathbf{r}) = k^2 \int_V \overleftrightarrow{G}(\mathbf{r}, \mathbf{r}') \cdot \mathbf{J}(\mathbf{r}') dV'$$
  where $\overleftrightarrow{G}$ is $3 \times 3$ dyadic tensor accounting for polarization coupling.
- **Why It Exists**: Scalar Green's $G$ ignores polarization. Real EM fields are vectors; dyadic formulation preserves polarization states (critical for holography).
- **Code Reference**: [dyadic_greens.py](../src/physics/dyadic_greens.py) (if exists; else theoretical)
- **Physical Justification**: Full Maxwell equations require vector formulation; dyadic Green's solves vector Helmholtz.

#### **Wigner Distribution Function (WDF)**
- **Colloquial**: "The Wigner bridge between quantum and classical"
- **Formal**: Phase space quasi-probability distribution
- **Mathematical Definition**:
  $$W(x, k) = \frac{1}{2\pi} \int_{-\infty}^{\infty} \psi\left(x + \frac{\xi}{2}\right) \psi^*\left(x - \frac{\xi}{2}\right) e^{-ik\xi} d\xi$$
  Simultaneously represents position $x$ and momentum/wavevector $k$.
- **Why It Exists**: Bridges quantum wavefunction $\psi(x)$ and classical phase space $(x,k)$. Allows geometric optics approximation (ray tracing) to emerge from wave optics in $\hbar \to 0$ limit.
- **Code Reference**: [wigner.py](../src/physics/wigner.py#L110) - `WignerTransformer.compute_wigner_1d()`  
  [WIGNER_HOLOGRAPHY_DEEP_DIVE.md](../docs/WIGNER_HOLOGRAPHY_DEEP_DIVE.md) - Full derivation and snowman scenario
- **Physical Justification**: Wigner's original 1932 formulation; foundational to quantum statistical mechanics and semiclassical optics.

#### **Angular Spectrum Method (ASM)**
- **Colloquial**: "Fourier-based wave propagation"
- **Formal**: Plane wave decomposition propagator
- **Mathematical Definition**:
  $$U(x, y, z+\Delta z) = \mathcal{F}^{-1}\left\{ \mathcal{F}\{U(x,y,z)\} \cdot H(f_x, f_y, \Delta z) \right\}$$
  where transfer function:
  $$H(f_x, f_y, \Delta z) = \exp\left(ikz\sqrt{1 - (\lambda f_x)^2 - (\lambda f_y)^2}\right)$$
- **Why It Exists**: Efficiently propagates wavefronts through free space via FFT. Exact solution to paraxial wave equation.
- **Code Reference**: [wave_optics.py](../src/physics/wave_optics.py#L54) - `AngularSpectrumSolver.propagate()`
- **Physical Justification**: Rayleigh-Sommerfeld diffraction formula in Fourier domain; exact for monochromatic fields.

---

## Level 2: Geometric Optics / Symplectic Geometry (Discrete)

**Domain**: Rays, eikonal equation, symplectic manifolds  
**Characteristic Scale**: Object size >> λ, phase space dimension reduction  
**Computational Feasibility**: **Efficient** with contribution manifold collapse

### Core Terminology

#### **Wormhole**
- **Colloquial**: "Symplectic teleportation through a primitive"
- **Formal**: Symplectic transport map on phase space boundary
- **Mathematical Definition**:
  $$\Phi_P: T^*(\partial P_{in}) \to T^*(\partial P_{out})$$
  Maps cotangent bundle (position+momentum) from input boundary to output boundary, preserving symplectic form $\omega = dp \wedge dx$.
- **Why It Exists**: Primitives (Potato) in HegriVRU are **source-agnostic**—they don't store where light came from, only how it transforms phase space. Wormhole is this transformation.
- **Code Reference**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L438) - `HopfieldLayer` implements associative memory routing (wormhole memory)
- **Physical Justification**: Liouville's theorem—symplectic volume preserved in Hamiltonian flow. Wormhole is discrete Hamiltonian map.

#### **Potato**
- **Colloquial**: "A primitive that doesn't care where light came from"
- **Formal**: Source-agnostic scattering primitive
- **Mathematical Definition**:
  $$P: (x_{in}, \omega_{in}) \mapsto (x_{out}, \omega_{out}) \quad \text{independent of source history}$$
  Boundary condition $\partial P$ defines input/output surfaces, but interior is **memoryless** (Markov property).
- **Why It Exists**: Traditional ray tracing carries source information (e.g., "this ray started at light 3"). HegriVRU's backward causality erases source identity—only **boundary conditions** matter. Potato is maximally source-agnostic primitive.
- **Code Reference**: CSG primitives in [csg_primitive.py](../src/primitives/csg_primitive.py)
- **Physical Justification**: Optical reciprocity + linearity; boundary value problem solvability (Dirichlet/Neumann conditions sufficient).

#### **Contribution Manifold**
- **Colloquial**: "The thin shell of light paths that actually matter"
- **Formal**: Low-measure subset of phase space dominating integral
- **Mathematical Definition**:
  $$M^\varepsilon = \left\{ (x, \omega, t) : \int_{\text{path}} \delta\theta \, ds \leq \varepsilon \right\}$$
  where $\delta\theta$ is angular deviation from stationary phase path. **Key result (Theorem 2.1)**:
  $$\text{measure}(M^\varepsilon) = O(\varepsilon^{-2}) \quad \text{vs naive } O(\varepsilon^{-5})$$
  Dimensional collapse from 5D (x,y,z,θ,φ) to effective 2D manifold.
- **Why It Exists**: Stationary phase approximation—integrals dominated by paths where phase varies slowly. Most of 5D light transport phase space contributes negligibly; only thin manifold $M^\varepsilon$ matters.
- **Code Reference**: [README.md](../README.md) Theorem 2.1, [discovery/manifold_3d.py](../src/discovery/manifold_3d.py)
- **Physical Justification**: Method of stationary phase; WKB approximation; Fermat's principle (light takes extremal paths).

---

## Level 3: Neural Computation (Learned Approximation)

**Domain**: SIREN, Hopfield networks, oracle scheduling  
**Characteristic Scale**: Latent dimension d=256, training iterations  
**Computational Feasibility**: **Real-time** via GPU parallelism

### Core Terminology

#### **SIREN (Sinusoidal Implicit Neural Representation)**
- **Colloquial**: "Sinusoidal neural net for high-frequency detail"
- **Formal**: Periodic activation implicit function
- **Mathematical Definition**:
  $$\phi(x; \theta) = \sin\left(\omega_0 W_n \left( \cdots \sin(\omega_0 W_1 x + b_1) \cdots \right) + b_n\right)$$
  with $\omega_0 = 30$ (frequency scale), typically 5 layers, 256 hidden units.
- **Why It Exists**: Standard ReLU networks struggle with high-frequency functions (spectral bias toward low frequencies). Sinusoidal activations naturally represent oscillatory EM fields.
- **Code Reference**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L20) - `SirenLayer`  
  [HOLOGRAPHIC_WORKFLOW.md](../docs/HOLOGRAPHIC_WORKFLOW.md) - Architecture details
- **Physical Justification**: EM fields are inherently oscillatory ($E \sim e^{ikx}$); sinusoidal basis aligns with physical prior.

#### **Hopfield Router**
- **Colloquial**: "Associative memory for light path retrieval"
- **Formal**: Energy-based content-addressable memory
- **Mathematical Definition**:
  $$E(Q, K) = -\beta Q K^T \quad \Rightarrow \quad \text{softmax}(E) \cdot V$$
  where $Q$ = query (Eye demand), $K$ = keys (stored wormhole states), $V$ = values (routed outputs). Energy minimization retrieves stored pattern.
- **Why It Exists**: Wormholes store phase space transformations. Hopfield layer implements **wormhole memory**—given Eye query, retrieve matching stored transport map.
- **Code Reference**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L438) - `HopfieldLayer`  
  [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md) - Wormhole memory explanation
- **Physical Justification**: Least-action principle analogue; minimum energy configuration in associative memory corresponds to stationary phase path in optics.

#### **Oracle Retirement Threshold**
- **Colloquial**: "When to stop asking physics and trust the neural net"
- **Formal**: Convergence criterion for oracle scheduling
- **Mathematical Definition**:
  $$\text{PSNR} > 50 \text{ dB} \implies \text{retire oracle (stop calling wave optics)}$$
  Peak Signal-to-Noise Ratio measures reconstruction quality; 50 dB ≈ visually indistinguishable.
- **Why It Exists**: Wave optics is expensive (convolution integrals). Initially, oracle provides ground truth; as SIREN converges, oracle calls become wasteful. Retirement threshold balances accuracy vs cost.
- **Code Reference**: Oracle scheduling in training scripts (e.g., [train_hologram_v2.py](../train_hologram_v2.py))  
  [HOLOGRAPHIC_WORKFLOW.md](../docs/HOLOGRAPHIC_WORKFLOW.md) - Retirement criteria
- **Physical Justification**: Occam's razor—don't compute exact physics when learned approximation is indistinguishable.

#### **Norn Sirens (Urður / Verðandi / Skuld)**
- **Colloquial**: "Past / Present / Future temporal operators from Norse mythology"
- **Formal**: Encoder / Router / Decoder in dual-headed architecture
- **Mathematical Definition**:
  - **Urður (siren-backward trunk)**: $h_{past} = \text{Encoder}(\text{Dwarf}_{illumination})$
  - **Verðandi (Hopfield router)**: $h_{present} = \text{Hopfield}(h_{past}, \text{Eye}_{query})$
  - **Skuld (siren-forward head)**: $\text{Observable} = \text{Decoder}(h_{present})$
  
  All operate in **causal-backward** rendering mode (demand from Eye).
- **Why It Exists**: Maps neural architecture roles to temporal structure. Urður encodes past (source state), Verðandi routes present (Hamiltonian evolution), Skuld decodes future (measurement outcome).
- **Code Reference**: [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) trunk, L438 Hopfield, L500+ head  
  [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md) - Norn analogy explanation
- **Physical Justification**: Time evolution operator decomposition; encoder-router-decoder is universal function approximator structure.

---

## Cross-Level Relationships

### Quantum → Wave
- **Wigner Distribution** bridges: $|\psi(x)\rangle \xrightarrow{WDF} W(x,k)$
- Quantum vibe encoding approximates infinite $\mathcal{H}$ via neural compression
- Shimmerbox collapse: $\rho_{pure} \to \rho_{mixed}$ induces classical field $E(\mathbf{r})$

### Wave → Geometric
- **Stationary phase** (WKB): Wave integral $\to$ Ray path (Fermat's principle)
- Green's function → Eikonal equation in $\lambda \to 0$ limit
- Wigner → Liouville (classical phase space) when $W \geq 0$ everywhere

### Geometric → Neural
- **Contribution manifold** collapse: 5D phase space → 2D effective dimension
- Symplectic wormhole → Hopfield memory (discrete transport map)
- Potato boundary conditions → SIREN implicit surface

### Why Neural? (Dimensional Argument)
$$\text{Direct simulation: } O(\varepsilon^{-5}) \text{ DOF (intractable)}$$
$$\text{Contribution manifold: } O(\varepsilon^{-2}) \text{ DOF (tractable but expensive)}$$
$$\text{Neural latent: } O(1) \text{ DOF (fixed } d=256 \text{, real-time)}$$

Heisenberg uncertainty: $\Delta x \Delta p \geq \hbar/2$ implies we **cannot** know full quantum state anyway. Neural encoding captures accessible information within physical limits.

---

## Term Migration Rules

When discussing terminology:
1. **Always specify abstraction level** ("quantum-level shimmerbox", "wave-level Green's", "geometric wormhole", "neural SIREN")
2. **Don't mix levels without bridging**: E.g., don't say "SIREN simulates quantum states"—correct is "SIREN encodes quantum vibe (latent approximation of $|\psi\rangle$)"
3. **Physical justification required**: When introducing Level 3 (neural), explain **why** Level 0-2 is intractable
4. **Mathematical precision**: Colloquial terms must map to formal definitions with equations

---

## Visual Summary

```
Level 0: QUANTUM MECHANICS
├─ Quantum Vibe: ℰ(|ψ⟩) ∈ ℝ²⁵⁶
├─ Shimmerbox: ρ_pure → ρ_mixed (measurement)
└─ Causality ↔ Uncertainty: Δx Δp ≥ ℏ/2

Level 1: WAVE OPTICS / FIELD THEORY
├─ Green's Function: G(r,r') = e^(ik|r-r'|)/(4π|r-r'|)
├─ Dyadic Green's: 𝔾 (vectorial propagator)
├─ Wigner Distribution: W(x,k) (phase space bridge)
└─ Angular Spectrum: H(f_x,f_y,Δz) (Fourier propagation)

Level 2: GEOMETRIC OPTICS / SYMPLECTIC
├─ Wormhole: Φ_P: T*(∂P_in) → T*(∂P_out)
├─ Potato: Source-agnostic primitive
└─ Contribution Manifold: M^ε, measure O(ε⁻²)

Level 3: NEURAL COMPUTATION
├─ SIREN: sin(ω₀·x) activations, ω₀=30
├─ Hopfield Router: E(Q,K) = -β QK^T (wormhole memory)
├─ Oracle Retirement: PSNR > 50 dB threshold
└─ Norn Sirens: Urður/Verðandi/Skuld (encoder/router/decoder)
```

---

## Examples of Correct Usage

### ✅ Correct (Level-Aware)
```python
# Quantum-level encoding
quantum_vibe = siren_backward_trunk(dwarf_state)  # ℰ(|ψ⟩)

# Wave-level propagation
field = green_function_convolve(source, sensor)  # G*J

# Geometric-level routing
routed = hopfield_wormhole_retrieve(eye_query, stored_maps)  # Φ_P

# Neural-level inference
observable = siren_forward_head(routed)  # nn-forward pass
```

### ❌ Incorrect (Level Confusion)
```python
# WRONG: Mixing quantum and neural without bridging
psi = siren.forward(x)  # SIREN doesn't output |ψ⟩, it outputs latent vibe!

# WRONG: Claiming neural is exact physics
green = neural_net(source)  # Green's is wave-level; neural approximates it

# WRONG: No justification for approximation
# Missing: "Why not compute exact G? Because O(ε⁻⁵) intractable."
```

---

*Last updated: 2025-12-02*  
*Related: [CAUSALITY_DISAMBIGUATION.md](CAUSALITY_DISAMBIGUATION.md), [FIELD_THEORY.md](FIELD_THEORY.md), [NEURAL_UNCERTAINTY.md](NEURAL_UNCERTAINTY.md)*
