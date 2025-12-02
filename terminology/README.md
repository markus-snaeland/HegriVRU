# HegriVRU Terminology System

## Overview

This directory contains the **formal terminology system** for HegriVRU, mapping colloquial/metaphorical language to rigorous mathematical definitions and code implementations.

**Purpose**: Provide unambiguous terminology for AI agents, cross-disciplinary collaboration, and scientific rigor.

---

## Quick Start

### For AI Agents
1. **Start with**: [CAUSALITY_DISAMBIGUATION.md](CAUSALITY_DISAMBIGUATION.md) - Critical "forward" semantic conflict
2. **Then read**: [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md) - 4-level physics hierarchy
3. **Navigate code**: [CODE_CROSS_REFERENCE.md](CODE_CROSS_REFERENCE.md) - Terminology → file:line mappings

### For Physicists
1. **Theory**: [FIELD_THEORY.md](FIELD_THEORY.md) - Green's functions, Wigner bridge, ASM
2. **Derivations**: [MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md) - Rigorous proofs
3. **Justification**: [NEURAL_UNCERTAINTY.md](NEURAL_UNCERTAINTY.md) - Why neural approximations

### For ML/Graphics Engineers
1. **Architecture**: [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md#level-3-neural-computation) - SIREN, Hopfield
2. **Implementation**: [CODE_CROSS_REFERENCE.md](CODE_CROSS_REFERENCE.md) - Direct code links
3. **Why physics matters**: [NEURAL_UNCERTAINTY.md](NEURAL_UNCERTAINTY.md) - Physical grounding

---

## Document Structure

### 1. [CAUSALITY_DISAMBIGUATION.md](CAUSALITY_DISAMBIGUATION.md) ⚠️ **CRITICAL**

**The "Forward" Semantic Collision**

"Forward" has **four incompatible meanings** in HegriVRU:

| Prefix | Meaning | Example |
|--------|---------|---------|
| **field-forward** | Physics time evolution (t→t+Δt) | Maxwell equations, wave propagation |
| **causal-forward** | Source→Sensor photon path | Path tracing, photon mapping |
| **causal-backward** | Sensor→Source demand (**HegriVRU's approach**) | Backward ray tracing, demand routing |
| **nn-forward** | Neural network inference | Forward pass, prediction |
| **siren-forward** | Decoder toward Eye (future) | Skuld (Future Norn), observable |
| **siren-backward** | Encoder from Dwarf (past) | Urður (Past Norn), state encoder |

**Critical Rule**: Always prefix. Never use bare "forward" in code/docs.

**Why This Matters**: At the quantum measurement boundary (shimmerbox), physics time flows **field-forward** while HegriVRU operates in **causal-backward** mode, creating potential for catastrophic theoretical confusion.

---

### 2. [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md)

**The Four-Level Physics Hierarchy**

```
Level 0: QUANTUM MECHANICS
├─ Quantum Vibe: ℰ(|ψ⟩) ∈ ℝ²⁵⁶
├─ Shimmerbox: ρ_pure → ρ_mixed
└─ Causality ↔ Uncertainty: Δx Δp ≥ ℏ/2

Level 1: WAVE OPTICS / FIELD THEORY
├─ Green's Function: G(r,r') = e^(ik|r-r'|)/(4π|r-r'|)
├─ Wigner Distribution: W(x,k) (phase space bridge)
└─ Angular Spectrum: H(f_x,f_y,Δz) (Fourier propagation)

Level 2: GEOMETRIC OPTICS / SYMPLECTIC
├─ Wormhole: Φ_P: T*(∂P_in) → T*(∂P_out)
├─ Potato: Source-agnostic primitive
└─ Contribution Manifold: M^ε, measure O(ε⁻²)

Level 3: NEURAL COMPUTATION
├─ SIREN: sin(ω₀·x) activations
├─ Hopfield Router: E(Q,K) = -β QK^T
└─ Norn Sirens: Urður/Verðandi/Skuld
```

**Key Insight**: Each level has distinct mathematical formalism. Never mix levels without explicit bridging (e.g., Wigner bridges Level 0 → Level 1).

---

### 3. [FIELD_THEORY.md](FIELD_THEORY.md)

**Wave Optics Foundations**

Rigorous treatment of:
- **Green's Functions**: Helmholtz equation solution, convolution integral
- **Dyadic Green's**: Vector propagator (polarization-aware)
- **Wigner Distribution**: Quantum → classical bridge via phase space
- **Angular Spectrum Method**: Fourier-domain propagation (FFT-based)
- **Green's Theorem → Huygens**: Kirchhoff integral derivation

**Key Equations**:
$$E(\mathbf{r}) = \int_S J(\mathbf{r}') G(\mathbf{r}, \mathbf{r}') dS'$$
$$W(x,k) = \frac{1}{2\pi}\int \psi(x+\xi/2)\psi^*(x-\xi/2)e^{-ik\xi}d\xi$$

**Why This Matters**: Green's reciprocity $G(\mathbf{r}, \mathbf{r}') = G(\mathbf{r}', \mathbf{r})$ justifies backward causality rendering (swap source/sensor roles).

---

### 4. [NEURAL_UNCERTAINTY.md](NEURAL_UNCERTAINTY.md)

**Why Neural Networks? The Intractability Argument**

| Approach | Degrees of Freedom | Computational Feasibility |
|----------|-------------------|---------------------------|
| **Direct Quantum** | O(ε⁻⁵) ≈ 10¹⁸ | **IMPOSSIBLE** (exabytes of memory) |
| **Contribution Manifold** | O(ε⁻²) ≈ 10⁶ | Tractable but expensive |
| **Neural Encoding** | O(1) = 256 | **REAL-TIME** (kilobytes) |

**Physical Justification**: Heisenberg uncertainty $\Delta x \Delta p \geq \hbar/2$ means we **cannot access** full quantum state anyway. Neural encoding captures all **physically accessible information** within measurement constraints.

**Key Results**:
- Contribution manifold (Theorem 2.1): 5D → 2D effective dimension
- SIREN capacity: 260K parameters >> 65K required for 2D manifold
- Oracle retirement: PSNR > 50 dB (sub-perceptual accuracy)

---

### 5. [MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md)

**Rigorous Proofs**

Complete derivations for:
1. **Wigner from wave mechanics**: Reality, marginals, Liouville evolution
2. **Green's Theorem → Huygens**: Kirchhoff-Helmholtz integral
3. **Symplectic invariance**: Hamiltonian flow preserves $\omega = dp \wedge dx$
4. **Contribution manifold measure**: O(ε⁻²) via Morse theory
5. **SIREN universal approximation**: Fourier completeness for periodic activations

**Literature References**:
- Wigner (1932), Moyal (1949) - Quantum phase space
- Jackson (1999) - Classical Electrodynamics (Green's functions)
- Arnold (1989) - Symplectic geometry
- Sitzmann+ (2020) - SIREN paper

---

### 6. [CODE_CROSS_REFERENCE.md](CODE_CROSS_REFERENCE.md)

**Terminology → Implementation Mapping**

Precise file:line links for all terms:

| Term | File | Line | Function |
|------|------|------|----------|
| Quantum Vibe | neural_hologram.py | 165 | `siren_backward_trunk()` output |
| Green's Function | greens_demo.py | 45 | `compute_field_greens()` |
| Wigner Distribution | wigner.py | 110 | `WignerTransformer.compute_wigner_1d()` |
| Angular Spectrum | wave_optics.py | 54 | `AngularSpectrumSolver.propagate()` |
| Wormhole | neural_hologram.py | 438 | `HopfieldLayer` (memory) |
| SIREN | neural_hologram.py | 20 | `SirenLayer` |
| Oracle Retirement | train_hologram_v2.py | 150 | PSNR check |

**Usage**: AI agents can navigate directly from concept to code.

---

## Core Terminology Quick Reference

### Quantum Level (Level 0)
- **Quantum Vibe**: Latent wavefunction encoding $\mathcal{E}: \mathcal{H} \to \mathbb{R}^{256}$
- **Shimmerbox**: Measurement-induced decoherence $\rho_{pure} \to \rho_{mixed}$
- **Causality ↔ Uncertainty**: Heisenberg constraint justifies selective routing

### Wave Optics (Level 1)
- **Green's Function**: EM propagator $G(\mathbf{r}, \mathbf{r}') = \frac{e^{ik|\mathbf{r}-\mathbf{r}'|}}{4\pi|\mathbf{r}-\mathbf{r}'|}$
- **Wigner Distribution**: Phase space bridge $W(x,k)$
- **Angular Spectrum Method**: Fourier propagation $H(f_x, f_y, \Delta z)$

### Geometric Optics (Level 2)
- **Wormhole**: Symplectic transport $\Phi_P: T^*(\partial P) \to T^*(\partial P)$
- **Potato**: Source-agnostic primitive (boundary-only)
- **Contribution Manifold**: O(ε⁻²) effective dimension

### Neural Computation (Level 3)
- **SIREN**: Periodic activations $\sin(\omega_0 x)$, ω₀=30
- **Hopfield Router**: Energy-based retrieval $E(Q,K) = -\beta QK^T$
- **Oracle Retirement**: PSNR > 50 dB threshold
- **Norn Sirens**: Urður (past encoder) / Verðandi (present router) / Skuld (future decoder)

### Cross-Cutting
- **Dwarf**: Mobile light source (runtime-adjustable)
- **Eye**: Sensor/observer (defines measurement basis, backward causality demand origin)

---

## Usage Rules

### 1. Always Specify Abstraction Level
❌ **BAD**: "The wormhole stores the field"  
✅ **GOOD**: "The geometric wormhole (symplectic map) is approximated by Level 3 Hopfield memory"

### 2. Never Use Bare "Forward"
❌ **BAD**: `def forward_propagate(field):`  
✅ **GOOD**: `def field_forward_propagate(field):` or `def causal_backward_trace(demand):`

### 3. Bridge Levels Explicitly
❌ **BAD**: "SIREN simulates quantum states"  
✅ **GOOD**: "SIREN encodes quantum vibe (latent approximation of $|\psi\rangle$ via Level 0→3 compression)"

### 4. Cite Physical Justification
❌ **BAD**: "Neural nets are faster"  
✅ **GOOD**: "Heisenberg uncertainty limits accessible information; neural encoding captures all measurable data within O(10²) DOF"

---

## Migration Guidelines

When moving to `github.com/markushp/HegriVRU`:

1. **Enforce prefixed terminology**: Linter rules reject bare "forward"
2. **Cross-reference all docs**: Link terminology → code in every README
3. **AI agent onboarding**: Point LLMs to this directory first
4. **Peer review checklist**: Verify abstraction level correctness

---

## Contribution Workflow

### Adding New Terminology

1. **Determine abstraction level** (0-3)
2. **Write formal definition** in ABSTRACTION_LEVELS.md
3. **Add mathematical derivation** in MATHEMATICAL_FOUNDATIONS.md (if needed)
4. **Map to code** in CODE_CROSS_REFERENCE.md
5. **Check for semantic conflicts** (update CAUSALITY_DISAMBIGUATION.md if needed)

### Updating Existing Terms

1. **Update all 6 documents** (maintain consistency)
2. **Verify code cross-references** (line numbers may shift)
3. **Update related documentation** in `docs/`

---

## Terminology Lineage

### Colloquial → Formal → Mathematical → Code

**Example: "Shimmerbox"**

1. **Colloquial** (docs/LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md):  
   "The shimmerbox is where light decides whether to shimmer toward the Eye"

2. **Formal** (terminology/ABSTRACTION_LEVELS.md):  
   "Measurement-induced decoherence operator"

3. **Mathematical** (terminology/MATHEMATICAL_FOUNDATIONS.md):  
   $\rho_{pure} = |\psi\rangle\langle\psi| \xrightarrow{P_m} \rho_{mixed} = \sum_m P_m \rho P_m$

4. **Code** (terminology/CODE_CROSS_REFERENCE.md):  
   [retinal_sensor.py](../src/primitives/retinal_sensor.py#L100) - Flux integration (measurement)

---

## Related Documentation

### Core Theory
- [MANIFESTO.md](../docs/MANIFESTO.md) - Philosophical foundation
- [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md) - Quantum vibe, Norn sirens
- [WIGNER_HOLOGRAPHY_DEEP_DIVE.md](../docs/WIGNER_HOLOGRAPHY_DEEP_DIVE.md) - Wigner bridge details

### Workflows
- [HOLOGRAPHIC_WORKFLOW.md](../docs/HOLOGRAPHIC_WORKFLOW.md) - SIREN architecture, oracle retirement
- [LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md](../docs/LIGHT_ROUTING_AND_SELECTIVE_CAUSALITY.md) - Cast of characters

### README Files
- [README.md](../README.md) - Contribution manifold Theorem 2.1
- [README_GREENS.md](../README_GREENS.md) - Green's function validation
- [README_CACHING.md](../README_CACHING.md) - Oracle caching strategy

---

## FAQ

### Q: Why so much formalism?
**A**: HegriVRU integrates quantum mechanics, wave optics, symplectic geometry, and neural networks. Without rigorous definitions, terms become ambiguous across disciplines (e.g., "forward" means opposite things in physics vs rendering).

### Q: Can I use colloquial terms in code comments?
**A**: Yes, but always cross-reference formal definition. Example:
```python
# Quantum vibe: latent wavefunction encoding ℰ(|ψ⟩) ∈ ℝ²⁵⁶
# See: terminology/ABSTRACTION_LEVELS.md#quantum-vibe
vibe = siren_backward_trunk(dwarf_state)
```

### Q: What if I find a term not documented here?
**A**: 
1. Search existing docs (`docs/`, `README*.md`)
2. If novel, propose addition via PR (follow "Adding New Terminology" workflow)
3. If ambiguous, flag for CAUSALITY_DISAMBIGUATION.md review

### Q: How do I cite this in papers?
**A**: 
- Repository: `github.com/markushp/HegriVRU`
- Terminology system: `HegriVRU/terminology/` directory
- Specific terms: Reference ABSTRACTION_LEVELS.md + equation numbers

---

## Version History

- **2025-12-02**: Initial terminology system established
  - Created 6 core documents
  - Formalized 4-level abstraction hierarchy
  - Resolved "forward" semantic collision
  - Mapped 15+ terms to code locations

---

## Contact

For terminology questions or proposals:
- **Repository**: github.com/markushp/HegriVRU (migration in progress)
- **Legacy**: github.com/markus-snaeland/hegri
- **Issues**: Use GitHub issue tracker with `terminology` label

---

*"Form itself is boundary. All complexity lives in sharp edges."* — [MANIFESTO.md](../docs/MANIFESTO.md)

*Last updated: 2025-12-02*
