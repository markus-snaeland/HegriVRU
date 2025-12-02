# HegriVRU Terminology Quick Reference Card

**📌 Keep this open while coding/documenting!**

---

## ⚠️ CRITICAL RULE: Never Use Bare "Forward"

| ❌ WRONG | ✅ CORRECT | Context |
|----------|------------|---------|
| `forward_propagate()` | `field_forward_propagate()` | Physics time evolution |
| `forward_trace()` | `causal_backward_trace()` | HegriVRU rendering (sensor→source) |
| `forward_pass()` | `nn_forward_pass()` | Neural network inference |
| `forward_siren()` | `siren_forward_head()` | Decoder toward Eye |

**Exception**: PyTorch's `def forward(self, ...)` is standard convention (OK to use)

---

## 🎯 Abstraction Level Quick Check

When mentioning a term, specify its level:

| Level | Terms | Example Usage |
|-------|-------|---------------|
| **L0: Quantum** | Quantum Vibe, Shimmerbox, Causality↔Uncertainty | "The **quantum-level** shimmerbox collapses ρ_pure → ρ_mixed" |
| **L1: Wave** | Green's, Wigner, ASM, Dyadic | "The **wave-level** Green's function G(r,r') propagates fields" |
| **L2: Geometric** | Wormhole, Potato, Contribution Manifold | "The **geometric** wormhole Φ_P preserves symplectic form" |
| **L3: Neural** | SIREN, Hopfield, Oracle Retirement, Norn | "The **neural** SIREN approximates quantum vibe encoding" |

---

## 📐 Key Equations Cheat Sheet

### Quantum (L0)
```
Quantum Vibe:        ℰ: ℋ → ℝ²⁵⁶
Shimmerbox:          ρ_pure → ρ_mixed = Σ P_m ρ P_m
Uncertainty:         Δx Δp ≥ ℏ/2
```

### Wave Optics (L1)
```
Green's Function:    G(r,r') = e^(ik|r-r'|) / (4π|r-r'|)
Wigner Distribution: W(x,k) = (1/2π)∫ψ(x+ξ/2)ψ*(x-ξ/2)e^(-ikξ)dξ
Angular Spectrum:    H(f_x,f_y,Δz) = exp(ikz√(1-(λf)²))
```

### Geometric (L2)
```
Wormhole:            Φ_P: T*(∂P_in) → T*(∂P_out), Φ*ω = ω
Contribution Manifold: M^ε, measure = O(ε⁻²)
```

### Neural (L3)
```
SIREN:               φ(x) = sin(ω₀W_n(...sin(ω₀W₁x)...)), ω₀=30
Hopfield:            E(Q,K) = -βQK^T
Oracle Retirement:   PSNR > 50 dB
```

---

## 🔗 Code Location Quick Jumps

**Need to find implementation?** → [CODE_CROSS_REFERENCE.md](terminology/CODE_CROSS_REFERENCE.md)

Common lookups:
- **SIREN Layer**: [neural_hologram.py:20](src/manifold_engine/distillery/neural_hologram.py#L20)
- **Hopfield Router**: [neural_hologram.py:438](src/manifold_engine/distillery/neural_hologram.py#L438)
- **Green's Function**: [greens_demo.py:45](greens_demo.py#L45)
- **Wigner Transform**: [wigner.py:110](src/physics/wigner.py#L110)
- **Angular Spectrum**: [wave_optics.py:54](src/physics/wave_optics.py#L54)

---

## 💬 Common Terminology Mistakes

### ❌ Mistake 1: Mixing Abstraction Levels
```python
# WRONG: "SIREN simulates quantum wavefunction"
# CORRECT: "SIREN encodes quantum vibe (latent approximation of |ψ⟩)"
```

### ❌ Mistake 2: Confusing Causality Direction
```python
# WRONG: "HegriVRU uses forward rendering"
# CORRECT: "HegriVRU operates in causal-backward mode (sensor→source demand)"
```

### ❌ Mistake 3: Missing Physical Justification
```python
# WRONG: "We use neural nets because they're fast"
# CORRECT: "Heisenberg uncertainty limits accessible info to O(10⁶) DOF; 
#          neural encoding captures this within O(10²) parameters"
```

---

## 🎨 Metaphor → Formal Mapping

| Metaphor | Formal Term | Math |
|----------|-------------|------|
| "Quantum vibe" | Latent wavefunction encoding | ℰ: ℋ → ℝ²⁵⁶ |
| "Shimmerbox" | Measurement decoherence operator | ρ → Σ P_m ρ P_m |
| "Wormhole" | Symplectic transport map | Φ: T*∂P → T*∂P |
| "Potato" | Source-agnostic primitive | Boundary-only dependence |
| "Dwarf" | Mobile light emitter | Runtime source |
| "Eye" | Backward causality sensor | Measurement basis |

---

## 📚 Where to Read More

| Question | Document | Section |
|----------|----------|---------|
| What does "forward" mean? | [CAUSALITY_DISAMBIGUATION.md](terminology/CAUSALITY_DISAMBIGUATION.md) | All |
| What level is this term? | [ABSTRACTION_LEVELS.md](terminology/ABSTRACTION_LEVELS.md) | Quick Reference |
| How does Green's work? | [FIELD_THEORY.md](terminology/FIELD_THEORY.md) | §1-3 |
| Why use neural nets? | [NEURAL_UNCERTAINTY.md](terminology/NEURAL_UNCERTAINTY.md) | §1-2 |
| Where's the proof? | [MATHEMATICAL_FOUNDATIONS.md](terminology/MATHEMATICAL_FOUNDATIONS.md) | By theorem |
| Where's the code? | [CODE_CROSS_REFERENCE.md](terminology/CODE_CROSS_REFERENCE.md) | Summary Table |

---

## 🔍 Validation Checklist

Before committing code:

- [ ] No bare "forward" (use prefixed terms)
- [ ] Abstraction level specified in comments
- [ ] Physical justification cited (if using neural approximation)
- [ ] Code cross-reference updated (if new implementation)
- [ ] Run `python validate_terminology.py`

---

## 🚀 Quick Start for New Contributors

1. **Read**: [terminology/README.md](terminology/README.md) (5 min overview)
2. **Critical**: [CAUSALITY_DISAMBIGUATION.md](terminology/CAUSALITY_DISAMBIGUATION.md) (understand "forward")
3. **Navigate**: Use [CODE_CROSS_REFERENCE.md](terminology/CODE_CROSS_REFERENCE.md) to find code
4. **Validate**: Run `python validate_terminology.py` before commits

---

## 📞 Still Confused?

1. Search [CODE_CROSS_REFERENCE.md](terminology/CODE_CROSS_REFERENCE.md) for term
2. Check abstraction level in [ABSTRACTION_LEVELS.md](terminology/ABSTRACTION_LEVELS.md)
3. Read formal definition with equations
4. Jump to code implementation
5. See examples in documentation

**Example workflow**: "What's Hopfield?" → CODE_CROSS_REFERENCE.md → "Level 3: Neural" → [neural_hologram.py:438](src/manifold_engine/distillery/neural_hologram.py#L438) → Read implementation

---

*Last updated: 2025-12-02*  
*Print this! Tape to monitor! Save lives!* 🦸
