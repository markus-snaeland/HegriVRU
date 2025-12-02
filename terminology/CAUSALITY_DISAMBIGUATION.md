# Causality Disambiguation Guide

## Critical Issue: The "Forward" Semantic Collision

The term **"forward"** has **four incompatible meanings** in HegriVRU, creating potential for catastrophic theoretical errors when integrating quantum field theory, backward ray tracing, and neural computation.

---

## The Four Meanings of "Forward"

| Prefix | Context | Meaning | Direction | Examples |
|--------|---------|---------|-----------|----------|
| **field-forward** | Physics/Time | Time evolution t→t+Δt | Always future | Maxwell equations, wave propagation, causality cone |
| **causal-forward** | Rendering/Photon | Source→Sensor photon path | Light travels from emitter to detector | Path tracing, photon mapping, radiosity |
| **causal-backward** | Rendering/Demand | Sensor→Source demand path | **HegriVRU's approach** | Backward ray tracing, demand-driven routing |
| **nn-forward** | Neural Computation | Input→Output inference | Data flow through layers | Forward pass, prediction, encoding |
| **nn-backward** | Neural Computation | Gradient ∂L/∂θ flow | Backpropagation | Gradient descent, error attribution |
| **siren-forward** | Architecture/Role | Decoder toward Eye | Toward future measurement | Skuld (Future Norn), observable decoder |
| **siren-backward** | Architecture/Role | Encoder from Dwarf | From past illumination | Urður (Past Norn), state encoder |

---

## Where Causality Lines Blur

### 1. **Quantum Measurement Boundary (Shimmerbox)**

The **shimmerbox** is where:
- **Physics time** flows field-forward (t→t+Δt via Schrödinger equation)
- **Causality** operates causal-backward (Eye defines measurement basis, propagates demand toward source)
- **Wavefunction collapse** is instantaneous (no time arrow in projection operator $|\psi\rangle \to |m\rangle\langle m|\psi\rangle$)

**Critical Rule**: At the shimmerbox, distinguish:
- **Field-forward evolution**: $|\psi(t+dt)\rangle = e^{-iHdt/\hbar}|\psi(t)\rangle$ (always toward future)
- **Causal-backward measurement**: Eye at $t_{measure}$ defines basis, demand traces back to $t_{emit}$ (backward in rendering logic)
- **Collapse timing**: Measurement operator acts at single instant (no "forward" or "backward")

```python
# AMBIGUOUS (BAD):
def forward_propagate(psi, dt):  # Forward in time? Forward causality? Forward pass?
    return evolve(psi, dt)

# CLEAR (GOOD):
def field_forward_propagate(psi, dt):  # Explicit: time evolution
    """Evolve wavefunction forward in time via Schrödinger equation."""
    return torch.matmul(time_evolution_operator(dt), psi)

def causal_backward_trace(eye_basis, source):  # Explicit: demand routing
    """Trace light demand backward from Eye measurement to Dwarf source."""
    return shimmerbox.route(eye_basis, source)
```

### 2. **Dual-Headed Siren Architecture**

The **Norn Sirens** use "forward" and "backward" to describe **what they look at**, NOT causality direction:

| Siren | Norn Name | Role | "Forward" Meaning | Causality Direction |
|-------|-----------|------|-------------------|---------------------|
| **Backward Siren** | Urður (Past) | Encoder trunk | Looks **backward** toward Dwarf (source) | causal-backward (Eye→Dwarf demand) |
| **Hopfield Router** | Verðandi (Present) | Memory | Hamiltonian evolution (no direction) | N/A (timeless routing) |
| **Forward Siren** | Skuld (Future) | Decoder head | Looks **forward** toward Eye (sensor) | causal-backward (Eye→Dwarf demand) |

**Critical Rule**: Both sirens operate in **causal-backward** rendering mode. Their "forward/backward" names refer to temporal orientation (past/future), NOT causality direction.

```python
# AMBIGUOUS (BAD):
backward_siren = TrunkEncoder()  # Backward causality? Backward pass?
forward_siren = HeadDecoder()    # Forward causality? Forward pass?

# CLEAR (GOOD):
siren_backward_trunk = DwarfEncoder()  # Explicit: encodes from past illumination (Urður)
siren_forward_head = EyeDecoder()      # Explicit: decodes toward future measurement (Skuld)
# Both operate in causal-backward rendering (demand-driven from Eye)
```

### 3. **Wigner Distribution Bridge**

The **Wigner function** $W(x,k)$ bridges position and momentum in **phase space**, creating ambiguity:

$$W(x,k) = \frac{1}{2\pi}\int \psi(x+\xi/2)\psi^*(x-\xi/2)e^{-ik\xi}d\xi$$

- **Space coordinate x**: No inherent "forward" (bidirectional axis)
- **Momentum k**: Defines **field-forward** propagation direction (positive k = propagating right)
- **Wigner evolution**: Flows **field-forward** in time via Liouville equation

**Critical Rule**: Wigner's k-axis defines field-forward propagation, but HegriVRU uses it in causal-backward mode (Eye measures W, demands source adjustment).

```python
# AMBIGUOUS (BAD):
def wigner_forward(psi):  # Forward in k-space? Forward in time? Forward causality?
    return wigner_transform(psi)

# CLEAR (GOOD):
def wigner_compute_phase_space(psi):  # No directional bias
    """Compute Wigner distribution W(x,k) from wavefunction ψ(x)."""
    return wigner_transform(psi)

def field_forward_liouville_evolve(W, H, dt):  # Explicit: time evolution
    """Evolve Wigner distribution forward in time via Liouville equation."""
    return W + dt * poisson_bracket(W, H)

def causal_backward_wigner_demand(eye_W_target, source):  # Explicit: demand routing
    """Route Wigner target from Eye backward to source for adjustment."""
    return shimmerbox.route_wigner(eye_W_target, source)
```

---

## Mandatory Prefixing Rules

### **ALWAYS USE PREFIXED TERMS** in:
1. Function names
2. Variable names (when semantic ambiguity possible)
3. Documentation/comments explaining flow
4. Code reviews discussing direction

### **NEVER USE BARE "FORWARD"** in:
1. Rendering pipeline code (use `causal_forward` or `causal_backward`)
2. Physics simulation code (use `field_forward`)
3. Neural network code (use `nn_forward` or `nn_backward`)
4. Siren architecture code (use `siren_forward` or `siren_backward`)

### **Linter Enforcement** (future):
```python
# Reject bare "forward" in function names
def forward_propagate(...):  # ❌ LINT ERROR: Ambiguous "forward" - use field_forward/causal_backward/nn_forward

# Accept prefixed terms
def field_forward_propagate(...):  # ✅ PASS
def causal_backward_trace(...):    # ✅ PASS
def nn_forward_pass(...):          # ✅ PASS
```

---

## HegriVRU's Fundamental Causality Direction

**HegriVRU operates in BACKWARD CAUSALITY mode** (sensor→source demand-driven rendering):

1. **Eye defines measurement basis** → Projects demand onto source
2. **Shimmerbox routes demand backward** → Selective causality filter
3. **Dwarf receives demand** → Adjusts illumination
4. **Light propagates field-forward in time** → But rendering logic is causal-backward

This is **opposite** of traditional forward path tracing (source→sensor), but **consistent** with physics (light always travels field-forward in time, regardless of rendering direction).

---

## Key Equations with Directional Clarity

### Field-Forward Time Evolution (Physics)
$$|\psi(t+dt)\rangle = e^{-iHdt/\hbar}|\psi(t)\rangle \quad \text{(always toward future)}$$

### Causal-Backward Demand Routing (HegriVRU)
$$\text{Dwarf}_{adjustment} = \text{Shimmerbox}(\text{Eye}_{demand}, \text{Dwarf}_{current}) \quad \text{(backward from sensor)}$$

### NN-Forward Inference (Neural)
$$\mathbf{y} = f_{NN}(\mathbf{x}; \theta) \quad \text{(input → output)}$$

### NN-Backward Gradient (Neural)
$$\frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial \mathbf{y}} \frac{\partial f_{NN}}{\partial \theta} \quad \text{(error → weights)}$$

### Siren-Forward Decoder (Architecture)
$$\text{Observable} = \text{Skuld}(\text{Hopfield}_{state}) \quad \text{(toward Eye measurement)}$$

### Siren-Backward Encoder (Architecture)
$$\text{Hopfield}_{state} = \text{Urður}(\text{Dwarf}_{illumination}) \quad \text{(from past source)}$$

---

## Examples of Correct Usage

### Example 1: Time Evolution vs Rendering
```python
# Field-forward time evolution (physics)
psi_future = field_forward_schrodinger_evolve(psi_now, dt=1e-15)

# Causal-backward demand routing (rendering)
dwarf_adjustment = causal_backward_shimmer_route(eye_demand, dwarf_current)

# Both happen simultaneously: physics time flows forward, rendering demand flows backward
```

### Example 2: Neural Network Training
```python
# NN-forward pass (inference)
prediction = nn_forward_pass(siren_backward_trunk(dwarf_state))

# NN-backward pass (gradient)
loss.backward()  # Implicitly nn_backward - standard PyTorch convention OK
optimizer.step()
```

### Example 3: Siren Dual Heads
```python
# Siren-backward trunk: encodes from Dwarf (past illumination, Urður)
encoded_state = siren_backward_trunk(dwarf_illumination)

# Hopfield router: present Hamiltonian (Verðandi)
routed_state = hopfield_router(encoded_state, eye_query)

# Siren-forward head: decodes toward Eye (future measurement, Skuld)
observable = siren_forward_head(routed_state)

# All operate in causal-backward rendering mode (demand from Eye)
```

---

## Cross-Reference to Code

| Term | Implementation | Line | Context |
|------|----------------|------|---------|
| `field_forward` | [wave_optics.py](../src/physics/wave_optics.py#L54) | L54 | `AngularSpectrumSolver.propagate()` time evolution |
| `causal_backward` | [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L500) | L500 | Eye→Dwarf demand routing in Hopfield |
| `nn_forward` | [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) | L165 | SIREN forward pass inference |
| `siren_backward` | [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L165) | L165 | Trunk encoder from Dwarf (Urður) |
| `siren_forward` | [neural_hologram.py](../src/manifold_engine/distillery/neural_hologram.py#L500) | L500+ | Head decoder toward Eye (Skuld) |

---

## Summary

**The critical insight**: "Forward" is not a single concept but **four orthogonal dimensions**:
1. **Time arrow** (field-forward: always future)
2. **Causality direction** (causal-backward: HegriVRU's demand-driven approach)
3. **Data flow** (nn-forward: input→output)
4. **Temporal role** (siren-forward: toward future measurement)

**Where causality lines blur**: At the quantum measurement boundary (shimmerbox), physics time flows field-forward while rendering demand flows causal-backward, and the wavefunction collapse is instantaneous (no time direction). This requires **extreme precision** in terminology to avoid theoretical errors.

**Enforcement**: Always prefix. Never use bare "forward" in code or documentation without context-specific prefix.

---

*Last updated: 2025-12-02*  
*Related: [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md), [FIELD_THEORY.md](FIELD_THEORY.md), [QUANTUM_LIGHT_COROLLARY.md](../docs/QUANTUM_LIGHT_COROLLARY.md)*
