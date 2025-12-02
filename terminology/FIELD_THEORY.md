# Field Theory Foundations

## Green's Functions and Electromagnetic Propagation

This document formalizes HegriVRU's wave optics foundation, particularly the **Green's function exploration** that enables holographic rendering.

---

## 1. Green's Function: The Fundamental Propagator

### 1.1 Mathematical Definition

The **Green's function** $G(\mathbf{r}, \mathbf{r}')$ is the fundamental solution to the Helmholtz equation:

$$(\nabla^2 + k^2) G(\mathbf{r}, \mathbf{r}') = -\delta(\mathbf{r} - \mathbf{r}')$$

where:
- $k = 2\pi/\lambda$ is the wave number
- $\delta(\mathbf{r} - \mathbf{r}')$ is the Dirac delta (point source at $\mathbf{r}'$)

**Solution** (outgoing wave boundary condition):
$$G(\mathbf{r}, \mathbf{r}') = \frac{e^{ik|\mathbf{r} - \mathbf{r}'|}}{4\pi|\mathbf{r} - \mathbf{r}'|}$$

This represents a spherical wave emanating from point $\mathbf{r}'$.

### 1.2 Physical Interpretation

$G(\mathbf{r}, \mathbf{r}')$ is the **complex field amplitude** at $\mathbf{r}$ due to a **monochromatic point source** at $\mathbf{r}'$ with unit strength.

- **Amplitude decay**: $1/|\mathbf{r} - \mathbf{r}'|$ (inverse distance)
- **Phase accumulation**: $k|\mathbf{r} - \mathbf{r}'|$ (proportional to optical path length)

### 1.3 Convolution Integral (Field Superposition)

For an arbitrary source distribution $J(\mathbf{r}')$ on surface $S$ (e.g., the Dwarf's illumination), the total field is:

$$E(\mathbf{r}) = \int_S J(\mathbf{r}') G(\mathbf{r}, \mathbf{r}') \, dS'$$

This is **Huygens' principle in rigorous form**: every point on the source surface acts as a secondary spherical wave source, and fields superpose linearly.

---

## 2. Dyadic Green's Function: Vectorial Generalization

### 2.1 Why Dyadic?

Scalar Green's $G$ treats field as scalar (ignores polarization). Real electromagnetic fields are **vectors** $\mathbf{E}$, satisfying:

$$\nabla \times (\nabla \times \mathbf{E}) - k^2 \mathbf{E} = i\omega\mu_0 \mathbf{J}$$

The **dyadic Green's function** $\overleftrightarrow{G}(\mathbf{r}, \mathbf{r}')$ is a $3 \times 3$ tensor solving:

$$\nabla \times (\nabla \times \overleftrightarrow{G}) - k^2 \overleftrightarrow{G} = \overleftrightarrow{I} \delta(\mathbf{r} - \mathbf{r}')$$

where $\overleftrightarrow{I}$ is the identity tensor.

### 2.2 Explicit Form

$$\overleftrightarrow{G}(\mathbf{r}, \mathbf{r}') = \left[ \overleftrightarrow{I} + \frac{1}{k^2}\nabla\nabla \right] G(\mathbf{r}, \mathbf{r}')$$

where $G$ is the scalar Green's function. This accounts for:
- **Longitudinal** component (along $\mathbf{r} - \mathbf{r}'$): $\nabla\nabla G$ term
- **Transverse** component (perpendicular): $\overleftrightarrow{I} G$ term

### 2.3 Vector Field Convolution

$$\mathbf{E}(\mathbf{r}) = k^2 \int_V \overleftrightarrow{G}(\mathbf{r}, \mathbf{r}') \cdot \mathbf{J}(\mathbf{r}') \, dV'$$

Dyadic formulation preserves **polarization coupling**—critical for holographic interference where phase **and** polarization matter.

---

## 3. Green's Theorem and Boundary Formulation

### 3.1 Green's Second Identity (Integral Theorem)

For scalar fields $u$ and $v$ in volume $V$ with boundary $\partial V$:

$$\int_V (u\nabla^2 v - v\nabla^2 u) dV = \oint_{\partial V} \left( u\frac{\partial v}{\partial n} - v\frac{\partial u}{\partial n} \right) dS$$

### 3.2 Application to Wave Equation

Set $u = E(\mathbf{r})$ (field), $v = G(\mathbf{r}, \mathbf{r}')$ (Green's function):

$$E(\mathbf{r}) = \oint_{\partial V} \left( E(\mathbf{r}') \frac{\partial G}{\partial n'} - G \frac{\partial E}{\partial n'} \right) dS'$$

This is the **Kirchhoff-Helmholtz integral**—field inside volume determined entirely by **boundary values** $E|_{\partial V}$ and $\partial E/\partial n|_{\partial V}$.

### 3.3 Potato Connection

This boundary formulation is why **Potato** primitives work:
- Interior of primitive is irrelevant (can be "potato-shaped")
- Only **boundary conditions** matter: $E|_{\partial P}$ and $\partial E/\partial n|_{\partial P}$
- Source-agnostic: Don't need to know **how** boundary state arose, only **what** it is

---

## 4. Wigner Distribution: Bridging Wave and Geometric Optics

### 4.1 Definition and Physical Meaning

The **Wigner distribution function** represents the field in **phase space** (position $x$ **and** momentum $k$ simultaneously):

$$W(x, k) = \frac{1}{2\pi} \int_{-\infty}^{\infty} \psi\left(x + \frac{\xi}{2}\right) \psi^*\left(x - \frac{\xi}{2}\right) e^{-ik\xi} \, d\xi$$

- **Marginals**:
  - $\int W(x,k) dk = |\psi(x)|^2$ (spatial intensity)
  - $\int W(x,k) dx = |\tilde{\psi}(k)|^2$ (momentum/angular spectrum)

- **Interpretation**: $W(x,k)$ is **not** a true probability (can be negative!), but approximates "density of light rays at position $x$ with wavevector $k$".

### 4.2 Evolution: Liouville Equation (Field-Forward in Time)

Wigner evolves via **quantum Liouville equation**:

$$\frac{\partial W}{\partial t} + \frac{k}{m}\frac{\partial W}{\partial x} - \frac{\partial V}{\partial x}\frac{\partial W}{\partial k} = 0$$

In free space ($V=0$), this reduces to:
$$\frac{\partial W}{\partial t} + v_g \frac{\partial W}{\partial x} = 0$$

where $v_g = k/m$ is group velocity. This is **field-forward** propagation (time evolution).

### 4.3 Semiclassical Limit: Wigner → Ray Tracing

In the limit $\hbar \to 0$ (or $\lambda \to 0$):
- $W(x,k) \to \delta(k - k_{\text{classical}}(x))$ (rays with definite momentum)
- Liouville equation → Hamilton's equations (ray optics)

**Key Insight**: Geometric optics (rays, wormholes) emerges as **stationary phase approximation** of wave optics (Wigner, Green's).

---

## 5. Angular Spectrum Method (ASM): Fourier Propagation

### 5.1 Plane Wave Decomposition

Any field $U(x, y, z_0)$ at plane $z = z_0$ can be decomposed into plane waves:

$$U(x, y, z_0) = \int\int A(f_x, f_y) e^{2\pi i(f_x x + f_y y)} \, df_x df_y$$

where $A(f_x, f_y) = \mathcal{F}\{U(x,y,z_0)\}$ is the **angular spectrum**.

### 5.2 Free-Space Propagation

Each plane wave component propagates independently:

$$A(f_x, f_y, z_0 + \Delta z) = A(f_x, f_y, z_0) \cdot H(f_x, f_y, \Delta z)$$

where the **transfer function** is:

$$H(f_x, f_y, \Delta z) = \exp\left( ikz\sqrt{1 - (\lambda f_x)^2 - (\lambda f_y)^2} \right)$$

- **Propagating waves**: $(\lambda f_x)^2 + (\lambda f_y)^2 < 1$ → Real exponential (oscillatory phase)
- **Evanescent waves**: $(\lambda f_x)^2 + (\lambda f_y)^2 > 1$ → Imaginary exponential (exponential decay)

### 5.3 Algorithm

1. **Fourier transform** source field: $A(f_x, f_y) = \text{FFT}\{U(x,y,z_0)\}$
2. **Multiply** by transfer function: $A' = A \cdot H(\Delta z)$
3. **Inverse Fourier transform**: $U(x,y,z_0+\Delta z) = \text{IFFT}\{A'\}$

**Computational Cost**: $O(N^2 \log N)$ for $N \times N$ grid (FFT-limited).

### 5.4 Code Implementation

**Location**: [wave_optics.py](../src/physics/wave_optics.py#L54)

```python
def propagate(self, field: torch.Tensor, dz: float) -> torch.Tensor:
    """Field-forward propagation via Angular Spectrum Method."""
    spectrum = torch.fft.fft2(field)
    transfer = self.compute_transfer_function(dz)
    propagated_spectrum = spectrum * transfer
    return torch.fft.ifft2(propagated_spectrum).real
```

---

## 6. Relationship to HegriVRU Architecture

### 6.1 Oracle Role

The **wave optics oracle** provides **ground truth** via Green's convolution or ASM:

$$E_{\text{oracle}}(\mathbf{r}) = \int_S J(\mathbf{r}') G(\mathbf{r}, \mathbf{r}') dS'$$

During training, SIREN learns to approximate:

$$E_{\text{SIREN}}(\mathbf{r}; \theta) \approx E_{\text{oracle}}(\mathbf{r})$$

Once $\text{PSNR}(E_{\text{SIREN}}, E_{\text{oracle}}) > 50 \text{ dB}$, oracle is **retired** (no longer called).

### 6.2 Why Green's Functions Enable HegriVRU

1. **Linearity**: Superposition allows decomposing complex scenes into primitives (Potatoes)
2. **Boundary formulation**: Kirchhoff integral → only boundary matters (source-agnostic)
3. **Reciprocity**: $G(\mathbf{r}, \mathbf{r}') = G(\mathbf{r}', \mathbf{r})$ → **backward causality** equivalent to forward (swap source/sensor roles)

### 6.3 Backward Causality via Green's Reciprocity

Standard rendering: Source $\mathbf{r}'$ → Field $E(\mathbf{r})$ at sensor:
$$E(\mathbf{r}) = \int J(\mathbf{r}') G(\mathbf{r}, \mathbf{r}') dS'$$

HegriVRU (backward): Sensor $\mathbf{r}$ demands field → Adjust source $J(\mathbf{r}')$:
$$J(\mathbf{r}') \propto \int E_{\text{target}}(\mathbf{r}) G(\mathbf{r}', \mathbf{r}) dS$$

Reciprocity $G(\mathbf{r}, \mathbf{r}') = G(\mathbf{r}', \mathbf{r})$ ensures physical consistency.

---

## 7. Green's Exploration: Validation and Demos

### 7.1 Discrete Green's Summation

**File**: [greens_demo.py](../greens_demo.py#L45)

Discrete approximation for $N$ point sources:

$$E(\mathbf{r}) \approx \sum_{i=1}^N J_i \frac{e^{ik|\mathbf{r} - \mathbf{r}_i|}}{4\pi|\mathbf{r} - \mathbf{r}_i|}$$

**Validation**: Compare against analytic solutions (e.g., dipole, Gaussian beam).

### 7.2 README_GREENS Documentation

**File**: [README_GREENS.md](../README_GREENS.md)

Documents:
- Green's function convolution formula
- Numerical integration schemes
- Convergence tests (mesh refinement)
- Comparison with ASM (Fourier vs spatial domain)

---

## 8. Key Equations Summary

### Helmholtz Equation
$$(\nabla^2 + k^2) E = -J$$

### Scalar Green's Function
$$G(\mathbf{r}, \mathbf{r}') = \frac{e^{ik|\mathbf{r} - \mathbf{r}'|}}{4\pi|\mathbf{r} - \mathbf{r}'|}$$

### Dyadic Green's Function
$$\overleftrightarrow{G} = \left[ \overleftrightarrow{I} + \frac{1}{k^2}\nabla\nabla \right] G$$

### Kirchhoff-Helmholtz Integral
$$E(\mathbf{r}) = \oint_{\partial V} \left( E \frac{\partial G}{\partial n'} - G \frac{\partial E}{\partial n'} \right) dS'$$

### Wigner Distribution
$$W(x,k) = \frac{1}{2\pi}\int \psi\left(x+\frac{\xi}{2}\right)\psi^*\left(x-\frac{\xi}{2}\right)e^{-ik\xi}d\xi$$

### Liouville Evolution (Field-Forward)
$$\frac{\partial W}{\partial t} + \frac{k}{m}\frac{\partial W}{\partial x} - \frac{\partial V}{\partial x}\frac{\partial W}{\partial k} = 0$$

### Angular Spectrum Transfer Function
$$H(f_x, f_y, \Delta z) = \exp\left(ikz\sqrt{1 - (\lambda f_x)^2 - (\lambda f_y)^2}\right)$$

---

## 9. Cross-References

### Documentation
- [README_GREENS.md](../README_GREENS.md): Green's exploration validation
- [WIGNER_HOLOGRAPHY_DEEP_DIVE.md](../docs/WIGNER_HOLOGRAPHY_DEEP_DIVE.md): Wigner bridge details
- [MANIFESTO.md](../docs/MANIFESTO.md): Wave optics layer philosophy

### Code
- [wave_optics.py](../src/physics/wave_optics.py#L54): `AngularSpectrumSolver.propagate()`
- [wigner.py](../src/physics/wigner.py#L110): `WignerTransformer.compute_wigner_1d()`
- [greens_demo.py](../greens_demo.py#L45): Discrete Green's summation
- [dyadic_greens.py](../src/physics/dyadic_greens.py): Vector propagator (if exists)

### Related Terminology
- [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md): Level 1 (Wave Optics)
- [CAUSALITY_DISAMBIGUATION.md](CAUSALITY_DISAMBIGUATION.md): field-forward vs causal-backward
- [MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md): Derivations (to be created)

---

*Last updated: 2025-12-02*  
*See also: [ABSTRACTION_LEVELS.md](ABSTRACTION_LEVELS.md#level-1-wave-optics--field-theory-continuous) for terminology hierarchy*
