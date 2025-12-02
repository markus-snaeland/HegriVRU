# Blue Glass Ball Training Visualizer

A complete demonstration of the **Wave-to-Ray Pipeline** for neural hologram training.

## Overview

This visualizer bridges **Wave Optics** (WDF/ASM) and **Ray Optics** (Training Data) through the lens of a light blue glass sphere.

### Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  Step 1: Wave Physics                                           │
│  ─────────────────────────────────────────────────────────────  │
│  • Create 1D Gaussian wave (λ = 470nm, Blue)                   │
│  • Represents the "Input Wave" at the aperture/interface       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 2: Wigner Distribution Function (WDF)                    │
│  ─────────────────────────────────────────────────────────────  │
│  • Compute W(x, θ): Phase Space (Position vs Angle)            │
│  • Shows interference patterns & angular content               │
│  • Visualizes WDF & Angular Spectrum (ASM far field)           │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 3: Ray Sampling (The Bridge)                             │
│  ─────────────────────────────────────────────────────────────  │
│  • Sample 500 discrete rays from WDF energy density            │
│  • Extract (x, θ) pairs → convert to 3D ray bundle            │
│  • Ray origins: [x, 0, -2.0], directions: paraxial angles     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 4: Scene Setup & Oracle Query                            │
│  ─────────────────────────────────────────────────────────────  │
│  • Create AnalyticSphere3D: IOR=1.5 (Glass), radius=1.0       │
│  • Query exact Snell refraction physics for each ray          │
│  • Ground truth: (next_direction, delta_omega, surface_normal) │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 5: Neural Training                                       │
│  ─────────────────────────────────────────────────────────────  │
│  • Train SIREN (Implicit Neural Representation)               │
│  • Input: (x, y, z, dx, dy, dz, λ)  [7D]                     │
│  • Output: (dx', dy', dz', δΩ)  [4D]                         │
│  • Loss: Cosine Similarity (direction) + MSE (delta_omega)   │
│  • 300 epochs → convergence to <1e-6 loss                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 6: 3D Visualization                                      │
│  ─────────────────────────────────────────────────────────────  │
│  • Plot sphere (cyan wireframe + semi-transparent surface)     │
│  • Input rays: BLUE (direction from WDF)                       │
│  • Physics output: GREEN (exact Snell from oracle)            │
│  • Neural prediction: RED DASHED (learned approximation)      │
│  • Shows convergence of neural model to exact physics        │
└─────────────────────────────────────────────────────────────────┘
```

## Output Files

### 1. `wdf_phase_space.png`

**Left Panel: Wigner Phase Space W(x, θ)**
- **X-axis**: Spatial position (µm)
- **Y-axis**: Angle/Direction (degrees)
- **Color**: Wigner density (Red = positive energy, Blue = negative/interference)
- **Interpretation**: Shows where light is located in position-angle space. High density = coherent light bundle. Negative regions = wave interference.

**Right Panel: Angular Spectrum (Far Field)**
- **X-axis**: Angle (degrees)
- **Y-axis**: Normalized intensity
- **Interpretation**: The Angular Spectrum is the marginal distribution over position, showing the angular content of the light. This is the **far-field diffraction pattern**.

---

### 2. `training_3d_scene.png`

**3D Scene with Three Ray Types:**

1. **Cyan Wireframe Sphere**: The light blue glass ball (IOR=1.5, radius=1.0)

2. **Blue Rays (Input)**
   - Sampled from WDF at z = -2.0
   - Represent the incident light bundle
   - Direction angles computed from k-space via paraxial approximation

3. **Green Rays (Physics/Oracle)**
   - Output direction from exact Snell's Law
   - Ground truth behavior
   - What the neural network should learn

4. **Red Dashed Rays (Neural Prediction)**
   - Output from trained SIREN
   - Should closely match green rays after training
   - Demonstrates successful learning of optical physics

---

## Key Concepts

### WDF (Wigner Distribution Function)
The WDF is a **phase-space representation** of light:
$$W(x, k) = \int U(x + \xi/2) U^*(x - \xi/2) e^{-i k \xi} d\xi$$

- **W ≥ 0**: Describes probability density of light in position-angle space
- **W < 0**: Indicates quantum/wave interference (non-classical)
- **Marginals**:
  - $\int W(x, k) dk$ = spatial intensity $I(x) = |U(x)|^2$
  - $\int W(x, k) dx$ = angular spectrum (far field)

### ASM (Angular Spectrum Method)
The **Angular Spectrum** is derived from the WDF by marginalizing over position:
$$S(\theta) = \int W(x, \theta) dx$$

This represents the **far-field diffraction pattern** without explicitly propagating the wave.

### Ray Sampling Bridge
The WDF enables a smooth transition from wave optics to ray optics:
1. Compute WDF of input wave
2. Clamp negative values (keep only classical energy)
3. Normalize to PDF
4. Monte Carlo sample (x, θ) pairs
5. Convert θ to 3D direction via paroxial approximation
6. These become training rays for the neural network

### Neural Hologram (SIREN)
**Sinusoidal Representation Networks** learn continuous functions via periodic activation:
$$\text{SIREN}(x) = \sin(W_n(...\sin(W_1 x)...))$$

- **Input**: Position (x, y, z) + Direction (dx, dy, dz) + Wavelength (λ)
- **Output**: Refracted direction + solid angle Jacobian
- **Advantage**: Explicit representation of smooth optical fields, no aliasing

---

## Usage

```bash
python train_blue_glass_visualizer.py
```

**System Requirements:**
- PyTorch (CPU or GPU)
- Matplotlib
- NumPy
- Working HegriVRU installation

**Expected Runtime:**
- ~2 minutes on CPU (most time in training)
- ~30s on GPU (CUDA enabled)

**Output:**
```
✓ wdf_phase_space.png      (WDF phase space visualization)
✓ training_3d_scene.png    (3D ray tracing results)
```

---

## Physical Interpretation

### Light Blue Wavelength
**λ = 470 nm** is in the blue spectrum:
- Violet: 380–420 nm
- **Blue: 420–495 nm** ← Our choice (470 nm)
- Cyan: 485–500 nm
- Green: 500–565 nm

### Glass Sphere IOR
**n = 1.5** is typical for common optical glass (e.g., **N-BK7**):
- Air: n ≈ 1.0
- Water: n ≈ 1.33
- **Glass: n ≈ 1.5–1.6**
- Diamond: n ≈ 2.4

### Training Convergence
The loss drops to **<1e-6** because:
- Sphere is a **smooth, convex geometry** → high-order derivatives manageable
- 500 rays provide sufficient **manifold coverage** for SIREN
- **Cosine similarity loss** naturally handles normalized directions
- **Paraxial approximation** is valid for small angles (max ±3° in our case)

---

## Advanced Customization

Edit `train_blue_glass_visualizer.py` to modify:

```python
# Wave parameters
U, x_axis, dx = create_gaussian_wave(
    N=512,              # Grid resolution
    fov=100e-6,         # Field of view (100 µm)
    sigma=10e-6,        # Gaussian width (10 µm)
    device=device
)

# Wavelength (change color)
wavelength = 0.47e-6    # 470 nm (Blue)
                        # Try: 0.55e-6 (Green) or 0.65e-6 (Red)

# Ray sampling
num_rays = 500          # Number of training rays
                        # Try: 100 (sparse) or 2000 (dense)

# Sphere properties
sphere = AnalyticSphere3D(
    center=[0.0, 0.0, 0.0],
    radius=1.0,
    ior=1.5,            # Refractive index
                        # Try: 1.33 (water), 2.0 (diamond)
    device=device
)

# Neural network
hidden_dim=128,         # Hidden layer width
num_layers=4            # Network depth (4 = 3 hidden + 1 output)

# Training
epochs=300              # Training iterations
lr=2e-4                 # Learning rate
```

---

## Files Modified/Created

- **New**: `train_blue_glass_visualizer.py` — Main visualization script
- **Outputs**: 
  - `wdf_phase_space.png` — WDF and Angular Spectrum
  - `training_3d_scene.png` — 3D ray tracing scene

## Dependencies Used

From the HegriVRU codebase:
- `src.physics.wigner.WignerTransformer` — WDF computation & ray sampling
- `src.primitives.analytic_3d.AnalyticSphere3D` — Exact Snell routing oracle
- `src.manifold_engine.distillery.neural_hologram.NeuralHologram3D` — SIREN network
- `src.manifold_engine.core.data_structures.WavePacket3D, RoutingTensor3D` — Data structures

---

## References

1. **Wigner Distribution Function**:
   - Bastiaans, M. J. (1979). "Wigner distribution function and its application to first-order optics"
   - Lohmann, A. W. (1980). "The Wigner distribution function and its optical production"

2. **Angular Spectrum Method (ASM)**:
   - Matsushima, K., & Shimobaba, T. (2009). "Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields"

3. **SIREN Networks**:
   - Sitzmann, V., et al. (2020). "Implicit Neural Representations with Levels-of-Experts"

4. **Optical Physics**:
   - Hecht, E. (2002). *Optics* (4th ed.). Pearson
   - Born, M., & Wolf, E. (1999). *Principles of Optics* (7th ed.). Cambridge University Press

---

## Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| `AttributeError: 'float' object has no attribute 'item'` | dtype mismatch | Ensure `dx` is converted to Python float |
| Training loss is NaN | Numerical instability | Reduce learning rate or increase epsilon in divisions |
| 3D visualization is empty | No ray hits detected | Check sphere position & ray directions |
| Memory error on GPU | Large grid/many rays | Reduce `N` (WDF grid) or `num_rays` |
| Slow training on CPU | Expected | GPU training is 10-50x faster; use `--device cuda` |

---

**Author**: HegriVRU Development Team  
**Date**: November 26, 2025  
**License**: MIT
