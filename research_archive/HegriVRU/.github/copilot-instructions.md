# HegriVRU - Volumetric Rendering Codebase Instructions

## Project Overview
HegriVRU is a **theoretical physics-driven volumetric rendering engine** implementing a novel "Manifold Paradigm" with holographic distillation. The codebase prioritizes **mathematical correctness over optimization**, serving as a proof-of-concept for deterministic, infinite-resolution rendering through continuous field theory.

## Three Implementation Variants

### 1. **poc.py** - Holographic Distillation Pipeline (Primary)
- **Purpose**: Self-contained proof-of-concept for the complete 5-phase holographic workflow
- **Architecture**: Pure PyTorch, CPU-based, analytical solutions
- **Use case**: Validating theory, debugging physics, generating publication-quality visualizations
- **Run**: `.\.venv\Scripts\python.exe poc.py`

### 2. **manifold.py** - GPU-Accelerated Tensor Core
- **Purpose**: Batched ray tracing with hardware acceleration
- **Architecture**: PyTorch with CUDA support, uses `RayBundle` abstraction for vectorized operations
- **Key pattern**: Quadratic formula solved in batch for exact circle intersections
- **Device selection**: Auto-detects `torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- **Run**: `.\.venv\Scripts\python.exe manifold.py`

### 3. **hegriVRU.py** - Real-time Interactive Renderer
- **Purpose**: Live GUI visualization with mouse interaction
- **Architecture**: Taichi GPU kernels (`ti.init(arch=ti.gpu)`) with real-time SDF evaluation
- **Features**: Drag primitives with mouse, mode switching (SDF/δθ/flow/material), 1024x1024 resolution
- **Modes**: Press '1' (SDF), '2' (angular stability), '3' (material), '4' (flow lines)
- **Run**: `.\.venv\Scripts\python.exe hegriVRU.py`

## Core Architecture (The Three Pillars)

### 1. **Material Field** - Continuous matter properties (refractive index, absorption, scattering)
- Implementation: Neural texture fields (MLP/SIREN networks) for high-frequency detail preservation
- See: `MaterialField` protocol in whitepaper, neural hologram in `poc.py`

### 2. **Volume Function** - Probability of existence (SDF/density fields)
- Implementation: Analytic primitives (`AnalyticCircle`, `AnalyticTriangle`, `AnalyticBox` in `poc.py`)
- Gradient defines surface normal: `n = -∇Φ / ||∇Φ||`
- See: `IPrimitiveAnchor.phi()` methods

### 3. **Routing Manifold** - Hardware-acceleratable optical path lookup
- Replaces iterative ray marching with deterministic vector field queries
- Key metric: **δθ (angular stability)** - drives sampling density via "ticket price" metaphor
- See: `IPrimitiveAnchor.route_cone()` implementations, `RoutingTensor` dataclass

## Data Structures (Technical Spec Section 1)

### RayBundle / WavePacket (manifold.py)
```python
@dataclass
class RayBundle:
    origins: Tensor[N, 2]           # World space positions (FP32)
    directions: Tensor[N, 2]        # Normalized mean vectors
    intensities: Tensor[N, 1]       # Spectral energy
    active_mask: Tensor[N, 1]       # Boolean (True = ray still flying)
```
- **Not a ray** - a probabilistic volume of energy (cone of causality)
- Structure-of-Arrays layout for GPU coalescing
- Used in manifold.py for batched physics

### RoutingTensor (poc.py, manifold.py)
```python
@dataclass
class RoutingTensor:
    theta_out: Tensor[B, 1]         # Exit direction
    delta_theta: Tensor[B, 1]       # Angular divergence (the "anchor")
    normal: Tensor[B, 2]            # Surface gradient ∇Φ
    x_entry: Tensor[B, 2]           # Entry point (for datasets)
```
- Output of `route_cone()` - deterministic physics result
- `delta_theta` is the **ticket price** that drives sampling density
- Conservative bound: never underestimate complexity

### ConeBundle (poc.py)
```python
@dataclass
class ConeBundle:
    origins: Tensor[B, 2]           # Batch positions
    directions: Tensor[B, 2]        # Unit direction vectors
    theta_c: Tensor[B, 1]           # Central angle
    delta_theta: Tensor[B, 1]       # Cone spread (ε)
```
- Represents uncertainty/spread around mean direction
- High `delta_theta` triggers fidelity amplifier (super-sampling)

## Critical Patterns & Conventions

### Tensor Shape Conventions
- **Always use `torch.tensor().repeat(N, 1)` instead of `torch.full((N, 2), [x, y])`** - PyTorch's `full()` only accepts scalar fill values
- Position/direction tensors: `[Batch, 2]` for 2D, `[Batch, 3]` for 3D
- Angular data: `[Batch, 1]` to preserve dimensions for broadcasting
- Example from fixes: `torch.tensor([[px, retina_y]], dtype=torch.float32).repeat(10, 1)` ✓

### Rotation Operations
- 2D rotations must handle batched operations - check `angle.dim() > 0 and angle.shape[0] > 1`
- Use element-wise multiplication for batched rotations, not tensor construction with variables
- See corrected `rotate_2d()` in `poc.py` lines 44-57

### Cross Products in 2D
- **PyTorch's `torch.cross()` requires 3D vectors** - use manual 2D cross product formula instead
- Pattern: `edge[0] * diff[:, 1] - edge[1] * diff[:, 0]` for signed distance
- See: `AnalyticTriangle.phi()` implementation

### CSG (Constructive Solid Geometry) Physics
- Boolean operations apply to **optical routing logic**, not just geometry
- CSG subtraction removes refractive properties: `CSGSubtraction(circle, tri)` creates "diamond cut" air cavity
- Conservative δθ propagation: `δθ_composite = max(δθ_A, δθ_B) + InteractionPenalty`
- **hegriVRU.py implementation**: `CSGNode` tree with `owner()` method to determine which primitive controls material at a point
- **manifold.py pattern**: Composition via density masking - `valid_hit_mask = mask_lens & (density_cutter < 0.5)`
- See: `CSGUnion`, `CSGSubtraction` classes in `poc.py`

### Refraction Physics Patterns
- **Snell's Law**: Vectorized in `solve_refraction()` (manifold.py) - handles entering/exiting, TIR detection
- **Entering vs Exiting**: `cos_i = -dot(N, I)` → if negative, flip normal (ray is inside)
- **Critical angle**: `k = 1 - eta² * (1 - cos_i²)` → if k < 0, total internal reflection
- **GRIN materials**: Radial gradient in `Circle.material()` - `n = n_center - (n_center - n_edge) * (d/r)²`
- See: `solve_refraction()` in manifold.py, `Circle.route()` in hegriVRU.py

### Ray Intersection Patterns
- **Quadratic formula**: For circles, solve `at² + bt + c = 0` where `a=1`, `b=2*dot(D,L)`, `c=|L|²-r²`
- **Batch processing**: All rays intersect simultaneously via tensor operations
- **Edge cases**: Use `epsilon = 1e-4` to avoid self-intersection, clamp discriminant to avoid NaN
- **Hit selection**: Pick smallest positive `t > epsilon` from `t1, t2` candidates
- See: `CircleManifold.intersect()` in manifold.py, `AnalyticCircle.route_cone()` in poc.py

### Neural Network Patterns
- **No `nn.Sin()` in PyTorch** - use `nn.Tanh()` or custom activation layers
- Coordinate-based MLPs: Input `[x, y, theta_in]` → Output `[theta_out, delta_theta]`
- See: `LightNeuralHologram` class (lines 257-266 in `poc.py`)

## The Holographic Distillation Pipeline (5 Phases)

**Reference**: "HOLOGRAPHIC DISTILLATION VIA CONTRIBUTION MANIFOLDS.md" - complete mathematical treatment

1. **Manifold Discovery** (Theorem 2.1 - Exact Query Set)
   - Reverse cone tracing from retina to build contribution manifold M^ε
   - Only queries that can reach the sensor are included
   - Achieves dimensional collapse: O(ε^-2) vs full 5D plenoptic space
   - Implementation: `discover_manifold()` in poc.py

2. **Importance Sampling** (Theorem 3.1 - Optimal Stratification)
   - Structured sampling via ρ_i = sin²α / r² · |n-1| (circle-specific)
   - Allocates samples proportional to angular divergence (δθ)
   - Proves variance bound: Var[R] ≤ C·ε²/N
   - Implementation: `adaptive_sample()` with importance measure tables

3. **Neural Distillation** (Theorem 4.1 - Representation Bound)
   - Train lightweight MLP on sampled routing data
   - Constraints: Conservative δθ (never underestimate complexity), Eikonal |∇θ|=1
   - Proves O(ε^-3 log(1/δ)) parameter sufficiency
   - Implementation: `distill_hologram()` with `LightNeuralHologram` class

4. **Holographic Baking** (Theorem 5.1 - Perfect Static Hologram)
   - Collapse network to tensor lookup on M^ε arc
   - For analytic primitives: 6D tensor slab on algebraic surfaces
   - Zero approximation error relative to neural model
   - Implementation: `bake_hologram()` - currently 1D slice, extendable to 6D

5. **Plenoptic Query** (Section 6 - Zero-Neural Runtime)
   - Deterministic render via baked tensor interpolation
   - Single memory fetch per direction - O(1) physics lookup
   - No rays, no Monte Carlo, no denoising
   - Implementation: `render_2d()` with `query_baked()`

**Key Insight**: This is not training - it's **compression**. We're finding the minimal data structure to answer every possible query within ε.

## Development Workflow

### Environment Setup
```powershell
# Always use virtual environment Python
.\.venv\Scripts\python.exe poc.py
# NOT: python poc.py (uses system Python without dependencies)
```

### Dependencies
- Core: `torch`, `numpy`, `scipy`, `matplotlib`
- GPU acceleration: `taichi` (for `hegriVRU.py` real-time renderer)
- Install: `pip install torch numpy scipy matplotlib taichi`

### Device Selection Patterns
- **manifold.py**: Auto-detects CUDA - `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- **hegriVRU.py**: Forces GPU via Taichi - `ti.init(arch=ti.gpu)` (switch to `ti.cpu` for debugging)
- **poc.py**: CPU-only for analytical validation
- Tensors must be moved to device: `torch.tensor(..., device=DEVICE)`

### Interactive GUI (hegriVRU.py)
- **Mouse controls**: Click and drag to move lens primitive in real-time
- **Keyboard modes**:
  - `1` = SDF visualization (distance field)
  - `2` = δθ map (angular stability - shows where sampling is expensive)
  - `3` = Material/latent code visualization
  - `4` = Flow lines (ray paths through scene)
- **Resolution**: Hardcoded `RES = 1024` - can be changed for performance tuning
- **Taichi fields**: Use `ti.Vector.field(3, dtype=ti.f32, shape=(RES, RES))` for pixel buffer

### Visualization
- 3D plots require: `from mpl_toolkits.mplot3d import Axes3D, Poly3DCollection`
- Standard output: `poc_3d_visualization.png` (3-panel: geometry, radiance profile, surface plot)
- Use `plt.savefig()` before `plt.show()` to ensure file is saved

### Testing Theoretical Claims
The **2D testbed** (`poc.py`, `manifold.py`) validates optical physics with analytical solutions:
- Circle primitives use exact quadratic ray-sphere intersection (no approximation)
- Snell's law Jacobian: `snell_delta_theta()` computes dθ_t/dθ_i analytically
- Validate caustics appear in renders from high δθ regions (lenses, edges)
- **manifold.py**: Demonstrates batched physics with `RayBundle.create_linear_emitter()` for parallel rays
- **hegriVRU.py**: Visual debugging - flow lines (mode 4) trace actual ray paths through materials

## Key Files

### Implementation Files

- **`poc.py`**: Complete holographic distillation POC (most actively developed, self-contained)
  - 5-phase pipeline: discovery → sampling → distillation → baking → rendering
  - CPU-based, analytical validation, exports `poc_3d_visualization.png`
  - Implements all phases from "HOLOGRAPHIC DISTILLATION VIA CONTRIBUTION MANIFOLDS.md"
  
- **`manifold.py`**: GPU-accelerated 2D testbed with batched ray tracing
  - Uses `RayBundle` dataclass for vectorized operations
  - Implements exact analytic circle intersection via quadratic formula
  - Demonstrates composition via density masking
  - Auto-device selection: `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
  
- **`hegriVRU.py`**: Real-time interactive Taichi renderer
  - 1024x1024 resolution at interactive framerates
  - Mouse-draggable primitives, live mode switching
  - `CSGNode` tree for boolean operations with `owner()` resolution
  - Demonstrates all three pillars in real-time GUI

### Theoretical Documentation

- **`Volumetric Simulation Architecture_ A Unified Theoretical Framework.md`**: Complete system specification
  - Sections I-III: Core ontology (Material/Volume/Routing) with mathematical formulations
  - Section V: Deterministic Anchor theory - sampling rate formula
  - Section VII: Kinematic operators for dynamic scenes
  - Appendix A: "Wooden Goldfish" parable explaining implicit materiality
  - Appendix J: 2D testbed correspondence table
  
- **`HOLOGRAPHIC DISTILLATION VIA CONTRIBUTION MANIFOLDS.md`**: PhD-level theory
  - Theorem 2.1: Contribution Manifold completeness proof
  - Theorem 3.1: Optimal stratification - variance bound formula
  - Theorem 4.1: Representation bound - proves finite neural network sufficiency
  - Theorem 5.1: Perfect static hologram via 6D tensor baking
  - Section 8: Asymptotic complexity comparison vs path tracing
  
- **`Volumetric Engine Technical Specification.md`**: Implementation handover spec
  - Section 1: Tensor data structures (RayBundle, RoutingTensor, MaterialTensor)
  - Section 2: IPrimitiveAnchor contract - three deterministic guarantees
  - Section 3: DerivedManifold - CSG as compiler, not runtime
  - Section 4: Full distillation pipeline with code examples
  - Section 5: RetinalOracle query logic

## Common Pitfalls

1. **Don't use mesh-based thinking** - objects are continuous fields masked by volume functions
2. **Sampling is deterministic** - driven by δθ math, not stochastic methods
3. **Material ≠ Geometry** - a wooden goldfish sliced reveals wood grain interior (implicit materiality)
4. **Angular stability is the anchor** - high δθ = high sampling cost (lens focus point vs. smooth surface)
5. **2D cross products need manual formula** - torch.cross() fails on 2D vectors

## Theoretical Grounding

Every implementation decision traces to whitepaper theorems - **always consult the markdown specs before coding**:

### Core Theorems & Implementations
- **Thm 1.1** (Volumetric Arch): Snell Jacobian → `snell_delta_theta()` computes dθ_t/dθ_i
- **Thm 2.1** (Holographic): Contribution Manifold completeness → `discover_manifold()` reverse traces
- **Thm 3.1** (Holographic): Optimal stratification variance bound → importance sampling in `adaptive_sample()`
- **Thm 4.1** (Holographic): Neural representation bound → `LightNeuralHologram` architecture sufficiency
- **Thm 5.1** (Holographic): Perfect static hologram → `bake_hologram()` tensor collapse

### IPrimitiveAnchor Contract (Technical Spec Section 2)
Every primitive MUST provide three guarantees:
1. **Spatial Bound**: Conservative AABB for Sentry culling
2. **Frequency Bound**: Max gradient for Nyquist sampling
3. **Routing Determinism**: C^0 continuous or explicit discontinuity flags

### The "Ticket Price" Metaphor (Volumetric Arch Section V.3)
Sampling rate formula (deterministic, not guessed):
```
SamplingRate(x) ≥ δθ(x) · Distance(x, Sensor) / ε_angle
```
- High δθ (lens focus, edges) = expensive "ticket" = more samples
- Low δθ (smooth surface) = cheap "ticket" = fewer samples
- Implementation: Drives adaptive sampling in all three variants

### Asymptotic Complexity (Holographic Section 7)
| Metric | Path Tracing | Manifold-3D |
|--------|--------------|-------------|
| Samples/Pixel | O(10³-10⁶) Monte Carlo | O(ε^-2) ≈ O(10²) deterministic |
| Convergence | Stochastic 1/√N | Exact in limit of ε |
| Dynamic | O(N log N) BVH refit | O(1) latent interpolation |

When in doubt, consult theorem sections rather than guessing implementation.
