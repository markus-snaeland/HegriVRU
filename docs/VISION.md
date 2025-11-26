# HEGRI: The Full Vision

## Infinite Worlds, Zero Hardware Requirements

HEGRI is a physics-first neural rendering system that makes the impossible possible: **real-time wave-accurate rendering of unlimited scene complexity on any device**.

The core insight is deceptively simple:

> **Truth is expensive, but interpolation is cheap.**

We train neural networks to perfectly mimic expensive physics simulations, then deploy them for O(1) inference. The Oracle teaches; the Hologram performs.

---

## Table of Contents

1. [The Problem](#the-problem)
2. [The Solution: Holographic Distillation](#the-solution-holographic-distillation)
3. [Architecture Overview](#architecture-overview)
4. [The Four Pillars](#the-four-pillars)
5. [Training Modes](#training-modes)
6. [Infinite World System](#infinite-world-system)
7. [Dynamic Holograms](#dynamic-holograms)
8. [The Rendering Pipeline](#the-rendering-pipeline)
9. [File Formats](#file-formats)
10. [Roadmap](#roadmap)

---

## The Problem

Traditional real-time rendering faces an impossible tradeoff:

| Approach | Quality | Speed | Complexity |
|----------|---------|-------|------------|
| Ray Tracing | High | Slow | O(log N) per ray |
| Rasterization | Medium | Fast | O(N) per frame |
| Path Tracing | Perfect | Very Slow | O(N * bounces) |
| Wave Optics | Physically Exact | Extremely Slow | O(N^2) |

As scenes grow, all approaches hit walls:
- **Ray tracing**: BVH traversal becomes the bottleneck
- **Rasterization**: Draw calls and overdraw explode
- **Path tracing**: Variance requires thousands of samples
- **Wave optics**: Diffraction integrals don't scale

The gaming industry's answer has been "throw more hardware at it." RTX cards, mesh shaders, hardware ray tracing. But this is a losing battle - content complexity grows faster than hardware.

**HEGRI takes a different path: we make complexity irrelevant.**

---

## The Solution: Holographic Distillation

A hologram encodes the complete optical behavior of an object in a fixed-size representation. Look at it from any angle, with any lighting, and it reconstructs the correct image.

HEGRI applies this concept to neural networks:

```
Physical Object  ──────>  Physics Oracle  ──────>  Neural Hologram
   (Geometry)           (Exact Simulation)        (O(1) Inference)
      
   Complexity: N              O(N)                    O(1)
```

The **Physics Oracle** is the teacher:
- Runs expensive wave simulations
- Computes exact Snell refraction
- Handles diffraction via Angular Spectrum Method
- Generates ground truth routing tensors

The **Neural Hologram** is the student:
- SIREN network (sinusoidal activations)
- Learns input-output mapping of the Oracle
- Fixed parameter count regardless of object complexity
- Runs at constant time on any hardware

Once trained, the Oracle is **retired**. The hologram takes over.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           HEGRI ARCHITECTURE                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                     TRAINING TIME (Offline)                       │   │
│  │                                                                   │   │
│  │   ┌─────────────┐    ┌─────────────────┐    ┌────────────────┐  │   │
│  │   │  Geometry   │───>│  Physics Oracle │───>│ Neural Hologram│  │   │
│  │   │  (3MF/CSG)  │    │  (Symplectic)   │    │    (SIREN)     │  │   │
│  │   └─────────────┘    └─────────────────┘    └────────────────┘  │   │
│  │          │                    │                      │           │   │
│  │          │           ┌───────────────┐               │           │   │
│  │          │           │ Wave Optics   │               │           │   │
│  │          └──────────>│ (ASM + WDF)   │───────────────┘           │   │
│  │                      └───────────────┘                           │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                      RUNTIME (Real-time)                          │   │
│  │                                                                   │   │
│  │   ┌──────────────┐    ┌─────────────────┐    ┌───────────────┐   │   │
│  │   │ World Manager│───>│ Neural Holograms│───>│ Retinal Sensor│   │   │
│  │   │  (Streaming) │    │   (Inference)   │    │   (Display)   │   │   │
│  │   └──────────────┘    └─────────────────┘    └───────────────┘   │   │
│  │                                                                   │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## The Four Pillars

### Pillar 1: The 6 Covenant Invariants

Every primitive in HEGRI must satisfy these invariants to guarantee correct neural approximation:

| Invariant | Name | Constraint | Purpose |
|-----------|------|------------|---------|
| I1 | Spatial Bound | AABB containment | Culling, streaming |
| I2 | Frequency Bound | Nyquist limit | Sampling density |
| I3 | Deterministic Routing | Same in -> same out | Training stability |
| I4 | Conservative Divergence | Bounded angular spread | Anti-aliasing |
| I5 | Material Lipschitz | Smooth IOR gradients | Network learnability |
| I6 | Bounded Divergence | No singularities | Numerical stability |

These invariants are encoded in `IPrimitiveAnchor` - the contract every geometry must implement.

### Pillar 2: Wave Packet Formalism

HEGRI doesn't trace rays - it propagates **wave packets**:

```python
@dataclass
class WavePacket3D:
    origins: torch.Tensor        # [N, 3] - Position
    directions: torch.Tensor     # [N, 3] - Propagation direction
    spread_omega: torch.Tensor   # [N, 1] - Solid angle spread
    wavelengths: torch.Tensor    # [N, W] - Spectral components
    phase: torch.Tensor          # [N, 1] - Wave phase
    amplitude: torch.Tensor      # [N, W] - Spectral amplitude
    coherence_mask: torch.Tensor # [N, 1] - Coherence flag
```

Wave packets carry:
- **Position and direction** (like rays)
- **Wavelength spectrum** (color is physics, not afterthought)
- **Phase information** (enables interference)
- **Coherence state** (tracks when wave effects matter)

### Pillar 3: The Symplectic Oracle

The Oracle solves the Hamiltonian flow equations exactly:

```
H(x, p) = 1/2(|p|^2 - n^2(x)) = 0

dx/dt = p           (position evolution)
dp/dt = n * grad(n) (momentum evolution)
```

For each wave packet, the Oracle computes:
- **Next direction**: Where the photon goes after interaction
- **Geometric depth**: Distance traveled through material
- **Solid angle Jacobian**: How the beam spreads/focuses
- **Phase shift**: Optical path length contribution

This is ground truth. The neural hologram learns to replicate it.

### Pillar 4: SIREN Networks

We use **SIREN** (Sinusoidal Representation Networks) because:

1. **Periodic activations** naturally represent waves
2. **Derivatives are exact** (sin' = cos)
3. **High-frequency detail** without positional encoding
4. **Compact representation** for complex functions

Network architecture:
```
Input:  (x, y, z, dir_x, dir_y, dir_z, wavelength) - 7D
Hidden: 5 layers x 256 neurons, sin activation
Output: (out_dir_x, out_dir_y, out_dir_z, delta_omega) - 4D
```

---

## Training Modes

### Mode 1: Oracle Training (Geometric Objects)

For refractive/reflective objects with well-defined geometry:

```bash
python train_hologram.py --target lens.3mf --material Diamond --rays 1000000
```

Pipeline:
1. Load geometry (3MF, STL, or analytic CSG)
2. Generate random wave packets
3. Query Oracle for exact routing
4. Train SIREN to match Oracle outputs
5. Export .hegri file

Best for: Lenses, crystals, glass objects, mirrors, metals

### Mode 2: WDF Training (Diffractive Objects)

For objects where wave effects dominate:

```bash
python train_hologram.py --aperture double_slit --width 5um --separation 20um --use-wigner
```

Pipeline:
1. Define aperture/field at z=0
2. Propagate via Angular Spectrum Method
3. Compute Wigner Distribution Function
4. Sample rays from phase space
5. Train SIREN on phase-space samples

Best for: Apertures, gratings, holograms, thin films, DOEs

### The Wigner Bridge

The Wigner Distribution Function (WDF) bridges wave optics and geometric optics:

```
W(x, k) = Integral[ U(x + xi/2) * U*(x - xi/2) * exp(-i*k*xi) ] d_xi
```

This 4D phase-space density tells us:
- **Where** photons are (position x)
- **Which direction** they're going (momentum k)
- **How correlated** they are (interference terms)

Negative values in W represent quantum interference - regions where classical rays would be, but destructive interference cancels them.

---

## Infinite World System

### The Streaming Architecture

For open-world RPGs, we can't load everything at once. HEGRI uses hierarchical streaming:

```
┌─────────────────────────────────────────────────────────────────┐
│                    WORLD HOLOGRAM HIERARCHY                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Level 0: Object Holograms (1cm - 10m)                          │
│  ├── weapon.hegri                                                │
│  ├── potion_bottle.hegri                                         │
│  └── character_armor.hegri                                       │
│                                                                  │
│  Level 1: Chunk Holograms (16m - 64m)                           │
│  ├── chunk_0_0_0_0.hegri  (terrain patch)                       │
│  ├── chunk_1_0_0_0.hegri  (forest section)                      │
│  └── chunk_0_1_0_0.hegri  (building cluster)                    │
│                                                                  │
│  Level 2: Region Holograms (256m+)                              │
│  ├── region_mountain_range.hegri                                 │
│  └── region_distant_city.hegri                                   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### WorldHologramManager

The `WorldHologramManager` handles:

1. **Spatial Chunking**: World divided into fixed-size cells
2. **LOD Levels**: Coarser holograms for distant chunks
3. **Async Loading**: Background thread loads nearby chunks
4. **LRU Eviction**: Distant chunks unloaded to free memory
5. **Seamless Transitions**: No pop-in or loading screens

```python
manager = WorldHologramManager(config)

# Game loop
while running:
    manager.update(camera_position)
    visible = manager.get_visible_holograms(camera_pos, view_dir)
    
    for hologram in visible:
        routing = hologram.query_manifold(rays, lod)
```

### Memory Budget

With 256 cached holograms at ~100KB each:
- **Total memory**: ~25 MB for hologram weights
- **Effective coverage**: 4km x 4km at base LOD
- **Infinite extent**: Stream new chunks as player moves

Compare to traditional assets:
- Single 4K texture: 64 MB
- Character mesh: 10-50 MB
- Terrain heightmap: 16 MB

**Holograms are 100-1000x more memory efficient.**

---

## Dynamic Holograms

### The Challenge

Static holograms encode frozen geometry. But games need:
- Trees swaying in wind
- Water rippling
- Characters animating
- Day/night lighting changes
- **Full destructibility** - cut, chop, slice anything

### The Solution: Parametric Holograms

Instead of training one hologram per state, we train holograms that accept **runtime parameters**:

```python
class DynamicHologram(nn.Module):
    """
    Input: (x, y, z, dir, wavelength, time, wind_vector, temperature)
    Output: (out_dir, delta_omega)
    """
```

The network learns how geometry changes affect optical routing.

### Physics-Driven Animation

For physically plausible motion, we couple holograms with lightweight physics:

```python
class WDFBranch:
    """Tree branch with Lagrangian dynamics."""
    
    def __init__(self, length, thickness, angle_rest):
        self.length = length
        self.thickness = thickness
        self.angle_rest = angle_rest
        
        # Physics properties
        self.mass = length * thickness**2
        self.stiffness = 500.0 * thickness**4  # Area moment
        self.damping = 0.8 * self.mass
        
        # State
        self.angle = 0.0
        self.velocity = 0.0
    
    def step(self, dt, wind_torque):
        # Spring-damper integration
        restore = -self.stiffness * self.angle
        damp = -self.damping * self.velocity
        
        accel = (restore + damp + wind_torque) / self.inertia
        self.velocity += accel * dt
        self.angle += self.velocity * dt
```

The physics produces a **state vector** (angles, velocities) that modulates the hologram.

### State Compression

For complex objects (trees with 1000 branches), we compress state via PCA:

```
Full state: [angle_1, angle_2, ..., angle_1000] - 1000D
Compressed: [latent_1, latent_2, ..., latent_8] - 8D
```

The hologram is trained on compressed latents, reducing network input dimension.

### Time-Dependent CSG

Procedural geometry can change over time:

```python
class GrowingTree(ParametricCSG):
    """Tree that grows based on age and environment."""
    
    def sdf(self, position, time, sunlight, water):
        age = time * growth_rate
        trunk_radius = base_radius * log(1 + age)
        
        # Genetic branching pattern
        branches = self.fractal_branch(age, sunlight_direction)
        
        # Growth rings in wood
        ring_pattern = sin(distance_to_center * ring_frequency * age)
        
        return union(trunk, branches) + ring_pattern * ring_depth
```

The hologram learns the mapping:
```
(position, direction, wavelength, time, environment) -> optical_routing
```

### Full Destructibility: Cuts as Parameters

Every object in HEGRI can be cut, chopped, sliced, or destroyed - down to the quantum level. This isn't a special system bolted on; it's a natural consequence of parametric holograms.

**The Insight**: A cut plane is just another parameter, like wind or time.

```python
# Windmill: blade angle is a parameter
routing = windmill_hologram(ray, blade_angle=45.0)

# Tree: cut planes are parameters  
routing = tree_hologram(ray, cuts=[Plane(z=2.0, normal=UP)])
```

If a windmill can learn blade rotation (which completely changes geometry every frame), a tree can learn arbitrary cuts. Both are continuous functions over their parameter space.

**Training for Cuts**:

```python
for sample in training_samples:
    # Random cut configuration
    num_cuts = random.randint(0, max_cuts)
    cut_planes = [random_plane() for _ in range(num_cuts)]
    
    # Oracle computes exact appearance with these cuts
    routing = oracle.query(ray, cuts=cut_planes)
    
    # Hologram learns the full parameter space
    train(hologram, ray, cuts=cut_planes, target=routing)
```

The hologram learns:
- No cuts: Full object appearance
- Single cut: Two pieces, interior surface revealed
- Multiple cuts: Slices, chunks, splinters
- Interior material: Wood grain, crystal structure, metal composition
- Wave effects: Diffraction at cut edges, interference in thin slices

**Entity Splitting (Game Logic)**:

When a cut occurs, the game creates new entities:

```
Tree Entity                     
├── csg: TreeCSG(genetics, age)
├── cuts: []                    
├── transform: world position   
│                               
│  [PLAYER CHOPS AT z=2m]               
│         │                     
│         ▼                     
│                               
├── Stump Entity                    Log Entity
│   ├── csg: TreeCSG (shared)       ├── csg: TreeCSG (shared)
│   ├── cuts: [Plane(z=2, DOWN)]    ├── cuts: [Plane(z=2, UP)]
│   └── transform: original pos     └── transform: physics-driven
```

Each entity references the SAME hologram but with different cut parameters. The hologram handles rendering; the game handles physics and interaction.

**Why This Works at Quantum Level**:

Because HEGRI uses wave optics, not ray approximations:
- Cutting a thin slice creates a **diffractive element**
- The hologram learns the **interference patterns**
- Sub-wavelength cuts produce **quantum optical effects**
- All physically accurate, all O(1) at runtime

A player slicing a crystal creates actual diffraction gratings. Chopping wood reveals actual grain patterns. Shattering glass produces shards with correct caustics. The physics is in the training; the runtime is just inference.

---

## The Rendering Pipeline

### Full Pipeline

```
1. CAMERA
   └── Generate primary wave packets from sensor pixels

2. WORLD QUERY
   └── WorldHologramManager returns visible holograms

3. HOLOGRAM ROUTING (O(1) per ray)
   └── Each hologram predicts:
       - Exit direction
       - Solid angle change
       - Optical path length

4. ACCUMULATION
   └── Combine contributions weighted by:
       - Distance attenuation
       - Solid angle Jacobian
       - Spectral response

5. DISPLAY
   └── RetinalSensor integrates spectral power to RGB
```

### Performance Characteristics

| Operation | Complexity | Notes |
|-----------|------------|-------|
| Primary ray generation | O(pixels) | Parallel on GPU |
| Hologram query | O(1) | Single forward pass |
| Accumulation | O(bounces) | Typically 1-3 |
| Total | O(pixels * bounces) | Independent of scene |

For 1080p at 60 FPS:
- 2M pixels * 60 frames = 120M rays/second
- Each ray: ~1 hologram query
- Hologram query: ~10 microseconds on CPU, <1 microsecond on GPU
- **Easily achievable on any modern device**

---

## File Formats

### .hegri Format

The standard hologram export format:

```python
{
    'version': '1.0',
    'weights': OrderedDict,        # SIREN state_dict
    'bounds': {
        'min': [x, y, z],
        'max': [x, y, z]
    },
    'architecture': {
        'hidden_dim': 256,
        'num_layers': 5,
        'omega_0': 30.0
    },
    'training': {
        'mode': 'oracle' | 'wdf',
        'material': 'N-BK7',
        'psnr': 52.3,
        'mean_angular_error': 0.05,
        'num_samples': 1000000,
        'epochs': 100
    },
    'material': 'N-BK7'
}
```

### Loading a Hologram

```python
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive

hologram = NeuralHologramPrimitive.load('object.hegri')
routing = hologram.query_manifold(rays, lod)
```

---

## Roadmap

### Phase 1: Foundation (Complete)
- [x] Core contracts (IPrimitiveAnchor, ISymplecticOracle)
- [x] Wave packet data structures
- [x] Analytic primitives (sphere, box, cylinder, cone)
- [x] Oracle scheduler
- [x] NeuralHologram3D SIREN network
- [x] Basic training pipeline

### Phase 2: WDF Training (Complete)
- [x] Angular Spectrum Solver
- [x] Wigner Distribution Function (1D and 2D)
- [x] WDF ray sampling
- [x] WDF data generator
- [x] Unified training CLI

### Phase 3: Infinite Worlds (Complete)
- [x] NeuralHologramPrimitive
- [x] .hegri export format
- [x] WorldHologramManager
- [x] Chunk-based streaming
- [x] LRU cache
- [x] LOD hierarchy

### Phase 4: Dynamic Holograms (In Progress)
- [ ] DynamicHologram with temporal inputs
- [ ] WDF physics components (inductors, capacitors)
- [ ] WDFTree hierarchical physics
- [ ] State compression via PCA
- [ ] Dynamic training pipeline
- [ ] Parametric CSG with time
- [ ] **Cut planes as hologram parameters**
- [ ] **Interior material training (wood grain, crystal structure)**
- [ ] **Entity splitting on cut (game logic layer)**
- [ ] **Multi-cut parameter encoding**

### Phase 5: Production
- [ ] GPU-optimized inference
- [ ] Vulkan/WebGPU rendering backend
- [ ] Asset pipeline tools
- [ ] Editor integration
- [ ] Cloud training infrastructure

### Phase 6: The RPG
- [ ] Procedural terrain generation
- [ ] Character hologram system
- [ ] Dynamic weather/lighting
- [ ] Infinite world demo
- [ ] No-hardware-requirement validation

---

## Conclusion

HEGRI represents a fundamental shift in how we think about rendering:

**Traditional approach**: Simulate physics at render time
**HEGRI approach**: Learn physics once, deploy forever

The benefits compound:
- **Constant time**: O(1) regardless of complexity
- **Memory efficient**: Weights, not geometry
- **Hardware agnostic**: CPU or GPU, mobile or desktop
- **Physically accurate**: Wave optics, not approximations
- **Infinitely scalable**: Stream holograms, not assets

The vision is an open-world RPG where:
- Every blade of grass diffracts light correctly
- Every gem refracts with spectral dispersion
- Every surface has correct Fresnel reflections
- The world extends to the horizon with no LOD pop-in
- **Every object can be cut, chopped, or destroyed - down to quantum level**
- **Slicing a crystal creates real diffraction patterns**
- **Chopping wood reveals actual grain structure**
- It runs on a five-year-old laptop

This is not science fiction. This is HEGRI.

---

*"The best code is no code at all. The best rendering is no rendering at all - just truth, compressed."*

