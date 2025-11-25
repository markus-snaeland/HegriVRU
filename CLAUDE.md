# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

HegriVRU (Hegri Volumetric Rendering Unit) is a deterministic, infinite-resolution volumetric physics engine that reimagines rendering as a **compression problem** rather than simulation. It eliminates Monte Carlo sampling, noise, and converges to mathematically guaranteed imagery by discovering and compressing the exact subset of spacetime that contributes to what an observer sees.

**Core Innovation**: Physics-first architecture where a Symplectic Oracle provides exact ground truth during training, then is permanently deleted. Runtime uses only neural holograms with zero physics computation.

## Development Commands

### Environment Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Install with optional dependencies
pip install -e ".[dev,interactive]"
```

### Running Tests
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_csg_primitive.py

# Run with verbose output
pytest -v

# Run a specific test
pytest tests/test_csg_primitive.py::test_csg_subtraction_logic
```

### Running Demos
```bash
# 3D sphere visualization
python tests/visualize_scene.py

# CSG subtraction visualization
python tests/visualize_csg.py

# Sensor-based image rendering
python tests/visualize_sensor_image.py

# Full pipeline demo
python tests/demo_full_pipeline.py
```

### Code Quality
```bash
# Format code with black
black src/ tests/

# Type checking (if needed)
mypy src/
```

## Architecture Overview

### The Physics-First Paradigm

HegriVRU follows a strict **training vs. runtime separation**:

**Training Phase (Oracle Active)**:
1. IPrimitiveAnchor (geometry) → Provides physics contracts
2. IPhysicsOracle (solver) → Provides exact ground truth
3. Manifold Discovery → Finds contribution manifold M^ε
4. Dataset Generation → Queries oracle on M^ε
5. Neural Hologram Training → Learns H_θ ≈ Oracle
6. Oracle Retirement → Validates and deletes oracle

**Runtime Phase (Physics-Free)**:
- Query H_θ(x,ω,λ) → Direct pixel values
- Zero physics computation (no ray tracing, no FDTD)
- Deterministic O(1) per pixel

### The 6 Covenant Invariants

All primitives MUST implement these to anchor neural approximations in physics:

- **I₁ (Spatial Bound)**: Conservative AABB containment
- **I₂ (Frequency Bound)**: Max spatial frequency (Nyquist limit)
- **I₃ (Routing Continuity)**: Deterministic optical routing
- **I₄ (Conservative Anchor)**: δΩ_neural ≥ δΩ_exact (critical for anti-aliasing)
- **I₅ (Lipschitz Material)**: Smooth refractive index transitions
- **I₆ (Bounded Divergence)**: No singularities almost everywhere

### The Ontological Trinity

The universe is three continuous fields (not meshes):

1. **Material Field (M)**: Infinite substance (refractive index, absorption)
2. **Volume Function (Φ)**: Existence probability mask
3. **Routing Manifold (R)**: Deterministic optical flow field

## Code Structure

```
src/
├── core/
│   ├── contracts.py          # IPrimitiveAnchor, IPhysicsOracle interfaces
│   └── __init__.py
├── primitives/
│   ├── analytic_2d.py        # 2D primitives (Circle)
│   ├── analytic_3d.py        # 3D primitives (Sphere)
│   ├── csg.py                # CSG operations (union, subtract, intersect)
│   └── __init__.py
├── oracles/
│   ├── analytic.py           # Analytic Snell's law oracle
│   └── __init__.py
├── discovery/
│   ├── manifold_2d.py        # 2D manifold discovery
│   ├── manifold_3d.py        # 3D manifold discovery
│   └── __init__.py
├── training/
│   ├── oracle_training.py    # Neural hologram training
│   └── __init__.py
├── validation/
│   └── __init__.py
└── manifold_engine/
    ├── core/
    │   └── data_structures.py    # WavePacket3D, RoutingTensor3D, AABB
    ├── distillery/
    │   ├── neural_hologram.py    # SIREN-based neural networks
    │   ├── manifold_discovery.py # Discovery algorithms
    │   ├── symplectic_scene.py   # Scene representation
    │   └── engine.py             # Distillation engine
    ├── rendering/
    │   └── renderer.py           # Volumetric renderer
    └── validation/
        └── validators.py         # Validation utilities

tests/                        # All test files
docs/                         # Theoretical documentation
```

## Key Concepts

### Wave-Manifold Formalism

This is NOT traditional ray tracing. It's based on **symplectic field dynamics**:

- Light propagation is governed by the **Optical Hamiltonian** in phase space
- We solve for **Lagrangian intersections** (L_emitter ∩ L_sensor) rather than random sampling
- The contribution manifold M^ε is the exact subset of spacetime visible to the observer
- Manifold sparsity: μ(M^ε) = O(ε^-2) in 3D (dimensional collapse from 5D plenoptic function)

### Data Structures

**WavePacket3D**: Represents a photon packet with:
- Position (origins), direction, wavelength
- Phase, amplitude, coherence
- Optical depth, angular spread

**RoutingTensor3D**: Oracle response containing:
- next_direction: Refracted/transmitted direction
- spread_omega: Angular divergence δΩ (critical metric)
- hit_mask: Intersection boolean
- optical_depth, phase_shift, ior_index

**AABB**: Axis-aligned bounding box for spatial culling

### Solid Angle Jacobian (δΩ)

The **most critical metric** in the system:

```
δΩ = det(∂ω_out/∂ω_in)
```

Physical interpretation:
- δΩ > 1: Surface focuses light (convergence, caustics)
- δΩ = 1: No change (parallel interface)
- δΩ < 1: Surface spreads light (divergence)
- δΩ → ∞: Caustic formation

This drives adaptive sampling: regions with high δΩ automatically receive more training samples.

### CSG Operations

Constructive Solid Geometry using **field operations** (not mesh stitching):

- **Union**: max(sdf_a, sdf_b)
- **Subtraction**: min(sdf_a, -sdf_b)
- **Intersection**: min(sdf_a, sdf_b)

Operations preserve the Volume Function, Material Field, and Routing Manifold continuity.

## Important Implementation Notes

### Contract Compliance

When implementing new primitives:

1. **Always** inherit from IPrimitiveAnchor
2. Implement all 6 Covenant methods
3. Return conservative bounds (over-estimate δΩ, never under-estimate)
4. Handle edge cases (grazing angles, total internal reflection)
5. Validate numerical stability (no NaN, no infinities)

### Testing Pattern

All primitives should include self-tests:

```python
if __name__ == "__main__":
    # Test 1: Spatial bounds
    # Test 2: Ray intersection
    # Test 3: Snell's law accuracy
    # Test 4: Jacobian calculation
    # Test 5: Conservative divergence
    print("✅ All tests passed!")
```

### Oracle Pattern

Never train neural networks directly on manifold samples. Always:

1. Create oracle (AnalyticSnellOracle or MaxwellFDTDOracle)
2. Discover manifold M^ε via backward cone-tracing
3. Query oracle on M^ε to generate training dataset
4. Train H_θ on oracle responses
5. Validate PSNR > 50dB
6. Delete oracle: `del oracle`
7. Verify runtime uses H_θ only

### Numerical Stability

Common issues to watch:

- **Grazing angles**: Filter rays with |cos θ| < 0.01
- **Total internal reflection**: Check sin²θ_t < 1
- **Caustics**: Clamp δΩ to reasonable range (0.001, 1000)
- **Normalization**: Ensure ||direction|| = 1.0 ± 1e-6

## Documentation Reference

Key documents in `docs/`:

- **THEORY.md**: Mathematical foundations (Hamiltonians, Theorems 1.1-5.1)
- **PHYSICS_FIRST_ARCHITECTURE.md**: Component flow and oracle specification
- **MANIFESTO.md**: The Ontological Trinity and conceptual framework
- **STRATEGY_THE_CHEAT.md**: Symplectic intersection vs Monte Carlo
- **WAVE_SIMULATION_ARCHITECTURE.md**: Wave mechanics and Helmholtz equation

## Development Workflow

### Starting a Session

1. Read `QUICKSTART_NEXT_SESSION.md` for current priorities
2. Check `STATUS_REPORT.md` for progress tracking
3. Review `IMPLEMENTATION_CHECKLIST.md` for task status

### Adding a New Primitive

1. Create class inheriting IPrimitiveAnchor
2. Implement get_spatial_bound() - return conservative AABB
3. Implement get_frequency_bound() - return max ||∇Φ||
4. Implement query_manifold() - exact ray intersection + Snell's law + Jacobian
5. Implement get_conservative_divergence_bound() - return max δΩ in region
6. Implement get_material_lipschitz() - return max ||∇n||
7. Implement validate_bounded_divergence() - check for singularities
8. Add self-test in `if __name__ == "__main__"`
9. Create visualization test in `tests/visualize_*.py`

### Adding a New Oracle

1. Inherit from IPhysicsOracle
2. Implement query_routing(OracleQuery) → OracleResponse
3. Wrap existing primitive or physics solver
4. Benchmark query performance
5. Test against known analytical solutions

### Debugging Rendering Issues

- Check hit_mask is [N] tensor even for N=1
- Verify directions are normalized
- Check δΩ is in range (0, 1000)
- Validate AABB contains all intersections
- Use visualization tests to see geometry
- Check for NaN propagation in WavePacket

## Theory-First Development

This codebase is **theory-driven**. Before implementing features:

1. Read relevant sections in THEORY.md
2. Understand the theorem being implemented
3. Check if equation numbers are referenced in code comments
4. Validate against theoretical bounds

Example: Implementing Jacobian for sphere refraction references "Theorem 1.1: Snell Jacobian" in THEORY.md and includes the exact formula in comments.

## Current Status

**Phase 1**: Core architecture (3/9 tasks complete)
- ✅ Core contracts (IPrimitiveAnchor, IPhysicsOracle)
- ✅ AnalyticCircle2D and AnalyticSphere3D
- ✅ AnalyticSnellOracle wrapper
- ⏳ Manifold discovery (next priority)
- ⏳ Training pipeline
- ⏳ Oracle retirement protocol

See STATUS_REPORT.md for detailed progress tracking.
