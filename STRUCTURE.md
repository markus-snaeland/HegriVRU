# Project Structure

This document outlines the directory structure of the HegriVRU project, following the **Double-Wave Architecture** (Physics-First).

## Root Directory
- `src/`: Core source code.
- `docs/`: Documentation and specifications.
- `tests/`: Unit and integration tests.
- `examples/`: Usage examples and demos.
- `research_archive/`: Archived files from previous research phases.
- `train_blue_glass_visualizer.py`: **Active Demo** - The Wave-to-Ray pipeline visualizer.
- `BLUE_GLASS_VISUALIZER_README.md`: Documentation for the active demo.

## Source Code (`src/`)

The `src` directory is organized by architectural layers:

### 1. Core & Contracts
- `src/core/`: Fundamental interfaces and data structures.
  - `contracts.py`: `IPrimitiveAnchor`, `IPhysicsOracle`.
  - `data_structures.py`: `WavePacket3D`, `RoutingTensor3D`.

### 2. Physics Layer (The "Cause")
- `src/physics/`: Wave optics and mechanical simulation.
  - `wigner.py`: Wigner Distribution Function (WDF) and ray sampling.
  - `asm.py`: Angular Spectrum Method (ASM) propagation.
  - `wdf_circuit.py`: Wave Digital Filter mechanical circuits.

### 3. Oracle Layer (The "Ground Truth")
- `src/oracles/`: Physics solvers for training data.
  - `analytic.py`: Exact analytic solvers (Snell's law).
  - `fdtd.py`: Maxwell equation solvers (future).

### 4. Primitives Layer (The "Anchors")
- `src/primitives/`: Geometric primitives implementing the Covenant.
  - `analytic_3d.py`: Analytic spheres, cubes, etc.
  - `neural_primitive.py`: Runtime neural hologram primitive.

### 5. Manifold Engine (The "Effect")
- `src/manifold_engine/`: Neural networks and holographic distillation.
  - `neural_hologram.py`: SIREN-based neural networks.
  - `distillery/`: Training logic.

### 6. Discovery Layer
- `src/discovery/`: Algorithms for finding the contribution manifold.
  - `manifold_3d.py`: Backward cone tracing.

### 7. Procedural & Alchemy
- `src/procedural/`: Procedural generation (fractals, terrain).
- `src/alchemy/`: Material field definitions.

## Research Archive (`research_archive/`)
Contains deprecated files, old experiments, and previous iterations of the engine.
- `assets/`: Old `.hegri`, `.pth`, `.3mf` files.
- `images/`: Generated images from previous runs.
- `scripts/`: Old training and rendering scripts.
- `HegriVRU/`: Legacy package structure.
