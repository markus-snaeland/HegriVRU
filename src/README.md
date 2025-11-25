# HegriVRU Source Code

This directory contains the source code for the HegriVRU engine.

## Structure

- **`manifold_engine/`**: The core volumetric rendering engine (PyTorch-based).
  - `core/`: Core data structures (`WavePacket3D`, `RoutingTensor3D`).
  - `rendering/`: Volumetric renderer and camera logic.
  - `distillery/`: Holographic distillation engine and Neural Hologram models.
  - `validation/`: Validation utilities.

- **`primitives/`**: Analytic primitives implementing the `IPrimitiveAnchor` contract.
  - `analytic_2d.py`: 2D primitives (Circle).
  - `analytic_3d.py`: 3D primitives (Sphere).
  - `composite.py`: CSG operations.

- **`oracles/`**: Physics oracles implementing the `IPhysicsOracle` contract.
  - `analytic.py`: Analytic Snell's law oracle.

- **`discovery/`**: Manifold discovery algorithms (Phase 1).
  - `manifold_2d.py`: 2D manifold discovery.
  - `manifold_3d.py`: 3D manifold discovery.

- **`training/`**: Training loops for holographic distillation.

- **`validation/`**: System validation tests.

- **`demos/`**: Prototypes and demos.
  - `hegriVRU.py`: Interactive 2D demo using Taichi (The Oracle).
  - `manifold.py`: 2D theoretical implementation (PyTorch).
  - `poc.py`: Proof of Concept for Neural Hologram (2D).
  - `poc3d.py`: Proof of Concept for 3D Volumetric Rendering.

## Getting Started

To run the 3D engine, refer to `manifold_engine/` documentation.
To run the interactive demo, execute `python src/demos/hegriVRU.py`.
