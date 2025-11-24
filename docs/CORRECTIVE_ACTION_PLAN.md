# Corrective Action Plan

This plan outlines the specific tasks required to bridge the gap between the Technical Specification/Theory and the current Codebase, as identified in `docs/IMPLEMENTATION_DEPTH_CHECKLIST.md`.

## Phase 1: Core Foundations & Data Structures

### Task 1: Refactor Core Data Structures
**Objective:** Align `WavePacket3D`, `RoutingTensor3D`, and `MaterialTensor` with Technical Spec §1.
- [ ] **Update `WavePacket3D`**: Ensure `optical_depth` and `spread_omega` are present and mandatory.
- [ ] **Update `RoutingTensor3D`**: Ensure it carries the full optics payload.
- [ ] **Update `MaterialTensor`**: Ensure it supports refractive index and absorption coefficients.
- [ ] **Validation**: Update `validate_system.py::test_data_structures` to verify conservation of `optical_depth` and `delta_omega`.

### Task 2: Refactor Primitive Contracts
**Objective:** Align `IPrimitiveAnchor` and primitive implementations with Technical Spec §2.
- [ ] **Update Interface**: Change `query_manifold` to return `RoutingTensor3D` and accept `lod_budget`.
- [ ] **Update Primitives**: Refactor `AnalyticPrimitive3D` (Sphere) to return proper tensors.
- [ ] **Implement `delta_P`**: Add Lipschitz bound calculations to primitives.
- [ ] **Validation**: Update tests to consume `RoutingTensor3D` and verify divergence bounds.

### Task 3: Implement CSG Subtraction
**Objective:** Implement full CSG algebra as per Technical Spec §3.
- [ ] **Create `CSGSubtraction`**: Implement the subtraction operator.
- [ ] **Interaction Penalty**: Implement `|Δn|·κ_edge` penalty term.
- [ ] **Conservative Divergence**: Ensure divergence aggregation is conservative.
- [ ] **Validation**: Add tests for subtraction and penalty terms.

## Phase 2: Physics & Material Systems

### Task 4: Implement Material Field System
**Objective:** Create the Material Field abstraction as per Technical Spec §4.
- [ ] **Interface**: Define `MaterialField` abstract base class.
- [ ] **Implementation**: Create `SIRENMaterialField` with spectral queries and latent conditioning.
- [ ] **Integration**: Connect Material Field to the rendering/distillation pipeline.

### Task 5: Upgrade Manifold Discovery
**Objective:** Implement adaptive refinement and structured sampling as per Theory §2, §3, §9.
- [ ] **Adaptive Refinement**: Implement the loop to refine sampling until accumulated divergence ≤ ε.
- [ ] **Structured Sampling**: Implement `delta_P` based importance sampling.
- [ ] **Deterministic Anchor**: Implement the deterministic anchor schedule.

## Phase 3: Neural Hologram & Training

### Task 6: Upgrade Neural Architecture
**Objective:** Upgrade to the production architecture defined in Technical Spec §5.
- [ ] **TCNN Integration**: Replace/Augment SIREN with TCNN HashGrid encoding.
- [ ] **Spherical Harmonics**: Implement SH encoders for directional components.

### Task 7: Implement Full Loss Function
**Objective:** Implement the complete loss stack from Technical Spec §12.
- [ ] **Loss Terms**: Add conservative anchor, eikonal, and spectral loss terms.
- [ ] **Coefficients**: Expose coefficients for tuning.

### Task 8: Implement Volumetric Routing Unit (VRU)
**Objective:** Create the runtime VRU as per Technical Spec §6.
- [ ] **VRU Façade**: Create the `VRU` class/module.
- [ ] **Zero Physics**: Ensure the VRU path makes zero calls to physics oracles.
- [ ] **Plenoptic Query**: Implement `render_plenoptic` (Theory §6).

## Phase 4: Validation & Metrics

### Task 9: Implement Metrics Logger
**Objective:** Implement structured logging for Technical Spec §10.
- [ ] **Logger**: Create a system to log PSNR, angular error, sparsity, etc.
- [ ] **Reporting**: Generate reports comparing against thresholds.

### Task 10: Retirement Gate
**Objective:** Automate the Oracle Retirement process (Technical Spec §13).
- [ ] **Retirement Check**: Implement the logic to verify retirement criteria (PSNR > 50dB, etc.).
- [ ] **Audit**: Generate the retirement audit artifact.
