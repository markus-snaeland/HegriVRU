# Implementation Depth Checklist (Technical Specification ↔ Code)

Each subsection records the depth promised in `docs/TECHNICAL_SPEC.md`, the code that currently exists, an assessment of how completely the repo meets the spec, and the proof artifacts still required to certify full compliance.

## 1. Core Data Structures (Technical Spec §1)
- **Spec depth expectation:** `WavePacket3D`, `RoutingTensor3D`, and `MaterialTensor` expose only the fields enumerated in §1 with the optics-first invariants (`optical_depth`, `spread_omega`, optional phase metrics) and provide a `.to(...)` helper that preserves the type.
- **Implementation evidence:** `manifold_engine/core/data_structures.py::{WavePacket3D, RoutingTensor3D, MaterialTensor}`; validation hook in `validate_system.py::test_data_structures`.
- **Depth assessment:** *Partial.* The current dataclasses add phase/amplitude/coherence tracking but dropped the required `optical_depth` tensor, still return a legacy `RayBundle` inside `.to(...)`, and make `phase_shift`/`optical_path_length` mandatory even though the spec marks them optional.
- **Proof required:** Reconcile the dataclasses with §1 by restoring missing mandatory fields, down-shifting optional optics metrics behind feature flags, and re-running the data-structure test with golden tensors that demonstrate conservation of `optical_depth` and `delta_omega`.

## 2. Primitive Contract & Interfaces (Technical Spec §2)
- **Spec depth expectation:** `IPrimitiveAnchor.query_manifold` returns a `RoutingTensor3D`, accepts an `lod_budget`, and all six Covenant invariants are enforced via shared helpers. Contract also requires `delta_P` for sampling and distinct Lipschitz/ divergence bounds per region.
- **Implementation evidence:** `HegriVRU/core/contracts.py::IPrimitiveAnchor`; analytic primitives in `HegriVRU/primitives/{analytic_2d.py, analytic_3d.py}`; contract smoke tests in `validate_system.py::test_primitive_contracts`.
- **Depth assessment:** *Partial.* The interface still uses the older `query_routing_analytic` tuple return, omits the `lod_budget` parameter, has no `delta_P` hook, and the 3D analytic primitive returns scalar tensors that cannot be lifted into `RoutingTensor3D`. Contract validation only checks deterministic routing in 2D.
- **Proof required:** Refactor primitive APIs to the §2 signature, extend tests to consume actual `RoutingTensor3D` objects, and capture a regression that shows conservative divergence bounds are honoured for both 2D and 3D primitives.

## 3. CSG Composition Operators (Technical Spec §3)
- **Spec depth expectation:** Union and subtraction operators support interaction penalties (`|Δn|·κ_edge`), conservative divergence combiner, and cut-surface material inheritance.
- **Implementation evidence:** `HegriVRU/primitives/composite.py::CompositePrimitive` (union only).
- **Depth assessment:** *Missing critical depth.* Only union is implemented; there is no subtraction/difference operator, no edge interaction penalty, and no test validating conservative divergence aggregation.
- **Proof required:** Implement `CSGSubtraction` and associated tests that demonstrate conservative δΩ composition per §3.2, then benchmark against union scenarios to show the penalty term caps divergence.

## 4. Material Field System (Technical Spec §4)
- **Spec depth expectation:** Infinite `MaterialField` interface plus a SIREN-backed `SIRENMaterialField` supporting spectral queries, latent conditioning, and Lipschitz guarantees.
- **Implementation evidence:** No module defining `MaterialField`; distiller falls back to voxel colour grids (`manifold_engine/distillery/engine.py`).
- **Depth assessment:** *Missing.* Material queries are absent; volumetric engine works with pre-sampled density/colour grids and never consults a physics-driven material network.
- **Proof required:** Add the material field pipeline, integrate it with primitives/oracles, and produce a validation notebook that records refractive index continuity across interpolated latent codes.

## 5. Neural Hologram Architecture (Technical Spec §5)
- **Spec depth expectation:** Production hologram uses TCNN HashGrid + spherical harmonics encoders, predicts full `RoutingTensor3D`, and enforces conservative anchor/eikonal penalties during training.
- **Implementation evidence:** `HegriVRU/training/oracle_training.py::{NeuralHologram, NeuralHologram3D}` (SIREN-only); training loop in `train_neural_hologram`.
- **Depth assessment:** *Partial at POC level.* Only a SIREN MLP is active; the TCNN HashGrid pipeline is not present, and training computes weighted MSE without the anchor or eikonal terms demanded by §12.
- **Proof required:** Integrate the TCNN encoder, extend the loss with conservative/eikonal penalties, and document PSNR and anchor compliance reaching the §5 thresholds.

## 6. Volumetric Routing Unit (Technical Spec §6)
- **Spec depth expectation:** Dedicated VRU orchestrating sentry proxy, ticketing, and hologram lookup with zero physics inferences.
- **Implementation evidence:** No `VRU` module; runtime orchestration resides implicitly inside `manifold_engine/distillery/engine.py` and demo scripts.
- **Depth assessment:** *Missing.* There is no explicit VRU lifecycle or API boundary; distiller still ray-marches and keeps physics-era abstractions.
- **Proof required:** Carve out a VRU façade that consumes baked holograms, confirm zero physics calls inside the render loop, and record latency benchmarks post-extraction.

## 7. Ephemeral Distillery (Technical Spec §7)
- **Spec depth expectation:** Two-phase pipeline (contribution discovery + adaptive sampling) using δΩ·δP importance, deterministic anchor formula, and sparsity guarantees.
- **Implementation evidence:** `HegriVRU/discovery/{manifold_2d.py, manifold_3d.py}`; dataset builder in `train_neural_hologram` uses `manifold['importance']`.
- **Depth assessment:** *Partial.* Backward cone tracing exists, but importance weights are derived solely from oracle δΩ, there is no `delta_P` or deterministic anchor schedule, and ε-adaptive refinement is absent.
- **Proof required:** Implement the full δΩ·δP density, log sparsity vs. ε across 2D/3D cases, and capture the deterministic anchor envelope described in §7.3.

## 8. Rendering Pipeline (Technical Spec §8)
- **Spec depth expectation:** Plenoptic query `render_plenoptic` that samples the composite hologram directly with zero ray marching, plus PSNR validation against analytic ground truth.
- **Implementation evidence:** `manifold_engine/rendering/renderer.py` ray-marches density grids via `HolographicDistiller.render_view`.
- **Depth assessment:** *Missing.* Runtime still performs volumetric ray marching; no hologram query path or PSNR regression exists.
- **Proof required:** Replace the renderer with a hologram lookup path, record PSNR >55 dB against analytic scenes, and document that no physics functions execute at runtime.

## 9. Dynamic Systems (Technical Spec §9)
- **Spec depth expectation:** `apply_kinematic_transform`, latent deformation pathways, and dynamic sentry integration for moving objects.
- **Implementation evidence:** No dynamic transform helpers in codebase; camera orbit is the only motion-aware utility (`manifold_engine/rendering/renderer.py::Camera.orbit`).
- **Depth assessment:** *Missing.* Dynamic object handling described in §9 is not implemented.
- **Proof required:** Introduce kinematic/latent transform APIs, demonstrate hologram reuse under rigid motion, and log temporal continuity metrics.

## 10. Performance Specifications (Technical Spec §10)
- **Spec depth expectation:** Instrumentation capturing sample counts, PSNR, angular error, and runtime latency with thresholds from §10.1–§10.2.
- **Implementation evidence:** `validate_system.py` prints qualitative statuses but no persistent metrics or benchmarks.
- **Depth assessment:** *Partial.* Some metrics (PSNR, sparsity) are computed ad hoc in the validation script yet fail to reach targets, and no structured reporting exists.
- **Proof required:** Build a metrics logger storing the §10 tables, re-run validation to meet thresholds, and archive benchmark artefacts in `docs/IMPLEMENTATION_VALIDATION.md`.

## 11. Glossary Integration (Technical Spec §11)
- **Spec depth expectation:** Code-level terminology matches glossary entries and docstrings link back to definitions.
- **Implementation evidence:** Glossary exists only in docs; runtime/docstrings rarely reference glossary tags.
- **Depth assessment:** *Missing.* No enforcement or automated check ties code terminology to the glossary.
- **Proof required:** Add linting or docstring references for critical terms and document coverage in developer docs.

## 12. Training Loss Specification (Technical Spec §12)
- **Spec depth expectation:** Loss includes photometric, conservative anchor, eikonal, and spectral terms with per-term coefficients.
- **Implementation evidence:** `train_neural_hologram` computes importance-weighted MSE only.
- **Depth assessment:** *Missing.* Conservative anchor and eikonal penalties are absent; spectral loss is not separated by wavelength.
- **Proof required:** Implement the full loss stack, show violation rate <1%, and capture convergence plots demonstrating each term’s effect.

## 13. Oracle Retirement Metrics (Technical Spec §13)
- **Spec depth expectation:** Retirement gate enforces PSNR >50 dB, angular error <0.1°, δΩ error <5%, and records the retirement audit.
- **Implementation evidence:** `HegriVRU/validation/retirement.py` computes PSNR/angle metrics; `validate_system.py::test_oracle_retirement` fails because PSNR stays below 50 dB.
- **Depth assessment:** *Partial.* The retirement checkers exist but current training never reaches the thresholds, and the validation script still depends on the oracle.
- **Proof required:** Improve training to hit the §13 targets, demonstrate a successful `del oracle` run, and archive the retirement audit in `docs/IMPLEMENTATION_VALIDATION.md`.

---

# Theory Depth Checklist (Theory.md ↔ Code)

Each subsection tracks how far the repository goes toward the theoretical guarantees codified in `docs/THEORY.md`.

## 1. Foundational Ontology (Theory §1)
- **Theory depth expectation:** Three independent fields (material, volume, routing) with Lipschitz guarantees, latent conditioning, and SIREN implementations.
- **Implementation evidence:** `manifold_engine/core/data_structures.py::WavePacket3D`; `HegriVRU/primitives/analytic_*`; absence of `MaterialField` implementation.
- **Depth assessment:** *Partial.* Wave packet/routing structures include some of the optics-first scalars, but there is no latent-conditioned material field or Lipschitz audit, and volume field gradients are not enforced.
- **Proof required:** Ship the SIREN material field, add gradient checks for volume functions, and certify Lipschitz bounds through targeted unit tests.

## 2. Contribution Manifold Theorem (Theory §2)
- **Theory depth expectation:** Backward cone tracing with ε-adaptive refinement, deterministic completeness, and sparsity scaling µ(M^ε) ∝ ε⁻².
- **Implementation evidence:** `HegriVRU/discovery/{manifold_2d.py, manifold_3d.py}`; sparsity logs in `validate_system.py::test_manifold_discovery`.
- **Depth assessment:** *Partial.* The code performs one-step analytic intersections but lacks ε refinement, does not accumulate δθ along the path, and sparsity scaling versus ε is not recorded.
- **Proof required:** Implement adaptive refinement until accumulated divergence ≤ ε, tabulate sparsity over multiple ε sweeps, and add regression tests that confirm completeness/soundness on analytic scenes.

## 3. Structured Importance Sampling (Theory §3)
- **Theory depth expectation:** Analytic densities ρ(x,ω) combining δΩ and δP with provable variance bounds.
- **Implementation evidence:** No `adaptive_sample_manifold` or δP computation; training reuses manifold `importance = δΩ` directly.
- **Depth assessment:** *Missing.* Spatial Lipschitz (`delta_P`) and the variance-bound stratification are not implemented; sampling remains δΩ-only.
- **Proof required:** Derive δP for existing primitives, integrate the sampler, and benchmark variance reduction versus uniform sampling.

## 4. Holographic Distillation Theory (Theory §4)
- **Theory depth expectation:** Constrained optimization with conservative anchor, eikonal consistency, and representation bound via TCNN + SIREN hybrid.
- **Implementation evidence:** `train_neural_hologram` SIREN-only loop with weighted MSE; no anchor/eikonal penalties.
- **Depth assessment:** *Partial.* Training improves PSNR but never enforces the theoretical constraints, and the architecture lacks the capacity guarantees set out in Theorem 4.1.
- **Proof required:** Add the missing loss terms, swap to the hybrid architecture, and provide logs where PSNR >50 dB, anchor violations <1%, and eikonal residuals <1%.

## 5. Baking & Perfect Static Holograms (Theory §5)
- **Theory depth expectation:** 6D tensor baking with zero approximation error for analytic primitives.
- **Implementation evidence:** No baking pipeline; distiller retains dense voxel grids (`manifold_engine/distillery/engine.py`).
- **Depth assessment:** *Missing.* There is no tensor baking or sparse compression step.
- **Proof required:** Implement the baking workflow, compare baked tensors against oracle outputs, and document zero-error validation on analytic scenes.

## 6. Plenoptic Query & Rendering Equation (Theory §6)
- **Theory depth expectation:** Runtime radiance equals hologram lookup (`L_o = H_root(...)`) with zero physics computation.
- **Implementation evidence:** `manifold_engine/rendering/renderer.py` performs volumetric ray marching; runtime still uses physics-era sampling.
- **Depth assessment:** *Missing.* The plenoptic query architecture is not realised; rendering depends on ray marching.
- **Proof required:** Introduce the hologram query renderer, prove zero physics calls via instrumentation, and validate determinism of runtime radiance.

## 7. Complexity Analysis (Theory §7)
- **Theory depth expectation:** Empirical logs for sample complexity, memory footprint, and runtime consistent with the theoretical bounds.
- **Implementation evidence:** No benchmarks beyond qualitative logging in `validate_system.py`.
- **Depth assessment:** *Missing.* Complexity analyses are not captured or compared against theoretical rates.
- **Proof required:** Add profiling passes that export sample counts, memory usage, and wall-clock measurements, and chart them against ε to confirm predicted scaling.

## 8. Dynamic Systems & Temporal Handling (Theory §8)
- **Theory depth expectation:** Kinematic transforms, latent deformation trajectories, and temporal sentry pruning.
- **Implementation evidence:** No motion-aware hologram functions; only camera orbiting exists.
- **Depth assessment:** *Missing.* Temporal handling and latent deformation remain theoretical.
- **Proof required:** Implement the motion pipelines, validate hologram reuse across frames, and record temporal vector pruning efficacy.

## 9. Operational Manifold Sampling Algorithm (Theory §9)
- **Theory depth expectation:** Algorithm 1 with adaptive subdivision, completeness checks, and deterministic anchor enforcement.
- **Implementation evidence:** `manifold_3d.discover_manifold_backward_3d` iterates a fixed number of rays without refinement; deterministic anchor formula is not applied.
- **Depth assessment:** *Partial.* The backbone of Algorithm 1 exists but lacks adaptive subdivision and the anchor-based sampling rate from §9.
- **Proof required:** Add adaptive refinement loops, integrate the deterministic anchor bound, and verify completeness via Monte Carlo cross-checks as prescribed in Theory §9.
